#! /usr/bin/python3
# -*- coding: utf-8 -*-
# @Author: Peng Xiang

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os
from torch import nn, einsum
from pointnet2_ops import pointnet2_utils
from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL1_PM
from .SnowFlakeNet_utils import PointNet_SA_Module_KNN, MLP_Res, MLP_CONV, fps_subsample, Transformer, MLP_Res, grouping_operation, query_knn
from .build import MODELS

def fps(pc, num):
    fps_idx = pointnet2_utils.furthest_point_sample(pc, num) 
    sub_pc = pointnet2_utils.gather_operation(pc.transpose(1, 2).contiguous(), fps_idx).transpose(1,2).contiguous()
    return sub_pc


class TokenEmbeddingEncoder(nn.Module):
    def __init__(self, vocab_size, max_token_len, embed_dim=128, out_dim=512, nhead=4, num_layers=2):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_token_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, token_ids):
        batch_size, token_len = token_ids.shape
        position_ids = torch.arange(token_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)
        token_mask = token_ids.eq(0)
        token_feature = self.token_embedding(token_ids) + self.position_embedding(position_ids)
        token_feature = self.encoder(token_feature, src_key_padding_mask=token_mask)
        valid_mask = (~token_mask).unsqueeze(-1).float()
        pooled_feature = (token_feature * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)
        return self.output_proj(pooled_feature).unsqueeze(-1)


class GlobalFeatureFusion(nn.Module):
    """Adaptive module introduced in this paper: Conditional Fusion Module.

    This module fuses point-cloud features with token-derived semantic features
    through a learnable gate. Compared with direct addition, the gate adaptively
    controls how much target semantic information is injected into each channel
    before decoding or refinement.
    """
    def __init__(self, channel):
        super().__init__()
        self.fusion_gate = nn.Sequential(
            nn.Conv1d(channel * 2, channel, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channel, channel, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Conv1d(channel * 2, channel, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channel, channel, kernel_size=1),
        )

    def forward(self, point_feature, token_feature):
        fused_feature = torch.cat([point_feature, token_feature], dim=1)
        gate = self.fusion_gate(fused_feature)
        return point_feature + gate * self.fusion_proj(fused_feature)

class select_topk(nn.Module):
    def __init__(self, input_dim, expert_counts=(4096, 8192, 16384)):
        super().__init__()
        self.register_buffer("expert_counts", torch.tensor(expert_counts, dtype=torch.float32))
        self.gating_network = nn.Sequential(
            nn.Conv1d(input_dim, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, len(self.expert_counts)),
        )
        self.point_scoring_network = nn.Sequential(
            nn.Conv1d(3, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 1, 1),
            nn.Sigmoid(),
        )

    def length_to_target(self, gt_lengths):
        expert_counts = self.expert_counts.to(gt_lengths.device)
        distances = torch.abs(gt_lengths.float().unsqueeze(1) - expert_counts.unsqueeze(0))
        return torch.argmin(distances, dim=1)

    def forward(self, global_feature, points, gt_lengths=None):
        gate_feature = global_feature
        if self.training and gate_feature.shape[0] == 1 and gate_feature.shape[-1] == 1:
            gate_feature = gate_feature.expand(-1, -1, 2).contiguous()
        gate_logits = self.gating_network(gate_feature)
        scores = self.point_scoring_network(points.transpose(1, 2).contiguous()).squeeze(1)
        if gt_lengths is not None:
            target = self.length_to_target(gt_lengths)
            batch_ks = self.expert_counts[target].long()
        else:
            target = gate_logits.argmax(dim=1)
            batch_ks = self.expert_counts[target].long()
        selected_points = [None] * points.shape[0]
        for k_value in torch.unique(batch_ks):
            group_indices = torch.nonzero(batch_ks == k_value, as_tuple=False).flatten()
            if group_indices.numel() == 0:
                continue

            k = min(int(k_value.item()), points.shape[1])
            topk_indices = torch.topk(scores[group_indices], k, dim=1).indices
            group_points = points[group_indices]
            selected_group = torch.gather(
                group_points,
                1,
                topk_indices.unsqueeze(-1).expand(-1, -1, points.shape[2]),
            ).contiguous()
            for local_index, batch_index in enumerate(group_indices):
                selected_points[int(batch_index.item())] = selected_group[local_index]
        return selected_points, gate_logits

class SkipTransformer(nn.Module):
    def __init__(self, in_channel, dim=256, n_knn=16, pos_hidden_dim=64, attn_hidden_multiplier=4):
        super(SkipTransformer, self).__init__()
        self.mlp_v = MLP_Res(in_dim=in_channel*2, hidden_dim=in_channel, out_dim=in_channel)
        self.n_knn = n_knn
        self.conv_key = nn.Conv1d(in_channel, dim, 1)
        self.conv_query = nn.Conv1d(in_channel, dim, 1)
        self.conv_value = nn.Conv1d(in_channel, dim, 1)

        self.pos_mlp = nn.Sequential(
            nn.Conv2d(3, pos_hidden_dim, 1),
            nn.BatchNorm2d(pos_hidden_dim),
            nn.ReLU(),
            nn.Conv2d(pos_hidden_dim, dim, 1)
        )

        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim, dim * attn_hidden_multiplier, 1),
            nn.BatchNorm2d(dim * attn_hidden_multiplier),
            nn.ReLU(),
            nn.Conv2d(dim * attn_hidden_multiplier, dim, 1)
        )

        self.conv_end = nn.Conv1d(dim, in_channel, 1)

    def forward(self, pos, key, query, include_self=True):
        """
        Args:
            pos: (B, 3, N)
            key: (B, in_channel, N)
            query: (B, in_channel, N)
            include_self: boolean

        Returns:
            Tensor: (B, in_channel, N), shape context feature
        """
        value = self.mlp_v(torch.cat([key, query], 1))
        identity = value
        key = self.conv_key(key)
        query = self.conv_query(query)
        value = self.conv_value(value)
        b, dim, n = value.shape

        pos_flipped = pos.permute(0, 2, 1).contiguous()
        idx_knn = query_knn(self.n_knn, pos_flipped, pos_flipped, include_self=include_self)

        key = grouping_operation(key, idx_knn)  # b, dim, n, n_knn
        qk_rel = query.reshape((b, -1, n, 1)) - key

        pos_rel = pos.reshape((b, -1, n, 1)) - grouping_operation(pos, idx_knn)  # b, 3, n, n_knn
        pos_embedding = self.pos_mlp(pos_rel)

        attention = self.attn_mlp(qk_rel + pos_embedding)  # b, dim, n, n_knn
        attention = torch.softmax(attention, -1)

        value = value.reshape((b, -1, n, 1)) + pos_embedding  #

        agg = einsum('b c i j, b c i j -> b c i', attention, value)  # b, dim, n
        y = self.conv_end(agg)

        return y + identity

class FeatureExtractor(nn.Module):
    def __init__(self, out_dim=1024):
        """Encoder that encodes information of partial point cloud
        """
        super(FeatureExtractor, self).__init__()
        self.sa_module_1 = PointNet_SA_Module_KNN(512, 16, 3, [64, 128], group_all=False, if_bn=False, if_idx=True)
        self.transformer_1 = Transformer(128, dim=64)
        self.sa_module_2 = PointNet_SA_Module_KNN(128, 16, 128, [128, 256], group_all=False, if_bn=False, if_idx=True)
        self.transformer_2 = Transformer(256, dim=64)
        self.sa_module_3 = PointNet_SA_Module_KNN(None, None, 256, [512, out_dim], group_all=True, if_bn=False)

    def forward(self, point_cloud):
        """
        Args:
             point_cloud: b, 3, n
        Returns:
            l3_points: (B, out_dim, 1)
        """
        l0_xyz = point_cloud
        l0_points = point_cloud

        l1_xyz, l1_points, idx1 = self.sa_module_1(l0_xyz, l0_points)  # (B, 3, 512), (B, 128, 512)
        l1_points = self.transformer_1(l1_points, l1_xyz)
        l2_xyz, l2_points, idx2 = self.sa_module_2(l1_xyz, l1_points)  # (B, 3, 128), (B, 256, 512)
        l2_points = self.transformer_2(l2_points, l2_xyz)
        l3_xyz, l3_points = self.sa_module_3(l2_xyz, l2_points)  # (B, 3, 1), (B, out_dim, 1)

        return l3_points


class SeedGenerator(nn.Module):
    def __init__(self, dim_feat=512, num_pc=256):
        super(SeedGenerator, self).__init__()
        self.ps = nn.ConvTranspose1d(dim_feat, 128, num_pc, bias=True)
        self.mlp_1 = MLP_Res(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_2 = MLP_Res(in_dim=128, hidden_dim=64, out_dim=128)
        self.mlp_3 = MLP_Res(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_4 = nn.Sequential(
            nn.Conv1d(128, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 3, 1)
        )

    def forward(self, feat):
        """
        Args:
            feat: Tensor (b, dim_feat, 1)
        """
        x1 = self.ps(feat)  # (b, 128, 256)
        x1 = self.mlp_1(torch.cat([x1, feat.repeat((1, 1, x1.size(2)))], 1))
        x2 = self.mlp_2(x1)
        x3 = self.mlp_3(torch.cat([x2, feat.repeat((1, 1, x2.size(2)))], 1))  # (b, 128, 256)
        completion = self.mlp_4(x3)  # (b, 3, 256)
        return completion


class SPD(nn.Module):
    def __init__(self, dim_feat=512, up_factor=2, i=0, radius=1):
        """Snowflake Point Deconvolution"""
        super(SPD, self).__init__()
        self.i = i
        self.up_factor = up_factor
        self.radius = radius
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2 + dim_feat, layer_dims=[256, 128])

        self.skip_transformer = SkipTransformer(in_channel=128, dim=64)

        self.mlp_ps = MLP_CONV(in_channel=128, layer_dims=[64, 32])
        self.ps = nn.ConvTranspose1d(32, 128, up_factor, up_factor, bias=False)   # point-wise splitting

        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MLP_Res(in_dim=256, hidden_dim=128, out_dim=128)

        self.mlp_delta = MLP_CONV(in_channel=128, layer_dims=[64, 3])

    def forward(self, pcd_prev, feat_global, K_prev=None):
        """
        Args:
            pcd_prev: Tensor, (B, 3, N_prev)
            feat_global: Tensor, (B, dim_feat, 1)
            K_prev: Tensor, (B, 128, N_prev)
        Returns:
            pcd_child: Tensor, up sampled point cloud, (B, 3, N_prev * up_factor)
            K_curr: Tensor, displacement feature of current step, (B, 128, N_prev * up_factor)
        """
        b, _, n_prev = pcd_prev.shape
        feat_1 = self.mlp_1(pcd_prev)
        feat_1 = torch.cat([feat_1,
                            torch.max(feat_1, 2, keepdim=True)[0].repeat((1, 1, feat_1.size(2))),
                            feat_global.repeat(1, 1, feat_1.size(2))], 1)
        Q = self.mlp_2(feat_1)

        H = self.skip_transformer(pcd_prev, K_prev if K_prev is not None else Q, Q)

        feat_child = self.mlp_ps(H)
        feat_child = self.ps(feat_child)  # (B, 128, N_prev * up_factor)
        H_up = self.up_sampler(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat_child, H_up], 1))

        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_child = self.up_sampler(pcd_prev)
        pcd_child = pcd_child + delta

        return pcd_child, K_curr


class Decoder(nn.Module):
    def __init__(self, dim_feat=512, num_pc=256, num_p0=512, radius=1, up_factors=None):
        super(Decoder, self).__init__()
        self.num_p0 = num_p0
        self.decoder_coarse = SeedGenerator(dim_feat=dim_feat, num_pc=num_pc)
        if up_factors is None:
            up_factors = [1]
        else:
            up_factors = [1] + up_factors

        uppers = []
        for i, factor in enumerate(up_factors):
            uppers.append(SPD(dim_feat=dim_feat, up_factor=factor, i=i, radius=radius))

        self.uppers = nn.ModuleList(uppers)

    def forward(self, feat, partial, return_P0=False):
        """
        Args:
            feat: Tensor, (b, dim_feat, n)
            partial: Tensor, (b, n, 3)
        """
        arr_pcd = []
        pcd = self.decoder_coarse(feat).permute(0, 2, 1).contiguous()  # (B, num_pc, 3)
        arr_pcd.append(pcd)
        pcd = fps_subsample(torch.cat([pcd, partial], 1), self.num_p0)
        if return_P0:
            arr_pcd.append(pcd)
        K_prev = None
        pcd = pcd.permute(0, 2, 1).contiguous()
        for upper in self.uppers:
            pcd, K_prev = upper(pcd, feat, K_prev)
            arr_pcd.append(pcd.permute(0, 2, 1).contiguous())

        return arr_pcd

@MODELS.register_module()
class SnowFlakeNet(nn.Module):
    def __init__(self, config, **kwargs):
        """
        Args:
            dim_feat: int, dimension of global feature
            num_pc: int
            num_p0: int
            radius: searching radius
            up_factors: list of int
        """
        super().__init__()
        dim_feat = config.dim_feat
        num_pc = config.num_pc
        num_p0 = config.num_p0
        radius = config.radius
        up_factors = config.up_factors
        # dim_feat=512, num_pc=256, num_p0=512, radius=1, up_factors=None):

        self.feat_extractor = FeatureExtractor(out_dim=dim_feat)
        self.decoder = Decoder(dim_feat=dim_feat, num_pc=num_pc, num_p0=num_p0, radius=radius, up_factors=up_factors)
        token_vocab_size = int(getattr(config, 'token_vocab_size', 0) or 0)
        token_max_len = int(getattr(config, 'token_max_len', 32) or 32)
        if token_vocab_size <= 0:
            token_vocab_size = self._infer_token_vocab_size(config)
        self.token_encoder = TokenEmbeddingEncoder(token_vocab_size, token_max_len, out_dim=dim_feat)
        self.feature_fusion = GlobalFeatureFusion(dim_feat)
        topk_expert_counts = tuple(getattr(config, 'topk_expert_counts', (4096, 8192, 16384)))
        self.topk_selector = select_topk(dim_feat, expert_counts=topk_expert_counts)
        self.topk_gate_loss_weight = float(getattr(config, 'topk_gate_loss_weight', 0.01))
        self.build_loss_func()

    def _infer_token_vocab_size(self, config):
        category_vocab_path = getattr(config, 'category_vocab_path', 'cfgs/category_vocab.json')
        part_vocab_path = getattr(config, 'part_vocab_path', 'cfgs/part_vocab.json')
        vocab_size = 1
        for vocab_path in [category_vocab_path, part_vocab_path]:
            if not os.path.isfile(vocab_path):
                continue
            with open(vocab_path, 'r', encoding='utf-8') as f:
                vocab_size += len(json.load(f))
        return vocab_size

    def build_loss_func(self):
        self.loss_func_CD = ChamferDistanceL1()
        self.loss_func_PM = ChamferDistanceL1_PM()

    def get_loss(self, pcds_pred, complete_gt, **kwargs):
        """loss function
        Args
            pcds_pred: List of predicted point clouds, order in [Pc, P1, P2, P3...]
        """

        Pc, P1, P2, P3, partial_input = pcds_pred[:5]
        fine_pred = pcds_pred[5] if len(pcds_pred) > 5 else P3
        gt_lengths = pcds_pred[6] if len(pcds_pred) > 6 else None
        gate_logits = pcds_pred[7] if len(pcds_pred) > 7 else None

        if gt_lengths is not None:
            gt_2, gt_1, gt_c = self._build_grouped_gt_targets(
                complete_gt,
                gt_lengths,
                P2.shape[1],
                P1.shape[1],
                Pc.shape[1],
            )
        else:
            gt_2 = fps(complete_gt, P2.shape[1])
            gt_1 = fps(gt_2, P1.shape[1])
            gt_c = fps(gt_1, Pc.shape[1])

        cdc = self.loss_func_CD(Pc, gt_c)
        cd1 = self.loss_func_CD(P1, gt_1)
        cd2 = self.loss_func_CD(P2, gt_2)
        if gt_lengths is not None:
            cd3 = self._loss_grouped_by_gt_lengths(fine_pred, complete_gt, gt_lengths)
        else:
            cd3 = self._loss_variable_points(fine_pred, complete_gt, gt_lengths)

        partial_matching = self.loss_func_PM(partial_input, P3)

        loss_coarse = (cdc + cd1 + cd2 + partial_matching) * 1000
        loss_fine = cd3 * 1000
        if gate_logits is not None and gt_lengths is not None:
            gate_target = self.topk_selector.length_to_target(gt_lengths)
            gate_loss = F.cross_entropy(gate_logits, gate_target)
            loss_fine = loss_fine + self.topk_gate_loss_weight * gate_loss
        # losses = [cdc, cd1, cd2, cd3, partial_matching]
        return loss_coarse, loss_fine

    def _sample_gt_to_points(self, gt, num_points):
        if gt.shape[1] == num_points:
            return gt
        if gt.shape[1] > num_points:
            return fps(gt, num_points)

        pad_count = num_points - gt.shape[1]
        padding = gt[:, -1:, :].repeat(1, pad_count, 1)
        return torch.cat([gt, padding], dim=1).contiguous()

    def _build_grouped_gt_targets(self, gt, gt_lengths, p2_num_points, p1_num_points, pc_num_points):
        gt_2_items = [None] * gt.shape[0]
        gt_1_items = [None] * gt.shape[0]
        gt_c_items = [None] * gt.shape[0]
        for target_length in (4096, 8192, 16384):
            batch_indices = torch.nonzero(gt_lengths == target_length, as_tuple=False).flatten()
            if batch_indices.numel() == 0:
                continue

            valid_length = min(target_length, gt.shape[1])
            gt_group = gt[batch_indices, :valid_length, :].contiguous()
            gt_2_group = self._sample_gt_to_points(gt_group, p2_num_points)
            gt_1_group = self._sample_gt_to_points(gt_2_group, p1_num_points)
            gt_c_group = self._sample_gt_to_points(gt_1_group, pc_num_points)
            for local_index, batch_index in enumerate(batch_indices):
                batch_index = int(batch_index.item())
                gt_2_items[batch_index] = gt_2_group[local_index]
                gt_1_items[batch_index] = gt_1_group[local_index]
                gt_c_items[batch_index] = gt_c_group[local_index]

        if any(item is None for item in gt_2_items):
            raise ValueError(f"Unsupported gt_lengths: {gt_lengths.detach().cpu().tolist()}")
        return (
            torch.stack(gt_2_items, dim=0).contiguous(),
            torch.stack(gt_1_items, dim=0).contiguous(),
            torch.stack(gt_c_items, dim=0).contiguous(),
        )

    def _stack_pred_group(self, pred, batch_indices):
        if isinstance(pred, list):
            return torch.stack([pred[int(index.item())] for index in batch_indices], dim=0).contiguous()
        return pred[batch_indices].contiguous()

    def _loss_grouped_by_gt_lengths(self, pred, gt, gt_lengths):
        loss_sum = gt.new_tensor(0.0)
        sample_count = gt.new_tensor(0.0)
        for target_length in (4096, 8192, 16384):
            batch_indices = torch.nonzero(gt_lengths == target_length, as_tuple=False).flatten()
            if batch_indices.numel() == 0:
                continue

            pred_group = self._stack_pred_group(pred, batch_indices)
            valid_length = min(target_length, gt.shape[1])
            gt_group = gt[batch_indices, :valid_length, :].contiguous()
            group_loss = self.loss_func_CD(pred_group, gt_group)
            loss_sum = loss_sum + group_loss * batch_indices.numel()
            sample_count = sample_count + batch_indices.numel()

        if sample_count.item() == 0:
            raise ValueError(f"Unsupported gt_lengths: {gt_lengths.detach().cpu().tolist()}")
        return loss_sum / sample_count

    def _loss_variable_points(self, pred, gt, gt_lengths=None):
        batch_size = len(pred) if isinstance(pred, list) else pred.shape[0]
        loss_list = []
        for batch_index in range(batch_size):
            pred_item = pred[batch_index].unsqueeze(0) if isinstance(pred, list) else pred[batch_index:batch_index + 1]
            gt_item = gt[batch_index:batch_index + 1]
            if gt_lengths is not None:
                gt_length = int(gt_lengths[batch_index].item())
                gt_length = max(1, min(gt_length, gt.shape[1]))
                gt_item = gt_item[:, :gt_length, :].contiguous()
            loss_list.append(self.loss_func_CD(pred_item, gt_item))
        return torch.stack(loss_list).mean()

    def forward(self, point_cloud, return_P0=False, token_ids=None, gt_lengths=None):
        """
        Args:
            point_cloud: (B, N, 3)
        """
        pcd_bnc = point_cloud
        point_cloud = point_cloud.permute(0, 2, 1).contiguous()
        feat = self.feat_extractor(point_cloud)
        if self.token_encoder is not None and token_ids is not None:
            token_feature = self.token_encoder(token_ids)
            feat = self.feature_fusion(feat, token_feature)
        out = self.decoder(feat, pcd_bnc, return_P0=return_P0)
        selected_points, gate_logits = self.topk_selector(
            feat,
            out[-1],
            gt_lengths if self.training else None
        )
        if self.training:
            out = (*out, point_cloud.permute(0, 2, 1).contiguous(), selected_points, gt_lengths, gate_logits, selected_points)
        else:
            out = (out[1], selected_points, gt_lengths, gate_logits, selected_points)
        return out
