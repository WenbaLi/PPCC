from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.utils.data
import torch.nn.functional as F
import math
import json
import os

from pointnet2_ops import pointnet2_utils
from extensions.chamfer_dist import ChamferDistanceL1
from .build import MODELS


def furthest_point_sample(points, num_points):
    return pointnet2_utils.furthest_point_sample(points, num_points)


def gather_points(points, idx):
    return pointnet2_utils.gather_operation(points.contiguous(), idx.contiguous())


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


class cross_transformer(nn.Module):

    def __init__(self, d_model=256, d_model_out=256, nhead=4, dim_feedforward=1024, dropout=0.0):
        super().__init__()
        self.multihead_attn1 = nn.MultiheadAttention(d_model_out, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear11 = nn.Linear(d_model_out, dim_feedforward)
        self.dropout1 = nn.Dropout(dropout)
        self.linear12 = nn.Linear(dim_feedforward, d_model_out)

        self.norm12 = nn.LayerNorm(d_model_out)
        self.norm13 = nn.LayerNorm(d_model_out)

        self.dropout12 = nn.Dropout(dropout)
        self.dropout13 = nn.Dropout(dropout)

        self.activation1 = torch.nn.GELU()

        self.input_proj = nn.Conv1d(d_model, d_model_out, kernel_size=1)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    # 原始的transformer
    def forward(self, src1, src2, if_act=False):
        src1 = self.input_proj(src1)
        src2 = self.input_proj(src2)

        b, c, _ = src1.shape

        src1 = src1.reshape(b, c, -1).permute(2, 0, 1)
        src2 = src2.reshape(b, c, -1).permute(2, 0, 1)

        src1 = self.norm13(src1)
        src2 = self.norm13(src2)

        src12 = self.multihead_attn1(query=src1,
                                     key=src2,
                                     value=src2)[0]


        src1 = src1 + self.dropout12(src12)
        src1 = self.norm12(src1)

        src12 = self.linear12(self.dropout1(self.activation1(self.linear11(src1))))
        src1 = src1 + self.dropout13(src12)


        src1 = src1.permute(1, 2, 0)

        return src1


class PCT_refine(nn.Module):
    def __init__(self, channel=128,ratio=1):
        super(PCT_refine, self).__init__()
        self.ratio = ratio
        self.conv_1 = nn.Conv1d(256, channel, kernel_size=1)
        self.conv_11 = nn.Conv1d(512, 256, kernel_size=1)
        self.conv_x = nn.Conv1d(3, 64, kernel_size=1)

        self.sa1 = cross_transformer(channel*2,512)
        self.sa2 = cross_transformer(512,512)
        self.sa3 = cross_transformer(512,channel*ratio)

        self.relu = nn.GELU()

        self.conv_out = nn.Conv1d(64, 3, kernel_size=1)

        self.channel = channel

        self.conv_delta = nn.Conv1d(channel * 2, channel*1, kernel_size=1)
        self.conv_ps = nn.Conv1d(channel*ratio, channel*ratio, kernel_size=1)

        self.conv_x1 = nn.Conv1d(64, channel, kernel_size=1)

        self.conv_out1 = nn.Conv1d(channel, 64, kernel_size=1)


    def forward(self, x, coarse,feat_g):
        batch_size, _, N = coarse.size()

        y = self.conv_x1(self.relu(self.conv_x(coarse)))  # B, C, N
        feat_g = self.conv_1(self.relu(self.conv_11(feat_g)))  # B, C, N
        y0 = torch.cat([y,feat_g.repeat(1,1,y.shape[-1])],dim=1)

        y1 = self.sa1(y0, y0)
        y2 = self.sa2(y1, y1)
        y3 = self.sa3(y2, y2)
        y3 = self.conv_ps(y3).reshape(batch_size,-1,N*self.ratio)

        y_up = y.repeat(1,1,self.ratio)
        y_cat = torch.cat([y3,y_up],dim=1)
        y4 = self.conv_delta(y_cat)

        x = self.conv_out(self.relu(self.conv_out1(y4))) + coarse.repeat(1,1,self.ratio)

        return x, y3

class PCT_encoder(nn.Module):
    def __init__(self, channel=64):
        super(PCT_encoder, self).__init__()
        self.channel = channel
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1)
        self.conv2 = nn.Conv1d(64, channel, kernel_size=1)

        self.sa1 = cross_transformer(channel,channel)
        self.sa1_1 = cross_transformer(channel*2,channel*2)
        self.sa2 = cross_transformer((channel)*2,channel*2)
        self.sa2_1 = cross_transformer((channel)*4,channel*4)
        self.sa3 = cross_transformer((channel)*4,channel*4)
        self.sa3_1 = cross_transformer((channel)*8,channel*8)

        self.relu = nn.GELU()


        self.sa0_d = cross_transformer(channel*8,channel*8)
        self.sa1_d = cross_transformer(channel*8,channel*8)
        self.sa2_d = cross_transformer(channel*8,channel*8)

        self.conv_out = nn.Conv1d(64, 3, kernel_size=1)
        self.conv_out1 = nn.Conv1d(channel*4, 64, kernel_size=1)
        self.ps = nn.ConvTranspose1d(channel*8, channel, 128, bias=True)
        self.ps_refuse = nn.Conv1d(channel, channel*8, kernel_size=1)
        self.ps_adj = nn.Conv1d(channel*8, channel*8, kernel_size=1)


    def forward(self, points):
        batch_size, _, N = points.size()

        x = self.relu(self.conv1(points))  # B, D, N
        x0 = self.conv2(x)

        # GDP
        idx_0 = furthest_point_sample(points.transpose(1, 2).contiguous(), N // 4)
        x_g0 = gather_points(x0, idx_0)
        points = gather_points(points, idx_0)
        x1 = self.sa1(x_g0, x0).contiguous()
        x1 = torch.cat([x_g0, x1], dim=1)
        # SFA
        x1 = self.sa1_1(x1,x1).contiguous()
        # GDP
        idx_1 = furthest_point_sample(points.transpose(1, 2).contiguous(), N // 8)
        x_g1 = gather_points(x1, idx_1)
        points = gather_points(points, idx_1)
        x2 = self.sa2(x_g1, x1).contiguous()  # C*2, N
        x2 = torch.cat([x_g1, x2], dim=1)
        # SFA
        x2 = self.sa2_1(x2, x2).contiguous()
        # GDP
        idx_2 = furthest_point_sample(points.transpose(1, 2).contiguous(), N // 16)
        x_g2 = gather_points(x2, idx_2)
        # points = gather_points(points, idx_2)
        x3 = self.sa3(x_g2, x2).contiguous()  # C*4, N/4
        x3 = torch.cat([x_g2, x3], dim=1)
        # SFA
        x3 = self.sa3_1(x3,x3).contiguous()
        # seed generator
        # maxpooling
        x_g = F.adaptive_max_pool1d(x3, 1).view(batch_size, -1).unsqueeze(-1)
        x = self.relu(self.ps_adj(x_g))
        x = self.relu(self.ps(x))
        x = self.relu(self.ps_refuse(x))
        # SFA
        x0_d = (self.sa0_d(x, x))
        x1_d = (self.sa1_d(x0_d, x0_d))
        x2_d = (self.sa2_d(x1_d, x1_d)).reshape(batch_size,self.channel*4,N//8)

        fine = self.conv_out(self.relu(self.conv_out1(x2_d)))

        return x_g, fine


@MODELS.register_module()
class PointAttN(nn.Module):
    def __init__(self, args):
        super().__init__()
        dataset_name = getattr(args, 'dataset', 'ppc')
        if dataset_name in ['pcn', 'pcn_partial', 'ppc', 'PCN', 'PCNv2']:
            step1 = int(getattr(args, 'refine_ratio1', 4))
            step2 = int(getattr(args, 'refine_ratio2', 8))
        elif dataset_name == 'c3d':
            step1 = int(getattr(args, 'refine_ratio1', 1))
            step2 = int(getattr(args, 'refine_ratio2', 4))
        else:
            raise ValueError(f"dataset is not exist: {dataset_name}")

        encoder_channel = int(getattr(args, 'encoder_channel', 64))
        refine_channel = int(getattr(args, 'refine_channel', 128))
        topk_expert_counts = tuple(getattr(args, 'topk_expert_counts', (4096, 8192, 16384)))

        self.encoder = PCT_encoder(channel=encoder_channel)

        self.refine = PCT_refine(channel=refine_channel, ratio=step1)
        self.refine1 = PCT_refine(channel=refine_channel, ratio=step2)
        self.token_encoder = None
        self.topk_selector = select_topk(self.encoder.channel * 8, expert_counts=topk_expert_counts)
        self.topk_gate_loss_weight = float(getattr(args, 'topk_gate_loss_weight', 0.01))

        token_vocab_size = int(getattr(args, 'token_vocab_size', 0) or 0)
        token_max_len = int(getattr(args, 'token_max_len', 32) or 32)
        token_embed_dim = int(getattr(args, 'token_embed_dim', 128))
        token_nhead = int(getattr(args, 'token_nhead', 4))
        token_num_layers = int(getattr(args, 'token_num_layers', 2))
        if token_vocab_size <= 0:
            token_vocab_size = self._infer_token_vocab_size(args)
        if token_vocab_size > 0 and token_max_len > 0:
            global_channel = self.encoder.channel * 8
            self.token_encoder = TokenEmbeddingEncoder(
                vocab_size=token_vocab_size,
                max_token_len=token_max_len,
                embed_dim=token_embed_dim,
                out_dim=global_channel,
                nhead=token_nhead,
                num_layers=token_num_layers,
            )
            self.feature_fusion = GlobalFeatureFusion(global_channel)
        self.loss_func = ChamferDistanceL1()

    def _infer_token_vocab_size(self, args):
        category_vocab_path = getattr(args, 'category_vocab_path', 'cfgs/category_vocab.json')
        part_vocab_path = getattr(args, 'part_vocab_path', 'cfgs/part_vocab.json')
        vocab_size = 1
        for vocab_path in [category_vocab_path, part_vocab_path]:
            if not os.path.isfile(vocab_path):
                continue
            with open(vocab_path, 'r', encoding='utf-8') as f:
                vocab_size += len(json.load(f))
        return vocab_size

    def _slice_gt_by_length(self, gt, gt_lengths, batch_index):
        gt_length = int(gt_lengths[batch_index].item())
        gt_length = max(1, min(gt_length, gt.shape[1]))
        return gt[batch_index:batch_index + 1, :gt_length, :].contiguous()

    def _sample_gt_to_points(self, gt, num_points):
        if gt.shape[1] == num_points:
            return gt
        if gt.shape[1] > num_points:
            sampled_idx = furthest_point_sample(gt.contiguous(), num_points)
            return gather_points(gt.transpose(1, 2).contiguous(), sampled_idx).transpose(1, 2).contiguous()

        pad_count = num_points - gt.shape[1]
        padding = gt[:, -1:, :].repeat(1, pad_count, 1)
        return torch.cat([gt, padding], dim=1).contiguous()

    def _stack_pred_group(self, pred, batch_indices):
        if isinstance(pred, list):
            return torch.stack([pred[int(index.item())] for index in batch_indices], dim=0).contiguous()
        return pred[batch_indices].contiguous()

    def _build_grouped_gt_targets(self, gt, gt_lengths, fine_num_points, coarse_num_points):
        gt_fine_items = [None] * gt.shape[0]
        gt_coarse_items = [None] * gt.shape[0]
        for target_length in (4096, 8192, 16384):
            batch_indices = torch.nonzero(gt_lengths == target_length, as_tuple=False).flatten()
            if batch_indices.numel() == 0:
                continue

            valid_length = min(target_length, gt.shape[1])
            gt_group = gt[batch_indices, :valid_length, :].contiguous()
            gt_fine_group = self._sample_gt_to_points(gt_group, fine_num_points)
            gt_coarse_group = self._sample_gt_to_points(gt_fine_group, coarse_num_points)
            for local_index, batch_index in enumerate(batch_indices):
                batch_index = int(batch_index.item())
                gt_fine_items[batch_index] = gt_fine_group[local_index]
                gt_coarse_items[batch_index] = gt_coarse_group[local_index]

        if any(item is None for item in gt_fine_items):
            raise ValueError(f"Unsupported gt_lengths: {gt_lengths.detach().cpu().tolist()}")
        return (
            torch.stack(gt_fine_items, dim=0).contiguous(),
            torch.stack(gt_coarse_items, dim=0).contiguous(),
        )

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
            group_loss = self.loss_func(pred_group, gt_group)
            loss_sum = loss_sum + group_loss * batch_indices.numel()
            sample_count = sample_count + batch_indices.numel()

        if sample_count.item() == 0:
            raise ValueError(f"Unsupported gt_lengths: {gt_lengths.detach().cpu().tolist()}")
        return loss_sum / sample_count

    def get_loss(self, ret, gt):
        coarse, fine_topk, gt_lengths, gate_logits, fine, _ = ret
        if gt_lengths is not None:
            gt_fine, gt_coarse = self._build_grouped_gt_targets(
                gt,
                gt_lengths,
                fine.shape[1],
                coarse.shape[1],
            )
            loss_mid = self.loss_func(fine, gt_fine)
            loss_coarse = self.loss_func(coarse, gt_coarse)
            loss_fine = self._loss_grouped_by_gt_lengths(fine_topk, gt, gt_lengths)
        else:
            gt_fine = gather_points(
                gt.transpose(1, 2).contiguous(),
                furthest_point_sample(gt, fine.shape[1]),
            ).transpose(1, 2).contiguous()
            gt_coarse = gather_points(
                gt_fine.transpose(1, 2).contiguous(),
                furthest_point_sample(gt_fine, coarse.shape[1]),
            ).transpose(1, 2).contiguous()
            loss_mid = self.loss_func(fine, gt_fine)
            loss_coarse = self.loss_func(coarse, gt_coarse)
            loss_fine = self.loss_func(fine_topk, gt)

        if gate_logits is not None and gt_lengths is not None:
            gate_target = self.topk_selector.length_to_target(gt_lengths)
            gate_loss = F.cross_entropy(gate_logits, gate_target)
            loss_fine = loss_fine + self.topk_gate_loss_weight * gate_loss
        return loss_coarse + loss_mid, loss_fine

    def forward(self, x, token_ids=None, gt_lengths=None):
        x = x.transpose(1, 2).contiguous()
        feat_g, coarse = self.encoder(x)
        if self.token_encoder is not None and token_ids is not None:
            token_feature = self.token_encoder(token_ids)
            feat_g = self.feature_fusion(feat_g, token_feature)

        new_x = torch.cat([x,coarse],dim=2)
        new_x = gather_points(new_x, furthest_point_sample(new_x.transpose(1, 2).contiguous(), 512))

        fine, feat_fine = self.refine(None, new_x, feat_g)
        fine1, feat_fine1 = self.refine1(feat_fine, fine, feat_g)

        coarse = coarse.transpose(1, 2).contiguous()
        fine = fine.transpose(1, 2).contiguous()
        fine1 = fine1.transpose(1, 2).contiguous()
        fine1_topk, gate_logits = self.topk_selector(feat_g, fine1, gt_lengths if self.training else None)
        return coarse, fine1_topk, gt_lengths, gate_logits, fine, fine1_topk

