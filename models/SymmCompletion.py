import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from extensions.chamfer_dist import ChamferDistanceL1
from .SnowFlakeNet_utils import MLP_CONV, Transformer, PointNet_SA_Module_KNN
from .build import MODELS


class TokenEmbeddingEncoder(nn.Module):
    def __init__(self, vocab_size, max_token_len, embed_dim=128, out_dim=128, nhead=4, num_layers=2):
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


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, y):
        b, n, c = x.shape
        _, nk, _ = y.shape

        q = self.q(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(y).reshape(b, nk, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(y).reshape(b, nk, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossFormer(nn.Module):
    def __init__(self, dim, out_dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, drop_path=0.1):
        super().__init__()
        self.bn1 = nn.LayerNorm(dim)
        self.bn2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.drop_path = nn.Identity()
        self.bn3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(dim, out_dim),
        )

    def forward(self, x, y):
        short_cut = x
        x = self.bn1(x)
        y = self.bn2(y)
        x = self.attn(query=x, key=y, value=y)[0]
        x = short_cut + self.drop_path(x)
        x = x + self.drop_path(self.ffn(self.bn3(x)))
        return x


class LSTNet(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.sa_module_1 = PointNet_SA_Module_KNN(512, 16, 3, [64, 128], group_all=False, if_bn=False, if_idx=True)
        self.transformer_1 = Transformer(128, dim=64)
        self.expanding = MLP_CONV(in_channel=128, layer_dims=[256, out_dim])

        self.mlp = nn.Sequential(
            nn.Linear(512 * 2, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 9 + 3),
        )

    def forward(self, point_cloud):
        b = point_cloud.shape[0]
        l0_xyz = point_cloud
        l0_points = point_cloud

        keypoints, keyfeatures, _ = self.sa_module_1(l0_xyz, l0_points)
        keyfeatures = self.transformer_1(keyfeatures, keypoints)

        feat = self.expanding(keyfeatures)
        feat = feat.transpose(2, 1).contiguous()
        gf_feat = feat.max(dim=1, keepdim=True)[0]
        feat = torch.cat([feat, gf_feat.repeat(1, feat.size(1), 1)], dim=-1)

        ret = self.mlp(feat)
        r = ret[:, :, :9].view(b, 512, 3, 3)
        t = ret[:, :, 9:]
        symmetry_points = torch.matmul(keypoints.transpose(2, 1).contiguous().unsqueeze(2), r).view(b, 512, 3)
        symmetry_points = symmetry_points + t
        symmetry_points = symmetry_points.transpose(2, 1).contiguous()
        coarse = torch.cat([symmetry_points, keypoints], dim=-1)
        return coarse, symmetry_points, keyfeatures


class Fusion(nn.Module):
    def __init__(self, in_channel=512):
        super().__init__()
        self.corssformer_1 = CrossFormer(in_channel, in_channel, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)
        self.corssformer_2 = CrossFormer(in_channel, in_channel, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)

    def forward(self, feat_x, feat_y):
        feat = self.corssformer_1(feat_x, feat_y)
        feat = self.corssformer_2(feat, feat)
        return feat


class SGFormer(nn.Module):
    def __init__(self, gf_dim=512, up_factor=2):
        super().__init__()
        self.up_factor = up_factor
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_gf = MLP_CONV(in_channel=gf_dim, layer_dims=[256, 128])
        self.mlp_2 = MLP_CONV(in_channel=256, layer_dims=[256, 128])
        self.transformer = Transformer(in_channel=128, dim=64)

        self.expand_dim_1 = MLP_CONV(in_channel=128, layer_dims=[128, 256])
        self.expand_dim_2 = MLP_CONV(in_channel=128, layer_dims=[128, 256])
        self.expand_dim_3 = MLP_CONV(in_channel=128, layer_dims=[128, 256])

        self.fusion_1 = Fusion(in_channel=256)
        self.fusion_2 = Fusion(in_channel=256)

        self.mlp_fusion = nn.Sequential(
            nn.Linear(512, 512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(512, 512),
        )
        self.fusion_3 = Fusion(in_channel=512)

        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(128, 3 * self.up_factor),
        )

    def forward(self, coarse, symmetry_feat, partial_feat):
        b, _, _ = coarse.shape
        feat = self.mlp_1(coarse)
        feat_max = feat.max(dim=-1, keepdim=True)[0]
        feat = torch.cat([feat, feat_max.repeat(1, 1, feat.shape[-1])], dim=1)
        feat = self.mlp_2(feat)
        feat = self.transformer(feat, coarse)

        feat = self.expand_dim_1(feat)
        partial_feat = self.expand_dim_2(partial_feat)
        symmetry_feat = self.expand_dim_3(symmetry_feat)

        feat = feat.transpose(2, 1).contiguous()
        partial_feat = partial_feat.transpose(2, 1).contiguous()
        symmetry_feat = symmetry_feat.transpose(2, 1).contiguous()

        feat_p = self.fusion_1(feat, partial_feat)
        feat_s = self.fusion_2(feat, symmetry_feat)
        feat = torch.cat([feat_p, feat_s], dim=-1)
        feat = self.mlp_fusion(feat)

        feat = self.fusion_3(feat, feat)
        offset = self.fc(feat).view(b, -1, 3)
        pcd_up = coarse.transpose(2, 1).contiguous().unsqueeze(dim=2).repeat(1, 1, self.up_factor, 1).view(b, -1, 3) + offset
        return pcd_up


class local_encoder(nn.Module):
    def __init__(self, out_channel=128):
        super().__init__()
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2, layer_dims=[256, out_channel])
        self.transformer = Transformer(out_channel, dim=64)

    def forward(self, input):
        feat = self.mlp_1(input)
        feat = torch.cat([feat, torch.max(feat, 2, keepdim=True)[0].repeat((1, 1, feat.size(2)))], 1)
        feat = self.mlp_2(feat)
        feat = self.transformer(feat, input)
        return feat


@MODELS.register_module()
class SymmCompletion(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.up_factors = [int(i) for i in config.up_factors.split(',')]
        self.lstnet = LSTNet(out_dim=512)
        self.local_encoder = local_encoder(out_channel=128)
        self.sgformer_1 = SGFormer(gf_dim=512, up_factor=self.up_factors[0])
        self.sgformer_2 = SGFormer(gf_dim=512, up_factor=self.up_factors[1])
        self.include_input = config.include_input
        self.loss_func = ChamferDistanceL1()
        topk_expert_counts = tuple(getattr(config, 'topk_expert_counts', (4096, 8192, 16384)))
        self.topk_selector = select_topk(128, expert_counts=topk_expert_counts)
        self.topk_gate_loss_weight = float(getattr(config, 'topk_gate_loss_weight', 0.01))

        self.token_encoder = None
        token_vocab_size = int(getattr(config, 'token_vocab_size', 0) or 0)
        token_max_len = int(getattr(config, 'token_max_len', 32) or 32)
        token_embed_dim = int(getattr(config, 'token_embed_dim', 128))
        token_nhead = int(getattr(config, 'token_nhead', 4))
        token_num_layers = int(getattr(config, 'token_num_layers', 2))
        if token_vocab_size <= 0:
            token_vocab_size = self._infer_token_vocab_size(config)
        if token_vocab_size > 0 and token_max_len > 0:
            self.token_encoder = TokenEmbeddingEncoder(
                vocab_size=token_vocab_size,
                max_token_len=token_max_len,
                embed_dim=token_embed_dim,
                out_dim=128,
                nhead=token_nhead,
                num_layers=token_num_layers,
            )
            self.feature_fusion = GlobalFeatureFusion(128)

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

    def _slice_gt_by_length(self, gt, gt_lengths, batch_index):
        gt_length = int(gt_lengths[batch_index].item())
        gt_length = max(1, min(gt_length, gt.shape[1]))
        return gt[batch_index:batch_index + 1, :gt_length, :].contiguous()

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
            group_loss = self.loss_func(pred_group, gt_group)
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
                gt_item = self._slice_gt_by_length(gt, gt_lengths, batch_index)
            loss_list.append(self.loss_func(pred_item, gt_item))
        return torch.stack(loss_list).mean()

    def get_loss(self, rets, gt):
        coarse, fine_topk, gt_lengths, gate_logits, fine1, _ = rets
        if gt_lengths is not None:
            loss_coarse = self._loss_grouped_by_gt_lengths(coarse, gt, gt_lengths)
            loss_mid = self._loss_grouped_by_gt_lengths(fine1, gt, gt_lengths)
            loss_fine = self._loss_grouped_by_gt_lengths(fine_topk, gt, gt_lengths)
        else:
            loss_coarse = self._loss_variable_points(coarse, gt)
            loss_mid = self._loss_variable_points(fine1, gt)
            loss_fine = self._loss_variable_points(fine_topk, gt)

        if gate_logits is not None and gt_lengths is not None:
            gate_target = self.topk_selector.length_to_target(gt_lengths)
            gate_loss = F.cross_entropy(gate_logits, gate_target)
            loss_fine = loss_fine + self.topk_gate_loss_weight * gate_loss
        return loss_coarse + loss_mid, loss_fine

    def _get_topk_feature(self, feat_partial):
        return feat_partial

    def forward(self, point_cloud, token_ids=None, gt_lengths=None):
        coarse, symmetry_points, keyfeatures = self.lstnet(point_cloud.transpose(2, 1).contiguous())
        feat_symmetry = self.local_encoder(symmetry_points)
        feat_partial = keyfeatures

        if self.token_encoder is not None and token_ids is not None:
            token_feature = self.token_encoder(token_ids).expand(-1, -1, feat_partial.shape[-1]).contiguous()
            feat_partial = self.feature_fusion(feat_partial, token_feature)

        fine1 = self.sgformer_1(coarse, feat_symmetry, feat_partial)
        fine2 = self.sgformer_2(fine1.transpose(2, 1).contiguous(), feat_symmetry, feat_partial)

        if self.include_input:
            fine2 = torch.cat([fine2, point_cloud], dim=1).contiguous()

        fine2_topk, gate_logits = self.topk_selector(self._get_topk_feature(feat_partial), fine2, gt_lengths if self.training else None)
        rets = [coarse.transpose(2, 1).contiguous(), fine2_topk, gt_lengths, gate_logits, fine1, fine2_topk]
        self.pred_dense_point = rets[-1]
        return rets

