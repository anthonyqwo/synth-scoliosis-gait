"""MICCAI 2025 Dual Representation Framework (DRF) & Mid-Level Silhouette+Pose Fusion.

Implements:
- PAVGuidedAttention (PGA): Channel + Spatial clinical-prior attention driven by 8x3 PAV.
- DRF: ResNet9 (in_channel=2) on 2-channel Skeleton Map + PGA(PAV) + ScoNet-MT heads.
- ScoNetDRFFusion: SkeletonGait++-style mid-level AttentionFusion of Silhouette (1-ch)
  and Skeleton Map (2-ch) followed by shared ResNet9 layers 2-4 + PGA(PAV).
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange

from modeling.base_model import BaseModel
from modeling.modules import (
    BasicConv2d,
    HorizontalPoolingPyramid,
    PackSequenceWrapper,
    SeparateBNNecks,
    SeparateFCs,
    SetBlockWrapper,
)
from .recompute import isolated_buffers, segment

CLASS_TO_INDEX = {"negative": 0, "neutral": 1, "positive": 2}


def _sequence_pav(pav: torch.Tensor, seqL) -> torch.Tensor:
    """Reduce [N, T, 8, 3] (or packed [1, sum(T), 8, 3]) PAV to sequence-level [N, 8, 3]."""
    if pav.ndim != 4:
        raise ValueError(f"Expected PAV [N, T, P, M], got {tuple(pav.shape)}")
    if seqL is None:
        return pav.mean(dim=1)
    lengths = seqL[0].detach().cpu().tolist()
    if pav.size(0) != 1:
        raise ValueError(f"Packed PAV must have batch dim 1, got {pav.size(0)}")
    chunks = torch.split(pav[0], lengths, dim=0)
    return torch.stack([c.mean(dim=0) for c in chunks], dim=0)


class PAVGuidedAttention(nn.Module):
    """PAV-Guided Attention (PGA) from Zhou et al., MICCAI 2025."""

    def __init__(self, channels: int = 256, pair_num: int = 8, metric_num: int = 3):
        super().__init__()
        self.pair_num = pair_num
        self.metric_num = metric_num
        self.channel_fc = nn.Linear(pair_num * metric_num, channels)
        self.spatial_conv = nn.Conv1d(metric_num, 1, kernel_size=1)

    def forward(self, features: torch.Tensor, pav: torch.Tensor):
        # features: [N, C, H], pav: [N, P, M]
        if pav.ndim != 3 or pav.shape[1:] != (self.pair_num, self.metric_num):
            raise ValueError(f"Expected PAV [N,{self.pair_num},{self.metric_num}], got {tuple(pav.shape)}")
        if features.ndim != 3:
            raise ValueError(f"Expected features [N,C,H], got {tuple(features.shape)}")
        w_c = torch.sigmoid(self.channel_fc(pav.flatten(1))).unsqueeze(-1)  # [N, C, 1]
        s_logits = self.spatial_conv(pav.transpose(1, 2))  # [N, 1, P]
        s_logits = F.interpolate(s_logits, size=features.size(-1), mode="linear", align_corners=False)
        w_s = torch.sigmoid(s_logits)  # [N, 1, H]
        return features * w_c * w_s, w_c, w_s


class DRF(BaseModel):
    """Dual Representation Framework (MICCAI 2025) on OpenGait."""

    def build_network(self, model_cfg):
        self.use_pga = bool(model_cfg.get("use_pga", True))
        self.Backbone = SetBlockWrapper(self.get_backbone(model_cfg["backbone_cfg"]))
        self.TP = PackSequenceWrapper(torch.max)
        self.HPP = HorizontalPoolingPyramid(bin_num=model_cfg["bin_num"])
        self.FCs = SeparateFCs(**model_cfg["SeparateFCs"])
        if self.use_pga:
            self.PGA = PAVGuidedAttention(
                channels=model_cfg["SeparateFCs"]["out_channels"],
                pair_num=int(model_cfg.get("pav_pair_num", 8)),
                metric_num=int(model_cfg.get("pav_metric_num", 3)),
            )
        self.BNNecks = SeparateBNNecks(**model_cfg["SeparateBNNecks"])

    def forward(self, inputs):
        ipts, pids, labels, _, seqL = inputs
        if len(ipts) < 2:
            raise ValueError(f"DRF requires [smap, pav], got {len(ipts)} inputs")
        smaps, pav_frames = ipts[0], ipts[1]
        if smaps.ndim != 5:
            raise ValueError(f"Expected skeleton map [N,T,2,H,W], got {tuple(smaps.shape)}")
        smaps = rearrange(smaps, "n s c h w -> n c s h w").contiguous()
        if smaps.size(1) != 2:
            raise ValueError(f"Expected 2 skeleton map channels, got {smaps.size(1)}")

        pav = _sequence_pav(pav_frames.to(dtype=smaps.dtype), seqL)
        label_ids = torch.as_tensor(
            [CLASS_TO_INDEX[x] for x in labels], device=smaps.device, dtype=torch.long
        )

        outs = self.Backbone(smaps)
        outs = self.TP(outs, seqL, options={"dim": 2})[0]
        feat = self.HPP(outs)
        embed_1 = self.FCs(feat)
        if self.use_pga:
            refined, _, _ = self.PGA(embed_1, pav)
        else:
            refined = embed_1
        _, logits = self.BNNecks(refined)

        return {
            "training_feat": {
                "triplet": {"embeddings": refined, "labels": pids},
                "softmax": {"logits": logits, "labels": label_ids},
            },
            "visual_summary": {
                "image/smaps": rearrange(smaps[:, :1], "n c s h w -> (n s) c h w")
            },
            "inference_feat": {"embeddings": logits},
        }


class MidAttentionFusion(nn.Module):
    """SkeletonGait++-style pixel-channel attention fusion for Silhouette + Skeleton Map."""

    def __init__(self, channels: int = 128, squeeze_ratio: int = 4):
        super().__init__()
        hidden = max(16, channels // squeeze_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

    def forward(self, sil_feat: torch.Tensor, map_feat: torch.Tensor) -> torch.Tensor:
        # Both [B, C, H, W]; sigmoid gate is equivalent to 2-way softmax with half memory.
        alpha = torch.sigmoid(self.net(torch.cat([sil_feat, map_feat], dim=1)))
        return sil_feat * alpha + map_feat * (1.0 - alpha)


class _MidFusionBackbone(nn.Module):
    """Dual-stem (sil 1-ch + smap 2-ch) through stage 2 + MidAttentionFusion + shared layers 3-4."""

    def __init__(self, resnet9: nn.Module):
        super().__init__()
        c0 = resnet9.bn1.num_features
        c2 = resnet9.layer2[-1].bn2.num_features
        self.sil_conv1 = BasicConv2d(1, c0, 3, 1, 1)
        self.sil_bn1 = nn.BatchNorm2d(c0)
        self.sil_layer1 = copy.deepcopy(resnet9.layer1)
        self.sil_layer2 = copy.deepcopy(resnet9.layer2)

        self.map_conv1 = BasicConv2d(2, c0, 3, 1, 1)
        self.map_bn1 = nn.BatchNorm2d(c0)
        self.map_layer1 = resnet9.layer1
        self.map_layer2 = resnet9.layer2

        self.relu = nn.ReLU(inplace=True)
        self.fusion = MidAttentionFusion(c2)
        self.layer3 = resnet9.layer3
        self.layer4 = resnet9.layer4

    def _run_sil(self, x):
        return self.sil_layer2(self.sil_layer1(self.relu(self.sil_bn1(self.sil_conv1(x)))))

    def _run_map(self, x):
        return self.map_layer2(self.map_layer1(self.relu(self.map_bn1(self.map_conv1(x)))))

    def forward(self, smaps: torch.Tensor, sils: torch.Tensor) -> torch.Tensor:
        # smaps: [N, 2, S, H, W], sils: [N, 1, S, H, W]
        n, _, s, h, w = smaps.shape
        xm = rearrange(smaps, "n c s h w -> (n s) c h w")
        xs = rearrange(sils, "n c s h w -> (n s) c h w")
        use_ckpt = os.environ.get("GAIT_RECOMPUTE") == "1" and self.training and torch.is_grad_enabled()
        if use_ckpt:
            fs = segment(xs, self.sil_conv1, self.sil_bn1, self.relu)
            fs = segment(fs, self.sil_layer1)
            fs = segment(fs, self.sil_layer2)
            fm = segment(xm, self.map_conv1, self.map_bn1, self.relu)
            fm = segment(fm, self.map_layer1)
            fm = segment(fm, self.map_layer2)
            x = checkpoint(
                self.fusion,
                fs,
                fm,
                use_reentrant=False,
                context_fn=lambda: (nullcontext(), isolated_buffers((self.fusion,))),
            )
            for block in (self.layer3, self.layer4):
                x = segment(x, block)
        else:
            fs = self._run_sil(xs)
            fm = self._run_map(xm)
            x = self.fusion(fs, fm)
            x = self.layer4(self.layer3(x))
        return rearrange(x, "(n s) c h w -> n c s h w", n=n, s=s)


class ScoNetDRFFusion(BaseModel):
    """Mid-level Silhouette + Skeleton Map AttentionFusion with PAV-Guided Attention."""

    def build_network(self, model_cfg):
        self.use_pga = bool(model_cfg.get("use_pga", True))
        base_rn9 = self.get_backbone(model_cfg["backbone_cfg"])
        self.Backbone = _MidFusionBackbone(base_rn9)
        self.TP = PackSequenceWrapper(torch.max)
        self.HPP = HorizontalPoolingPyramid(bin_num=model_cfg["bin_num"])
        self.FCs = SeparateFCs(**model_cfg["SeparateFCs"])
        if self.use_pga:
            self.PGA = PAVGuidedAttention(
                channels=model_cfg["SeparateFCs"]["out_channels"],
                pair_num=int(model_cfg.get("pav_pair_num", 8)),
                metric_num=int(model_cfg.get("pav_metric_num", 3)),
            )
        self.BNNecks = SeparateBNNecks(**model_cfg["SeparateBNNecks"])

    def forward(self, inputs):
        ipts, pids, labels, _, seqL = inputs
        if len(ipts) != 3:
            raise ValueError(f"ScoNetDRFFusion requires [smap, pav, sil], got {len(ipts)} inputs")
        smaps, pav_frames, sils = ipts
        smaps = rearrange(smaps, "n s c h w -> n c s h w").contiguous()
        if sils.ndim == 4:
            sils = sils.unsqueeze(1)
        else:
            sils = rearrange(sils, "n s c h w -> n c s h w").contiguous()

        pav = _sequence_pav(pav_frames.to(dtype=smaps.dtype), seqL)
        label_ids = torch.as_tensor(
            [CLASS_TO_INDEX[x] for x in labels], device=smaps.device, dtype=torch.long
        )

        outs = self.Backbone(smaps, sils)
        outs = self.TP(outs, seqL, options={"dim": 2})[0]
        feat = self.HPP(outs)
        embed_1 = self.FCs(feat)
        if self.use_pga:
            refined, _, _ = self.PGA(embed_1, pav)
        else:
            refined = embed_1
        _, logits = self.BNNecks(refined)

        return {
            "training_feat": {
                "triplet": {"embeddings": refined, "labels": pids},
                "softmax": {"logits": logits, "labels": label_ids},
            },
            "visual_summary": {
                "image/sils": rearrange(sils, "n c s h w -> (n s) c h w")
            },
            "inference_feat": {"embeddings": logits},
        }
