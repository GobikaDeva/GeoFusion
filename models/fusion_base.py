# -*- coding: utf-8 -*-
"""
GeoFusionNet
Bidirectional Transformer Fusion Module

Implements:
1. Bidirectional RGB ? Geometry cross-attention
2. Transformer-based geometric feature fusion
3. Residual geometry-aware refinement
4. Spatial attention-guided fusion
5. AMP-safe attention computation

Paper Alignment:
- Bidirectional Transformer Fusion
- Geometry-Aware Cross Attention
- Attention-Guided Multi-Modal Fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# BIDIRECTIONAL TRANSFORMER FUSION
# =========================================================
class BiAttnModule(nn.Module):
    """
    Bidirectional transformer fusion between:

    RGB feature stream
    ?
    Geometry prior stream

    Unlike simple additive fusion,
    this module performs:

    1. RGB attends to Geometry
    2. Geometry attends to RGB
    3. Joint residual refinement

    This aligns directly with:
    "bidirectional transformer fusion"
    described in methodology.
    """

    def __init__(
        self,
        channels,
        heads=4,
        dropout=0.0
    ):
        super().__init__()

        self.channels = channels
        self.heads = heads

        # -------------------------------------------------
        # RGB -> Geometry Attention
        # -------------------------------------------------
        self.rgb_to_geo = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        # -------------------------------------------------
        # Geometry -> RGB Attention
        # -------------------------------------------------
        self.geo_to_rgb = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        # -------------------------------------------------
        # Layer Normalization
        # -------------------------------------------------
        self.rgb_norm1 = nn.LayerNorm(channels)
        self.geo_norm1 = nn.LayerNorm(channels)

        self.rgb_norm2 = nn.LayerNorm(channels)
        self.geo_norm2 = nn.LayerNorm(channels)

        # -------------------------------------------------
        # Feed Forward Networks
        # -------------------------------------------------
        self.rgb_ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )

        self.geo_ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )

        # -------------------------------------------------
        # Final Projection
        # -------------------------------------------------
        self.fusion_proj = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    # =====================================================
    # TOKENIZE
    # =====================================================
    def flatten_tokens(self, x):
        """
        [B,C,H,W]
            ->
        [B,HW,C]
        """

        B, C, H, W = x.shape

        tokens = x.flatten(2).transpose(1, 2)

        return tokens, H, W

    # =====================================================
    # RESTORE
    # =====================================================
    def restore_tokens(self, x, H, W):
        """
        [B,HW,C]
            ->
        [B,C,H,W]
        """

        B, N, C = x.shape

        x = x.transpose(1, 2).contiguous()

        x = x.view(B, C, H, W)

        return x

    # =====================================================
    # FORWARD
    # =====================================================
    def forward(self, rgb, geo):
        """
        Inputs
        ------
        rgb : [B,C,H,W]
        geo : [B,C,H,W]

        Output
        ------
        fused : [B,C,H,W]
        """

        # -------------------------------------------------
        # Tokenize
        # -------------------------------------------------
        rgb_tokens, H, W = self.flatten_tokens(rgb)

        geo_tokens, _, _ = self.flatten_tokens(geo)

        # =================================================
        # RGB attends to Geometry
        # =================================================
        rgb_q = self.rgb_norm1(rgb_tokens)

        geo_kv = self.geo_norm1(geo_tokens)

        with torch.amp.autocast(
            device_type='cuda',
            enabled=False
        ):

            rgb_attn, _ = self.rgb_to_geo(
                rgb_q.float(),
                geo_kv.float(),
                geo_kv.float()
            )

        rgb_attn = rgb_attn.to(rgb_tokens.dtype)

        rgb_tokens = rgb_tokens + rgb_attn

        rgb_tokens = rgb_tokens + self.rgb_ffn(
            self.rgb_norm2(rgb_tokens)
        )

        # =================================================
        # Geometry attends to RGB
        # =================================================
        geo_q = self.geo_norm1(geo_tokens)

        rgb_kv = self.rgb_norm1(rgb_tokens)

        with torch.amp.autocast(
            device_type='cuda',
            enabled=False
        ):

            geo_attn, _ = self.geo_to_rgb(
                geo_q.float(),
                rgb_kv.float(),
                rgb_kv.float()
            )

        geo_attn = geo_attn.to(geo_tokens.dtype)

        geo_tokens = geo_tokens + geo_attn

        geo_tokens = geo_tokens + self.geo_ffn(
            self.geo_norm2(geo_tokens)
        )

        # -------------------------------------------------
        # Restore spatial maps
        # -------------------------------------------------
        rgb_feat = self.restore_tokens(
            rgb_tokens,
            H,
            W
        )

        geo_feat = self.restore_tokens(
            geo_tokens,
            H,
            W
        )

        # -------------------------------------------------
        # Final bidirectional fusion
        # -------------------------------------------------
        fused = torch.cat(
            [rgb_feat, geo_feat],
            dim=1
        )

        fused = self.fusion_proj(fused)

        # -------------------------------------------------
        # Residual refinement
        # -------------------------------------------------
        fused = fused + rgb

        return fused


# =========================================================
# GEOMETRIC CONSISTENCY
# =========================================================
def apply_geometric_consistency(
    depth_ref,
    depth_src,
    t_ref,
    t_src,
    prob_map,
    prob_threshold=0.5
):
    """
    Multi-view geometric consistency filtering.

    Used during:
    - inference fusion
    - point cloud filtering
    - geometric validation

    Returns
    -------
    valid mask
    """

    # -----------------------------------------------------
    # Confidence filtering
    # -----------------------------------------------------
    conf_valid = prob_map >= prob_threshold

    # -----------------------------------------------------
    # Camera baseline filtering
    # -----------------------------------------------------
    baseline = torch.norm(
        t_ref - t_src,
        dim=-1
    )

    baseline_valid = baseline < 1.0

    # -----------------------------------------------------
    # Relative depth consistency
    # -----------------------------------------------------
    rel_error = torch.abs(
        depth_ref - depth_src
    ) / torch.clamp(
        torch.max(depth_ref, depth_src),
        min=1e-6
    )

    depth_valid = rel_error < 0.01

    # -----------------------------------------------------
    # Final consistency
    # -----------------------------------------------------
    valid_mask = (
        conf_valid &
        baseline_valid &
        depth_valid
    )

    return valid_mask