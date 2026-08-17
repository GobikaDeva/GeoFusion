# -*- coding: utf-8 -*-
"""
GeoFusionNet
Bidirectional Transformer Fusion Module

Implements:
1. Bidirectional RGB <-> Geometry cross-attention
2. Transformer-based geometric feature fusion
3. Residual geometry-aware refinement
4. Spatial attention-guided fusion
5. AMP-safe attention computation

FIXES:
- Removed inplace tensor modifications causing backward() crash
- Added explicit residual variables
- Added contiguous() safety
- Stable AMP handling
- Added compatibility alias:
    BiDirectionalTransformerFusion = BiAttnModule
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sanitize_tensor(x):
    return torch.nan_to_num(
        x,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).contiguous()



# =========================================================
# BIDIRECTIONAL TRANSFORMER FUSION
# =========================================================
class BiAttnModule(nn.Module):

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
        # RGB -> GEO attention
        # -------------------------------------------------
        self.rgb_to_geo = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        # -------------------------------------------------
        # GEO -> RGB attention
        # -------------------------------------------------
        self.geo_to_rgb = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        # -------------------------------------------------
        # Normalization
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
        # Final projection
        # -------------------------------------------------
        self.fusion_proj = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False
            ),
            nn.InstanceNorm2d(channels, affine=True),
            nn.ReLU(inplace=False)
        )


        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m,(nn.InstanceNorm2d,nn.BatchNorm2d)):
                if getattr(m,"weight",None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m,"bias",None) is not None:
                    nn.init.zeros_(m.bias)

    # =====================================================
    # TOKENIZE
    # =====================================================
    def flatten_tokens(self, x):

        B, C, H, W = x.shape

        tokens = (
            x.flatten(2)
             .transpose(1, 2)
             .contiguous()
        )

        return tokens, H, W

    # =====================================================
    # RESTORE
    # =====================================================
    def restore_tokens(self, x, H, W):

        B, N, C = x.shape

        x = (
            x.transpose(1, 2)
             .contiguous()
             .view(B, C, H, W)
        )

        return x

    # =====================================================
    # FORWARD
    # =====================================================
    def forward(self, rgb, geo):

        # -------------------------------------------------
        # Tokenize
        # -------------------------------------------------
        rgb_tokens, H, W = self.flatten_tokens(rgb)
        geo_tokens, _, _ = self.flatten_tokens(geo)

        # =================================================
        # RGB attends to GEO
        # =================================================
        rgb_q = self.rgb_norm1(rgb_tokens)
        geo_kv = self.geo_norm1(geo_tokens)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=False
        ):

            rgb_attn, _ = self.rgb_to_geo(
                rgb_q.float(),
                geo_kv.float(),
                geo_kv.float(),
                need_weights=False
            )

        rgb_attn = rgb_attn.to(rgb_tokens.dtype)

        # FIX:
        # avoid inplace graph modification
        rgb_residual = rgb_tokens
        rgb_tokens = rgb_residual + rgb_attn

        rgb_ffn_out = self.rgb_ffn(
            self.rgb_norm2(rgb_tokens)
        )

        rgb_tokens = sanitize_tensor(rgb_tokens + rgb_ffn_out)

        rgb_tokens = torch.clamp(rgb_tokens, -100.0, 100.0)

        # =================================================
        # GEO attends to RGB
        # =================================================
        geo_q = self.geo_norm1(geo_tokens)

        # IMPORTANT:
        # detach not required
        # but use normalized fresh tensor
        rgb_kv = self.rgb_norm1(rgb_tokens)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=False
        ):

            geo_attn, _ = self.geo_to_rgb(
                geo_q.float(),
                rgb_kv.float(),
                rgb_kv.float(),
                need_weights=False
            )

        geo_attn = geo_attn.to(geo_tokens.dtype)

        geo_residual = geo_tokens
        geo_tokens = geo_residual + geo_attn

        geo_ffn_out = self.geo_ffn(
            self.geo_norm2(geo_tokens)
        )

        geo_tokens = sanitize_tensor(geo_tokens + geo_ffn_out)

        geo_tokens = torch.clamp(geo_tokens, -100.0, 100.0)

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
        ).contiguous()

        fused = self.fusion_proj(fused)
        fused = sanitize_tensor(fused)

        # -------------------------------------------------
        # Residual refinement
        # -------------------------------------------------
        fused = sanitize_tensor(fused + rgb)

        return sanitize_tensor(fused)


# =========================================================
# BACKWARD COMPATIBILITY
# =========================================================
BiDirectionalTransformerFusion = BiAttnModule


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