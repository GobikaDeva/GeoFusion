# -*- coding: utf-8 -*-
"""
GeoFusionNet
Transformer-Based Geometry-Aware Cost Volume Regularization

FULLY FIXED + STABLE VERSION

FIXES
-----
1. Stable FP32 homography warping
2. Reciprocal-based projection safety
3. NaN-safe cost aggregation
4. AMP-safe transformer attention
5. Stable decoder skip connections
6. Geometry prior integration
7. Prior-guided depth weighting
8. OOM-safe tensor handling
9. InstanceNorm for batch=1 stability
10. Transformer output clamping
11. Safe matrix inverse
12. Ray normalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint


# =========================================================
# PRIOR WEIGHT COMPUTATION
# =========================================================
def compute_prior_weights(
    geo_prior,
    depth_values,
    sigma=0.08
):

    B, _, H, W = geo_prior.shape

    D = depth_values.shape[1]

    prior = geo_prior.float()

    depth_hypos = depth_values.view(
        B,
        D,
        1,
        1
    ).float()

    valid = (prior > 0.0).float()

    depth_range = (
        depth_values[:, -1] -
        depth_values[:, 0]
    ).view(B, 1, 1, 1)

    depth_range = torch.clamp(
        depth_range,
        min=1e-6
    )

    diff = (
        prior - depth_hypos
    ).abs() / depth_range

    weights = torch.exp(
        -(diff ** 2) / (2 * sigma * sigma)
    )

    weights = (
        weights * valid +
        (1.0 - valid)
    )

    weights = torch.nan_to_num(
        weights,
        nan=1.0,
        posinf=1.0,
        neginf=1.0
    )

    weights = torch.clamp(
        weights,
        min=1e-3,
        max=1.0
    )

    # ---------------------------------------------
    # Gradient-safe prior weighting
    # ---------------------------------------------
    weights = 0.2 + 0.8 * weights

    return weights.contiguous()


# =========================================================
# SAFE MATRIX INVERSE
# =========================================================
def safe_inverse_3x3(K):

    B = K.shape[0]

    eye = torch.eye(
        3,
        device=K.device,
        dtype=torch.float32
    ).unsqueeze(0).repeat(B, 1, 1)

    return torch.linalg.inv(
        K.float() + 1e-6 * eye
    )


def safe_inverse_4x4(T):

    B = T.shape[0]

    eye = torch.eye(
        4,
        device=T.device,
        dtype=torch.float32
    ).unsqueeze(0).repeat(B, 1, 1)

    return torch.linalg.inv(
        T.float() + 1e-6 * eye
    )


# =========================================================
# COST VOLUME BUILDER
# =========================================================
def build_cost_volume(
    ref_feat,
    src_feats,
    intrinsics,
    extrinsics,
    depth_values,
    geo_prior=None
):

    ref_feat = ref_feat.float()

    src_feats = [
        s.float()
        for s in src_feats
    ]

    intrinsics = intrinsics.float()

    extrinsics = extrinsics.float()

    depth_values = depth_values.float()

    B, C, H, W = ref_feat.shape

    D = depth_values.shape[1]

    device = ref_feat.device

    # =====================================================
    # Feature Normalization
    # =====================================================
    ref_feat = F.normalize(
        ref_feat,
        dim=1,
        eps=1e-6
    )

    src_feats = [
        F.normalize(
            s,
            dim=1,
            eps=1e-6
        )
        for s in src_feats
    ]

    # =====================================================
    # Reference Camera
    # =====================================================
    K_ref = intrinsics[:, 0]

    E_ref = extrinsics[:, 0]

    inv_K = safe_inverse_3x3(K_ref)

    E_ref_inv = safe_inverse_4x4(E_ref)

    # =====================================================
    # Pixel Grid
    # =====================================================
    y, x = torch.meshgrid(

        torch.arange(
            H,
            device=device,
            dtype=torch.float32
        ),

        torch.arange(
            W,
            device=device,
            dtype=torch.float32
        ),

        indexing="ij"
    )

    ones_2d = torch.ones_like(x)

    grid = torch.stack(
        [x, y, ones_2d],
        dim=0
    )

    grid = grid.view(3, -1)

    grid = grid.unsqueeze(0).repeat(
        B,
        1,
        1
    )

    # =====================================================
    # Rays
    # =====================================================
    rays = torch.matmul(
        inv_K,
        grid
    )

    rays = F.normalize(
        rays,
        dim=1,
        eps=1e-6
    )

    HW = rays.shape[-1]

    # =====================================================
    # Reference Volume
    # =====================================================
    ref_volume = (
        ref_feat.unsqueeze(2)
        .repeat(1, 1, D, 1, 1)
    )

    volume_sum = ref_volume.clone()

    valid_count = torch.ones(
        (B, 1, D, H, W),
        device=device,
        dtype=torch.float32
    )

    # =====================================================
    # Source Warping
    # =====================================================
    for i, src_feat in enumerate(src_feats):

        K_src = intrinsics[:, i + 1]

        E_src = extrinsics[:, i + 1]

        # -------------------------------------------------
        # Relative Transform
        # -------------------------------------------------
        T = torch.matmul(
            E_src.float(),
            E_ref_inv
        )

        # -------------------------------------------------
        # Rays Expand
        # -------------------------------------------------
        rays_expand = (
            rays.view(B, 3, 1, HW)
            .repeat(1, 1, D, 1)
        )

        depth = depth_values.view(
            B,
            1,
            D,
            1
        )

        depth = torch.clamp(
            depth,
            min=1e-3
        )

        pts = rays_expand * depth

        ones = torch.ones(
            (B, 1, D, HW),
            device=device,
            dtype=torch.float32
        )

        pts = torch.cat(
            [pts, ones],
            dim=1
        )

        pts = (
            pts.permute(0, 2, 1, 3)
            .contiguous()
            .view(B * D, 4, HW)
        )

        # -------------------------------------------------
        # Expand Params
        # -------------------------------------------------
        T_expand = (
            T.unsqueeze(1)
            .repeat(1, D, 1, 1)
            .view(B * D, 4, 4)
        )

        K_expand = (
            K_src.unsqueeze(1)
            .repeat(1, D, 1, 1)
            .view(B * D, 3, 3)
        )

        # -------------------------------------------------
        # Projection
        # -------------------------------------------------
        cam_pts = torch.matmul(
            T_expand,
            pts
        )[:, :3]

        proj = torch.matmul(
            K_expand,
            cam_pts
        )

        z = torch.clamp(
            proj[:, 2],
            min=1e-3
        )

        inv_z = torch.reciprocal(z)

        u = proj[:, 0] * inv_z

        v = proj[:, 1] * inv_z

        # -------------------------------------------------
        # Normalize
        # -------------------------------------------------
        u_norm = (
            2.0 * u / max(W - 1, 1)
        ) - 1.0

        v_norm = (
            2.0 * v / max(H - 1, 1)
        ) - 1.0

        # -------------------------------------------------
        # Valid Mask
        # -------------------------------------------------
        valid = (
            (u_norm > -1.0) &
            (u_norm < 1.0) &
            (v_norm > -1.0) &
            (v_norm < 1.0) &
            (z > 1e-3)
        )

        valid = valid.float()

        # -------------------------------------------------
        # Reshape
        # -------------------------------------------------
        u_norm = u_norm.view(
            B, D, H, W
        )

        v_norm = v_norm.view(
            B, D, H, W
        )

        valid = valid.view(
            B, D, H, W
        )

        # -------------------------------------------------
        # Sampling Grid
        # -------------------------------------------------
        sample_grid = torch.stack(
            [u_norm, v_norm],
            dim=-1
        )

        sample_grid = torch.clamp(
            sample_grid,
            min=-2.0,
            max=2.0
        )

        sample_grid = sample_grid.view(
            B,
            D * H,
            W,
            2
        )

        # -------------------------------------------------
        # FP32 Grid Sample
        # -------------------------------------------------
        with torch.amp.autocast(
            device_type="cuda",
            enabled=False
        ):

            warped = F.grid_sample(
                src_feat.float(),
                sample_grid.float(),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True
            )

        warped = warped.view(
            B,
            C,
            D,
            H,
            W
        )

        warped = (
            warped *
            valid.unsqueeze(1)
        )

        warped = torch.nan_to_num(
            warped,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        volume_sum = (
            volume_sum + warped
        )

        valid_count = (
            valid_count +
            valid.unsqueeze(1)
        )

    # =====================================================
    # Stable Aggregation
    # =====================================================
    valid_count = torch.clamp(
        valid_count,
        min=1.0
    )

    #cost_volume = (volume_sum / valid_count)

    cost_volume = torch.var(
    torch.stack(feature_list, dim=1),
    dim=1,
    unbiased=False)

    # =====================================================
    # Prior Guidance
    # =====================================================
    if geo_prior is not None:

        prior_weights = compute_prior_weights(
            geo_prior=geo_prior,
            depth_values=depth_values
        )

        cost_volume = (
            cost_volume *
            prior_weights.unsqueeze(1)
        )

    # =====================================================
    # LayerNorm Stabilization
    # =====================================================
    cost_volume = F.layer_norm(
        cost_volume,
        cost_volume.shape[1:]
    )

    cost_volume = torch.nan_to_num(
        cost_volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    cost_volume = torch.clamp(
        cost_volume,
        min=-5.0,
        max=5.0
    )

    return cost_volume.contiguous()


# =========================================================
# BASIC 3D BLOCK
# =========================================================
class Conv3dBlock(nn.Module):

    def __init__(
        self,
        in_ch,
        out_ch,
        stride=1
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv3d(
                in_ch,
                out_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),

            nn.InstanceNorm3d(
                out_ch,
                affine=True
            ),

            nn.ReLU(inplace=False)
        )

    def forward(self, x):

        return self.block(x)


# =========================================================
# SPATIAL TRANSFORMER
# =========================================================
class SpatialTransformer3D(nn.Module):

    def __init__(
        self,
        channels,
        heads=4
    ):

        super().__init__()

        self.norm1 = nn.LayerNorm(channels)

        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(channels)

        self.ffn = nn.Sequential(

            nn.Linear(
                channels,
                channels * 4
            ),

            nn.GELU(),

            nn.Linear(
                channels * 4,
                channels
            )
        )

    def forward(self, x):

        B, C, D, H, W = x.shape

        tokens = (

            x.permute(
                0, 2, 3, 4, 1
            )

            .contiguous()

            .view(
                B * D,
                H * W,
                C
            )
        )

        residual = tokens

        tokens_norm = self.norm1(tokens)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=False
        ):

            attn, _ = self.attn(
                tokens_norm.float(),
                tokens_norm.float(),
                tokens_norm.float(),
                need_weights=False
            )

        attn = attn.to(tokens.dtype)

        tokens = residual + attn

        tokens = torch.clamp(
            tokens,
            min=-100.0,
            max=100.0
        )

        residual = tokens

        tokens = self.norm2(tokens)

        tokens = (
            residual +
            self.ffn(tokens)
        )

        tokens = torch.clamp(
            tokens,
            min=-100.0,
            max=100.0
        )

        tokens = (

            tokens.view(
                B,
                D,
                H,
                W,
                C
            )

            .permute(
                0,
                4,
                1,
                2,
                3
            )

            .contiguous()
        )

        return tokens


# =========================================================
# DEPTH TRANSFORMER
# =========================================================
class DepthTransformer3D(SpatialTransformer3D):

    def forward(self, x):

        B, C, D, H, W = x.shape

        tokens = (

            x.permute(
                0,
                3,
                4,
                2,
                1
            )

            .contiguous()

            .view(
                B * H * W,
                D,
                C
            )
        )

        residual = tokens

        tokens_norm = self.norm1(tokens)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=False
        ):

            attn, _ = self.attn(
                tokens_norm.float(),
                tokens_norm.float(),
                tokens_norm.float(),
                need_weights=False
            )

        attn = attn.to(tokens.dtype)

        tokens = residual + attn

        tokens = torch.clamp(
            tokens,
            min=-100.0,
            max=100.0
        )

        residual = tokens

        tokens = self.norm2(tokens)

        tokens = (
            residual +
            self.ffn(tokens)
        )

        tokens = torch.clamp(
            tokens,
            min=-100.0,
            max=100.0
        )

        tokens = (

            tokens.view(
                B,
                H,
                W,
                D,
                C
            )

            .permute(
                0,
                4,
                3,
                1,
                2
            )

            .contiguous()
        )

        return tokens


# =========================================================
# COST REGULARIZATION NETWORK
# =========================================================
class CostRegTransformer(nn.Module):

    def __init__(self, in_ch=32):

        super().__init__()

        self.conv0 = Conv3dBlock(
            in_ch,
            16
        )

        self.conv1 = Conv3dBlock(
            16,
            32,
            stride=2
        )

        self.conv2 = Conv3dBlock(
            32,
            48,
            stride=2
        )

        self.spatial_transformer = (
            SpatialTransformer3D(
                channels=48,
                heads=4
            )
        )

        self.depth_transformer = (
            DepthTransformer3D(
                channels=48,
                heads=4
            )
        )

        self.up1 = nn.Sequential(

            nn.ConvTranspose3d(
                48,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),

            nn.InstanceNorm3d(
                32,
                affine=True
            ),

            nn.ReLU(inplace=False)
        )

        self.up0 = nn.Sequential(

            nn.ConvTranspose3d(
                32,
                16,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),

            nn.InstanceNorm3d(
                16,
                affine=True
            ),

            nn.ReLU(inplace=False)
        )

        self.prob = nn.Conv3d(
            16,
            1,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        c0 = self.conv0(x)

        c1 = self.conv1(c0)

        c2 = self.conv2(c1)

        c2 = checkpoint(
            self.spatial_transformer,
            c2,
            use_reentrant=False
        )

        c2 = checkpoint(
            self.depth_transformer,
            c2,
            use_reentrant=False
        )

        u1 = self.up1(c2)

        if u1.shape[2:] != c1.shape[2:]:

            u1 = F.interpolate(
                u1,
                size=c1.shape[2:],
                mode="trilinear",
                align_corners=False
            )

        u1 = u1 + c1

        u0 = self.up0(u1)

        if u0.shape[2:] != c0.shape[2:]:

            u0 = F.interpolate(
                u0,
                size=c0.shape[2:],
                mode="trilinear",
                align_corners=False
            )

        u0 = u0 + c0

        out = self.prob(u0)

        out = torch.nan_to_num(
            out,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return out.squeeze(1).contiguous()