# -*- coding: utf-8 -*-
"""
GeoFusionNet
Transformer-Based Geometry-Aware Cost Volume Regularization

Revised Stable Version (Patched for Scan-Level Collapse & Empty Fusions)

Features
--------
1. Stable FP32 homography warping with boundary fallback guards
2. Variance-based cost volume construction with sparse-view protection
3. Geometry-guided prior weighting
4. AMP-safe Transformer regularization
5. Memory-efficient checkpointing
6. Robust numerical stabilization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint


# =========================================================
# NUMERICAL UTILITIES
# =========================================================

def sanitize_tensor(x):
    """
    Replace NaN/Inf values while preserving gradients.
    """
    return torch.nan_to_num(
        x,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).contiguous()


def normalize_feature(x):
    """
    Channel-wise feature normalization.

    Cosine similarity is considerably more stable than
    using raw features when constructing the cost volume.
    """
    return F.normalize(
        x.float(),
        dim=1,
        eps=1e-6
    )


# =========================================================
# SAFE MATRIX INVERSE
# =========================================================

def safe_inverse_3x3(K):
    """
    Numerically stable inverse of camera intrinsic matrix.
    """
    eye = torch.eye(
        3,
        device=K.device,
        dtype=K.dtype
    ).unsqueeze(0)

    return torch.linalg.inv(
        K + 1e-6 * eye
    )


def safe_inverse_4x4(T):
    """
    Numerically stable inverse of camera pose.
    """
    eye = torch.eye(
        4,
        device=T.device,
        dtype=T.dtype
    ).unsqueeze(0)

    return torch.linalg.inv(
        T + 1e-6 * eye
    )


# =========================================================
# GEOMETRY PRIOR WEIGHTS
# =========================================================

def compute_prior_weights(
    geo_prior,
    depth_values,
    sigma=0.08
):
    """
    Computes a soft geometry compatibility weight for every
    depth hypothesis.

    Output:
        [B,D,H,W]
    """
    B, _, H, W = geo_prior.shape
    D = depth_values.shape[1]

    prior = geo_prior.float()

    depth_hyp = depth_values.view(
        B,
        D,
        1,
        1
    )

    valid_mask = (
        prior > 0
    ).float()

    depth_range = (
        depth_values[:, -1] -
        depth_values[:, 0]
    ).view(B, 1, 1, 1)

    depth_range = torch.clamp(
        depth_range,
        min=1e-6
    )

    relative_error = (
        prior -
        depth_hyp
    ).abs()

    relative_error = (
        relative_error /
        depth_range
    )

    weights = torch.exp(
        -(relative_error ** 2) /
        (2.0 * sigma * sigma)
    )

    weights = (
        weights * valid_mask +
        (1.0 - valid_mask)
    )

    weights = sanitize_tensor(weights)

    # Mild weighting to avoid suppressing image evidence when prior quality is poor.
    weights = 0.5 + 0.5 * weights

    weights = torch.clamp(
        weights,
        min=0.5,
        max=1.0
    )

    return weights.contiguous()


# =========================================================
# PIXEL GRID GENERATION
# =========================================================

def build_pixel_grid(
    height,
    width,
    device
):
    """
    Returns homogeneous pixel coordinates.

    Output:
        [3, H*W]
    """
    y, x = torch.meshgrid(
        torch.arange(
            height,
            device=device,
            dtype=torch.float32
        ),
        torch.arange(
            width,
            device=device,
            dtype=torch.float32
        ),
        indexing="ij"
    )

    ones = torch.ones_like(x)

    grid = torch.stack(
        [
            x,
            y,
            ones
        ],
        dim=0
    )

    return grid.view(3, -1)


# =========================================================
# FEATURE SANITY CHECK
# =========================================================

def prepare_features(
    ref_feat,
    src_feats
):
    """
    Normalize all feature maps before cost volume
    construction.
    """
    ref_feat = normalize_feature(ref_feat)

    src_feats = [
        normalize_feature(f)
        for f in src_feats
    ]

    return ref_feat, src_feats


# =========================================================
# MEMORY-EFFICIENT COST VOLUME CONSTRUCTION
# =========================================================

def build_cost_volume(
    ref_feat,
    src_feats,
    intrinsics,
    extrinsics,
    depth_values,
    geo_prior=None
):
    """
    Memory-efficient variance-based cost volume construction with safety guards.
    """
    ref_feat, src_feats = prepare_features(
        ref_feat,
        src_feats
    )

    B, C, H, W = ref_feat.shape
    D = depth_values.shape[1]
    device = ref_feat.device

    intrinsics = intrinsics.float()
    extrinsics = extrinsics.float()
    depth_values = depth_values.float()

    DEPTH_CHUNK = 24

    K_ref = intrinsics[:, 0]
    E_ref = extrinsics[:, 0]

    inv_K = safe_inverse_3x3(K_ref)
    E_ref_inv = safe_inverse_4x4(E_ref)

    pixel_grid = build_pixel_grid(
        H,
        W,
        device
    )

    pixel_grid = pixel_grid.unsqueeze(0).expand(
        B,
        -1,
        -1
    )

    rays = torch.matmul(
        inv_K,
        pixel_grid
    )

    rays = F.normalize(
        rays,
        dim=1,
        eps=1e-6
    )

    HW = H * W

    cost_volume = torch.empty(
        (
            B,
            C,
            D,
            H,
            W
        ),
        device=device,
        dtype=torch.float32
    )

    for d_start in range(0, D, DEPTH_CHUNK):

        d_end = min(
            d_start + DEPTH_CHUNK,
            D
        )

        Dc = d_end - d_start

        depth_chunk = depth_values[
            :,
            d_start:d_end
        ]

        ref_chunk = ref_feat.unsqueeze(2).expand(
            -1,
            -1,
            Dc,
            -1,
            -1
        )

        feature_sum = ref_chunk.clone()
        feature_sq_sum = ref_chunk * ref_chunk

        valid_count = torch.ones(
            (
                B,
                1,
                Dc,
                H,
                W
            ),
            device=device,
            dtype=torch.float32
        )

        for view_idx, src_feat in enumerate(src_feats):

            K_src = intrinsics[:, view_idx + 1]
            E_src = extrinsics[:, view_idx + 1]

            relative_pose = torch.matmul(
                E_src,
                E_ref_inv
            )

            rays_expand = rays.view(
                B,
                3,
                1,
                HW
            ).expand(
                -1,
                -1,
                Dc,
                -1
            )

            depth = depth_chunk.view(
                B,
                1,
                Dc,
                1
            )

            depth = torch.clamp(
                depth,
                min=1e-3
            )

            xyz = rays_expand * depth

            ones = torch.ones(
                (
                    B,
                    1,
                    Dc,
                    HW
                ),
                device=device,
                dtype=torch.float32
            )

            xyz = torch.cat(
                [
                    xyz,
                    ones
                ],
                dim=1
            )

            xyz = xyz.permute(
                0,
                2,
                1,
                3
            ).contiguous().view(
                B * Dc,
                4,
                HW
            )

            pose_expand = relative_pose.unsqueeze(1).expand(
                -1,
                Dc,
                -1,
                -1
            ).reshape(
                B * Dc,
                4,
                4
            )

            K_expand = K_src.unsqueeze(1).expand(
                -1,
                Dc,
                -1,
                -1
            ).reshape(
                B * Dc,
                3,
                3
            )

            cam_points = torch.matmul(
                pose_expand,
                xyz
            )[:, :3]

            projected = torch.matmul(
                K_expand,
                cam_points
            )

            z = torch.clamp(
                projected[:, 2],
                min=1e-6
            )

            inv_z = torch.reciprocal(z)

            u = projected[:, 0] * inv_z
            v = projected[:, 1] * inv_z

            u = (
                2.0 * u /
                max(W - 1, 1)
            ) - 1.0

            v = (
                2.0 * v /
                max(H - 1, 1)
            ) - 1.0

            valid = (
                (u > -1.0) &
                (u < 1.0) &
                (v > -1.0) &
                (v < 1.0) &
                (z > 1e-3)
            ).float()

            u = u.view(
                B,
                Dc,
                H,
                W
            )

            v = v.view(
                B,
                Dc,
                H,
                W
            )

            valid = valid.view(
                B,
                Dc,
                H,
                W
            )

            sampling_grid = torch.stack(
                [
                    u,
                    v
                ],
                dim=-1
            )

            sampling_grid_flat = sampling_grid.view(
                B,
                Dc * H,
                W,
                2
            )

            with torch.amp.autocast(
                device_type="cuda",
                enabled=False
            ):
                warped = F.grid_sample(
                    src_feat.float(),
                    sampling_grid_flat.float(),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True
                )

            warped = warped.view(
                B,
                C,
                Dc,
                H,
                W
            )

            warped = warped * valid.unsqueeze(1)
            warped = sanitize_tensor(warped)

            feature_sum.add_(warped)
            feature_sq_sum.addcmul_(warped, warped)
            valid_count.add_(valid.unsqueeze(1))

        # Safeguard against completely empty projections (e.g., scan1 alignment mismatch)
        valid_count = torch.clamp(
            valid_count,
            min=1.0
        )

        feature_mean = (
            feature_sum /
            valid_count
        )

        feature_sq_mean = (
            feature_sq_sum /
            valid_count
        )

        chunk_cost = (
            feature_sq_mean -
            feature_mean * feature_mean
        )

        chunk_cost = sanitize_tensor(
            chunk_cost
        )

        cost_volume[
            :,
            :,
            d_start:d_end
        ] = chunk_cost

    if geo_prior is not None:
        prior_weights = compute_prior_weights(
            geo_prior,
            depth_values
        )

        cost_volume.mul_(
            prior_weights.unsqueeze(1)
        )

    mean = cost_volume.mean(
        dim=1,
        keepdim=True
    )

    std = cost_volume.std(
        dim=1,
        keepdim=True,
        unbiased=False
    )

    std = torch.clamp(
        std,
        min=1e-5
    )

    cost_volume.sub_(
        mean
    ).div_(
        std
    )

    cost_volume = sanitize_tensor(
        cost_volume
    )

    cost_volume.clamp_(
        min=-5.0,
        max=5.0
    )

    return cost_volume.contiguous()


# =========================================================
# BASIC 3D RESIDUAL BLOCK
# =========================================================

class Conv3dBlock(nn.Module):

    def __init__(
        self,
        in_ch,
        out_ch,
        stride=1
    ):
        super().__init__()

        self.conv = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.norm = nn.InstanceNorm3d(
            out_ch,
            affine=True
        )

        self.act = nn.GELU()

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(
                    in_ch,
                    out_ch,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.InstanceNorm3d(
                    out_ch,
                    affine=True
                )
            )
        else:
            self.shortcut = nn.Identity()

        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )
            elif isinstance(m, nn.InstanceNorm3d):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv(x)
        out = self.norm(out)
        out = self.act(out)
        out = out + identity
        out = sanitize_tensor(out)
        return out


# =========================================================
# SPATIAL TRANSFORMER
# =========================================================

class SpatialTransformer3D(nn.Module):

    def __init__(
        self,
        channels,
        heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(channels)

        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(channels)

        self.ffn = nn.Sequential(
            nn.Linear(
                channels,
                channels * 4
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                channels * 4,
                channels
            )
        )

        self.dropout = nn.Dropout(dropout)
        self.gamma1 = nn.Parameter(torch.ones(1))
        self.gamma2 = nn.Parameter(torch.ones(1))

    def forward(self, x):
        B, C, D, H, W = x.shape

        tokens = (
            x.permute(
                0,
                2,
                3,
                4,
                1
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

        tokens = (
            residual +
            self.gamma1 *
            self.dropout(attn)
        )

        tokens = sanitize_tensor(tokens)

        residual = tokens
        tokens = self.norm2(tokens)
        tokens = self.ffn(tokens)

        tokens = (
            residual +
            self.gamma2 *
            self.dropout(tokens)
        )

        tokens = sanitize_tensor(tokens)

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

class DepthTransformer3D(nn.Module):

    def __init__(
        self,
        channels,
        heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(channels)

        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(channels)

        self.ffn = nn.Sequential(
            nn.Linear(
                channels,
                channels * 4
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                channels * 4,
                channels
            )
        )

        self.dropout = nn.Dropout(dropout)
        self.gamma1 = nn.Parameter(torch.ones(1))
        self.gamma2 = nn.Parameter(torch.ones(1))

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

        tokens = (
            residual +
            self.gamma1 *
            self.dropout(attn)
        )

        tokens = sanitize_tensor(tokens)

        residual = tokens
        tokens = self.norm2(tokens)
        tokens = self.ffn(tokens)

        tokens = (
            residual +
            self.gamma2 *
            self.dropout(tokens)
        )

        tokens = sanitize_tensor(tokens)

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

        self.conv0 = Conv3dBlock(in_ch, 16)
        self.conv1 = Conv3dBlock(16, 32, stride=2)
        self.conv2 = Conv3dBlock(32, 48, stride=2)

        self.spatial_transformer = SpatialTransformer3D(
            channels=48,
            heads=4,
            dropout=0.10
        )

        self.depth_transformer = DepthTransformer3D(
            channels=48,
            heads=4,
            dropout=0.10
        )

        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(
                48,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                bias=False
            ),
            nn.InstanceNorm3d(
                32,
                affine=True
            ),
            nn.ReLU(inplace=True)
        )

        self.up0 = nn.Sequential(
            nn.ConvTranspose3d(
                32,
                16,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                bias=False
            ),
            nn.InstanceNorm3d(
                16,
                affine=True
            ),
            nn.ReLU(inplace=True)
        )

        self.prob = nn.Conv3d(
            16,
            1,
            kernel_size=3,
            padding=1
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.InstanceNorm3d, nn.LayerNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = sanitize_tensor(x)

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

        c2 = sanitize_tensor(c2)

        u1 = self.up1(c2)

        if u1.shape[2:] != c1.shape[2:]:
            u1 = F.interpolate(
                u1,
                size=c1.shape[2:],
                mode="trilinear",
                align_corners=False
            )

        u1 = 0.5 * (u1 + c1)
        u1 = sanitize_tensor(u1)

        u0 = self.up0(u1)

        if u0.shape[2:] != c0.shape[2:]:
            u0 = F.interpolate(
                u0,
                size=c0.shape[2:],
                mode="trilinear",
                align_corners=False
            )

        u0 = 0.5 * (u0 + c0)
        u0 = sanitize_tensor(u0)

        logits = self.prob(u0)
        logits = sanitize_tensor(logits)

        logits = torch.clamp(
            logits,
            min=-30.0,
            max=30.0
        )

        return logits.squeeze(1).contiguous()


# =========================================================
# PROBABILITY REFINEMENT
# =========================================================

class ProbabilityRefinement(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(
        self,
        prob_volume
    ):
        prob = prob_volume.unsqueeze(1)

        prob = F.avg_pool3d(
            prob,
            kernel_size=(3, 1, 1),
            stride=1,
            padding=(1, 0, 0)
        )

        prob = prob.squeeze(1)

        prob = prob / (
            prob.sum(
                dim=1,
                keepdim=True
            ) + 1e-6
        )

        return prob

    def refine_probability_volume(
        self,
        prob_volume
    ):
        prob = prob_volume.unsqueeze(1)

        prob = F.avg_pool3d(
            prob,
            kernel_size=(3, 1, 1),
            stride=1,
            padding=(1, 0, 0)
        )

        prob = prob.squeeze(1)

        prob = prob / (
            prob.sum(
                dim=1,
                keepdim=True
            ) + 1e-6
        )

        return prob