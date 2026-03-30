import torch
import torch.nn as nn
import torch.nn.functional as F


def build_cost_volume(ref_feat, src_feats, intrinsics, extrinsics, depth_values):
    """
    Final stable cost volume builder (multi-view safe)

    Supports:
    - intrinsics: [B, N, 3, 3]
    - extrinsics: [B, N, 4, 4]
    """

    print(">>> ENTER build_cost_volume")

    # ---- DEBUG INPUTS ----
    print("ref_feat:", ref_feat.shape)
    print("src_feats[0]:", src_feats[0].shape if len(src_feats) > 0 else "None")
    print("depth_values:", depth_values.shape)
    print("intrinsics:", intrinsics.shape)
    print("extrinsics:", extrinsics.shape)

    # ---- VALIDATION ----
    assert ref_feat.dim() == 4, "ref_feat must be [B,C,H,W]"
    assert depth_values.dim() == 2, "depth_values must be [B,D]"
    assert extrinsics.shape[-2:] == (4, 4), "extrinsics must be [B,N,4,4]"

    B, C, H, W = ref_feat.shape
    D = depth_values.shape[1]
    device = ref_feat.device

    print(f"Resolved dims ? B:{B}, C:{C}, H:{H}, W:{W}, D:{D}")

    # ---- FIX: HANDLE MULTI-VIEW INTRINSICS ----
    if intrinsics.dim() == 4:
        # [B, N, 3, 3] ? take reference view
        curr_K = intrinsics[:, 0].clone()
    else:
        # already [B,3,3]
        curr_K = intrinsics.clone()

    curr_K = curr_K.float()
    extrinsics = extrinsics.float()
    depth_values = depth_values.float()
    ref_feat = ref_feat.float()

    # ---- SCALE INTRINSICS ----
    orig_H = 128.0
    orig_W = 160.0

    scale_x = W / orig_W
    scale_y = H / orig_H

    curr_K[:, 0, 0] *= scale_x
    curr_K[:, 0, 2] *= scale_x
    curr_K[:, 1, 1] *= scale_y
    curr_K[:, 1, 2] *= scale_y

    inv_K = torch.inverse(curr_K)

    # ---- PIXEL GRID ----
    y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing='ij'
    )

    grid = torch.stack([x, y, torch.ones_like(x)], dim=0)  # [3,H,W]
    grid = grid.reshape(3, -1)  # [3,HW]
    grid = grid.unsqueeze(0).repeat(B, 1, 1)  # [B,3,HW]

    # ---- BACKPROJECT ----
    points_ref_unit = torch.matmul(inv_K, grid).contiguous()

    print("grid shape:", grid.shape)
    print("points_ref_unit shape:", points_ref_unit.shape)

    HW = points_ref_unit.shape[-1]
    print("Computed HW:", HW)

    # ---- INIT COST VOLUME ----
    ref_volume = ref_feat.unsqueeze(2).repeat(1, 1, D, 1, 1)

    volume_sum = ref_volume.clone()
    volume_sq_sum = ref_volume ** 2
    num_views = len(src_feats) + 1

    # ---- PLANE SWEEP ----
    for i, src_feat in enumerate(src_feats):

        print(f">>> Processing source view {i}")

        src_feat = src_feat.float()

        # Ensure same resolution
        if src_feat.shape[-2:] != (H, W):
            print("Resizing src_feat:", src_feat.shape[-2:], "?", (H, W))
            src_feat = F.interpolate(
                src_feat, size=(H, W),
                mode='bilinear', align_corners=True
            )

        # Relative pose: T_src * inv(T_ref)
        t_rel = torch.matmul(
            extrinsics[:, i + 1],
            torch.inverse(extrinsics[:, 0])
        )

        # Expand rays + depth
        p_unit = points_ref_unit.reshape(B, 3, 1, HW).expand(-1, -1, D, -1)
        d_vals = depth_values.reshape(B, 1, D, 1).expand(-1, 3, -1, HW)

        pts_3d = p_unit * d_vals

        # Flatten
        pts_3d_flat = pts_3d.permute(0, 2, 1, 3).reshape(B * D, 3, HW)

        ones = torch.ones((B * D, 1, HW), device=device)
        pts_3d_h = torch.cat([pts_3d_flat, ones], dim=1)

        # Expand transforms
        t_rel_exp = t_rel.unsqueeze(1).expand(B, D, 4, 4).reshape(B * D, 4, 4)
        K_exp = curr_K.unsqueeze(1).expand(B, D, 3, 3).reshape(B * D, 3, 3)

        # Project
        proj = torch.matmul(t_rel_exp, pts_3d_h)[:, :3]
        proj = torch.matmul(K_exp, proj)

        # Normalize
        u = proj[:, 0] / (proj[:, 2] + 1e-7)
        v = proj[:, 1] / (proj[:, 2] + 1e-7)

        u_norm = (2.0 * u / (W - 1) - 1.0).reshape(B, D, H, W)
        v_norm = (2.0 * v / (H - 1) - 1.0).reshape(B, D, H, W)

        # Sampling
        sampling_grid = torch.stack([u_norm, v_norm], dim=-1)
        sampling_grid = sampling_grid.reshape(B, D * H, W, 2)

        warped_feat = F.grid_sample(
            src_feat,
            sampling_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )

        warped_feat = warped_feat.reshape(B, C, D, H, W)

        # Accumulate
        volume_sum += warped_feat
        volume_sq_sum += warped_feat ** 2

    # ---- VARIANCE COST ----
    avg = volume_sum / num_views
    cost_volume = (volume_sq_sum / num_views) - (avg ** 2)

    print(">>> build_cost_volume SUCCESS")

    return cost_volume


class CostRegTransformer(nn.Module):
    def __init__(self, in_ch):
        super(CostRegTransformer, self).__init__()

        self.conv_stack = nn.Sequential(
            nn.Conv3d(in_ch, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(True),

            nn.Conv3d(16, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(True),

            nn.Conv3d(16, 1, 3, padding=1)
        )

    def forward(self, x):
        return self.conv_stack(x).squeeze(1)