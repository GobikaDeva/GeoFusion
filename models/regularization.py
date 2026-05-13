import torch
import torch.nn as nn
import torch.nn.functional as F

# ===============================
# COST VOLUME BUILDER
# ===============================
def build_cost_volume(ref_feat, src_feats, intrinsics, extrinsics, depth_values):

    B, C, H, W = ref_feat.shape
    D = depth_values.shape[1]
    device = ref_feat.device

    # ===============================
    # FIX 1: Feature normalization
    # ===============================
    ref_feat = F.normalize(ref_feat, dim=1)
    src_feats = [F.normalize(f, dim=1) for f in src_feats]

    # ---- Intrinsics ----
    K = intrinsics[:, 0].to(torch.float32)
    inv_K = torch.inverse(K)

    # ---- Pixel grid ----
    y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing='ij'
    )

    grid = torch.stack([x, y, torch.ones_like(x)], dim=0)
    grid = grid.view(3, -1).unsqueeze(0).repeat(B, 1, 1)

    # ---- Back-project ----
    points_ref = torch.matmul(inv_K, grid)
    HW = points_ref.shape[-1]

    ref_volume = ref_feat.unsqueeze(2).repeat(1, 1, D, 1, 1)

    volume_sum = ref_volume.to(torch.float32)
    volume_sq_sum = volume_sum ** 2

    num_views = len(src_feats) + 1

    # ===============================
    # Warp each source view
    # ===============================
    for i, src_feat in enumerate(src_feats):

        ext_target = extrinsics[:, i + 1].to(torch.float32)
        ext_source_inv = torch.inverse(extrinsics[:, 0].to(torch.float32))

        T_rel = torch.matmul(ext_target, ext_source_inv)

        pts = points_ref.view(B, 3, 1, HW).repeat(1, 1, D, 1)
        depth = depth_values.view(B, 1, D, 1).to(torch.float32)

        pts_3d = pts * depth

        # ---- Homogeneous coordinates ----
        ones = torch.ones((B, 1, D, HW), device=device, dtype=torch.float32)
        pts_3d = torch.cat([pts_3d, ones], dim=1)

        pts_3d = pts_3d.permute(0, 2, 1, 3).contiguous().view(B * D, 4, HW)

        T = T_rel.unsqueeze(1).repeat(1, D, 1, 1).view(B * D, 4, 4)
        K_expand = K.unsqueeze(1).repeat(1, D, 1, 1).view(B * D, 3, 3)

        # ---- Projection ----
        cam_points = torch.matmul(T, pts_3d)[:, :3]
        proj = torch.matmul(K_expand, cam_points)

        proj_z = proj[:, 2].clamp(min=1e-3)

        u = proj[:, 0] / proj_z
        v = proj[:, 1] / proj_z

        # ===============================
        # FIX 2: Validity mask (CRITICAL)
        # ===============================
        u_norm = (2 * u / (W - 1) - 1)
        v_norm = (2 * v / (H - 1) - 1)

        valid_mask = (
            (u_norm > -1) & (u_norm < 1) &
            (v_norm > -1) & (v_norm < 1) &
            (proj_z > 1e-3)
        ).float()

        u_norm = u_norm.view(B, D, H, W)
        v_norm = v_norm.view(B, D, H, W)
        valid_mask = valid_mask.view(B, D, H, W)

        grid = torch.stack([u_norm, v_norm], dim=-1).view(B, D * H, W, 2)

        # ---- Warp ----
        warped = F.grid_sample(
            src_feat,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        ).view(B, C, D, H, W)

        # ===============================
        # FIX 3: Apply mask
        # ===============================
        warped = warped * valid_mask.unsqueeze(1)

        warped_fp32 = warped.to(torch.float32)

        volume_sum = volume_sum + warped_fp32
        volume_sq_sum = volume_sq_sum + (warped_fp32 ** 2)

    # ===============================
    # Variance cost
    # ===============================
    avg = volume_sum / num_views
    cost = (volume_sq_sum / num_views) - (avg ** 2)

    cost = cost.clamp(min=0.0).to(ref_feat.dtype)

    return cost


# ===============================
# BLOCK
# ===============================
class Conv3dBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(out_ch, eps=1e-5),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# ===============================
# REGULARIZER
# ===============================
class CostRegTransformer(nn.Module):
    def __init__(self, in_ch):
        super().__init__()

        self.conv0 = Conv3dBlock(in_ch, 8)
        self.conv1 = Conv3dBlock(8, 16, stride=2)
        self.conv2 = Conv3dBlock(16, 32, stride=2)

        self.up1 = nn.ConvTranspose3d(32, 16, 3, stride=2, padding=1)
        self.up0 = nn.ConvTranspose3d(16, 8, 3, stride=2, padding=1)

        self.prob = nn.Conv3d(8, 1, 3, padding=1)

    def forward(self, x):
        c0 = self.conv0(x)
        c1 = self.conv1(c0)
        c2 = self.conv2(c1)

        u1 = self.up1(c2)
        if u1.shape != c1.shape:
            u1 = F.interpolate(u1, size=c1.shape[2:], mode='trilinear', align_corners=False)
        u1 = u1 + c1

        u0 = self.up0(u1)
        if u0.shape != c0.shape:
            u0 = F.interpolate(u0, size=c0.shape[2:], mode='trilinear', align_corners=False)
        u0 = u0 + c0

        out = self.prob(u0)
        return out.squeeze(1)