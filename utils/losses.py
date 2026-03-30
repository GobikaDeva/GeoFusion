import torch
import torch.nn as nn
import torch.nn.functional as F


class UnsupervisedLoss(nn.Module):
    def __init__(self, w_photo=1.0, w_geo=0.1):
        super().__init__()
        self.w_photo = w_photo
        self.w_geo = w_geo

    def forward(self, outputs, batch):

        est_depth = outputs['depth']              # [B,H,W]
        ref_img = outputs['ref_img']              # [B,3,H,W]
        src_imgs = outputs['src_imgs']            # [B,N,3,H,W]

        intrinsics = batch['intrinsics']          # [B,N+1,3,3]
        extrinsics = batch['extrinsics']          # [B,N+1,4,4]

        B, H, W = est_depth.shape
        device = est_depth.device

        # -------------------------------
        # ?? SAFE VIEW COUNT (CRITICAL FIX)
        # -------------------------------
        num_src_imgs = src_imgs.shape[1]
        num_ext = extrinsics.shape[1] - 1

        num_src = min(num_src_imgs, num_ext)

        if num_src == 0:
            print("[WARNING] No valid source views!")
            return torch.tensor(0.0, device=device), {"photo": 0.0, "geo": 0.0}

        # -------------------------------
        # Resize reference
        # -------------------------------
        ref_scaled = F.interpolate(ref_img, size=(H, W), mode='bilinear', align_corners=True)

        # -------------------------------
        # Intrinsics
        # -------------------------------
        K = intrinsics[:, 0].clone().float()

        orig_H, orig_W = 128.0, 160.0
        K[:, 0, 0] *= (W / orig_W)
        K[:, 0, 2] *= (W / orig_W)
        K[:, 1, 1] *= (H / orig_H)
        K[:, 1, 2] *= (H / orig_H)

        inv_K = torch.inverse(K)

        # -------------------------------
        # Pixel grid
        # -------------------------------
        y, x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )

        grid = torch.stack([x, y, torch.ones_like(x)], dim=0)
        grid = grid.reshape(3, -1)
        grid = grid.unsqueeze(0).repeat(B, 1, 1)

        photo_losses = []
        valid_masks = []

        # -------------------------------
        # ?? SAFE LOOP
        # -------------------------------
        for i in range(num_src):

            src_img_i = src_imgs[:, i]

            src_scaled = F.interpolate(
                src_img_i,
                size=(H, W),
                mode='bilinear',
                align_corners=True
            )

            # SAFE extrinsic indexing
            if (i + 1) >= extrinsics.shape[1]:
                print(f"[WARNING] Skipping view {i}")
                continue

            # -------------------------------
            # Relative pose
            # -------------------------------
            t_rel = torch.bmm(
                extrinsics[:, i + 1],
                torch.inverse(extrinsics[:, 0])
            )

            # -------------------------------
            # Backproject
            # -------------------------------
            pts_3d = torch.matmul(inv_K, grid)
            pts_3d = pts_3d * est_depth.reshape(B, 1, -1)

            ones = torch.ones((B, 1, pts_3d.size(-1)), device=device)
            pts_3d_h = torch.cat([pts_3d, ones], dim=1)

            pts_src = torch.matmul(t_rel, pts_3d_h)[:, :3]

            proj = torch.matmul(K, pts_src)

            depth_src = proj[:, 2]
            valid_depth = depth_src > 1e-3

            u = proj[:, 0] / (depth_src + 1e-6)
            v = proj[:, 1] / (depth_src + 1e-6)

            u_norm = (2.0 * u / (W - 1) - 1.0).reshape(B, H, W)
            v_norm = (2.0 * v / (H - 1) - 1.0).reshape(B, H, W)

            grid_sample_coords = torch.stack([u_norm, v_norm], dim=-1)

            mask = (u_norm.abs() < 1) & (v_norm.abs() < 1) & valid_depth.reshape(B, H, W)

            warped = F.grid_sample(
                src_scaled,
                grid_sample_coords,
                align_corners=True,
                padding_mode='zeros'
            )

            photo = torch.abs(ref_scaled - warped).mean(1, keepdim=True)

            photo_losses.append(photo)
            valid_masks.append(mask.unsqueeze(1).float())

        # -------------------------------
        # SAFE CONCAT
        # -------------------------------
        if len(photo_losses) == 0:
            print("[WARNING] No valid projections!")
            return torch.tensor(0.0, device=device), {"photo": 0.0, "geo": 0.0}

        photo_losses = torch.cat(photo_losses, dim=1)
        valid_masks = torch.cat(valid_masks, dim=1)

        # -------------------------------
        # Robust aggregation
        # -------------------------------
        photo_losses[valid_masks == 0] = 10.0

        min_photo, _ = torch.min(photo_losses, dim=1)

        pixel_is_valid = (valid_masks.sum(dim=1) > 0).float()

        total_photo = (min_photo * pixel_is_valid).sum() / (pixel_is_valid.sum() + 1e-6)

        # -------------------------------
        # Smoothness
        # -------------------------------
        geo_loss = self.smoothness(est_depth, ref_scaled)

        total_loss = self.w_photo * total_photo + self.w_geo * geo_loss

        return total_loss, {
            "photo": total_photo.item(),
            "geo": geo_loss.item()
        }

    def smoothness(self, depth, img):

        if depth.dim() == 3:
            depth = depth.unsqueeze(1)

        d_dx = depth[:, :, :, 1:] - depth[:, :, :, :-1]
        d_dy = depth[:, :, 1:, :] - depth[:, :, :-1, :]

        img_gray = img.mean(1, keepdim=True)

        i_dx = img_gray[:, :, :, 1:] - img_gray[:, :, :, :-1]
        i_dy = img_gray[:, :, 1:, :] - img_gray[:, :, :-1, :]

        return (d_dx.abs() * torch.exp(-i_dx.abs())).mean() + \
               (d_dy.abs() * torch.exp(-i_dy.abs())).mean()