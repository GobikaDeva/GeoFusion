
# -*- coding: utf-8 -*-

"""
GeoFusionNet Self-Supervised Loss
=================================

FINAL GEOMETRICALLY STABLE VERSION

FIXES
-----
1. Stable reprojection
2. Anti-collapse variance loss
3. Direct depth supervision
4. Stable confidence weighting
5. AMP-safe operations
6. Stable entropy regularization
7. NaN/Inf sanitization
8. Stable valid masking
9. Gradient-safe reprojection
10. Geometric stabilization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MVSLoss(nn.Module):

    def __init__(
        self,
        reproj_weight=0.15,
        smooth_weight=0.05,
        entropy_weight=0.002,
        depth_weight=0.1,
        variance_weight=0.01,
        conf_power=1.5
    ):

        super().__init__()

        self.reproj_weight = reproj_weight
        self.smooth_weight = smooth_weight
        self.entropy_weight = entropy_weight
        self.depth_weight = depth_weight
        self.variance_weight = variance_weight
        self.conf_power = conf_power

    # =====================================================
    # Utility
    # =====================================================
    def _force4(self, x):

        if x is None:
            return None

        if x.dim() == 5:
            x = x[:, 0]

        if x.dim() == 3:
            x = x.unsqueeze(1)

        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)

        return x

    # =====================================================
    # Confidence
    # =====================================================
    def build_conf(self, mask, input_conf=None):

        conf = mask.float()

        if input_conf is not None:

            input_conf = self._force4(input_conf)

            conf = conf * input_conf.float()

        conf = torch.nan_to_num(
            conf,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        denom = torch.clamp(
            conf.sum(),
            min=1e-6
        )

        conf = conf / denom

        conf = conf * conf.numel()

        conf = torch.clamp(
            conf,
            min=0.25,
            max=1.0
        )

        conf = conf ** self.conf_power

        conf = torch.nan_to_num(
            conf,
            nan=0.25,
            posinf=1.0,
            neginf=0.25
        )

        return conf.detach()

    # =====================================================
    # Smoothness
    # =====================================================
    def smoothness(self, depth, img):

        depth = self._force4(depth)
        img = self._force4(img)

        if img.shape[-2:] != depth.shape[-2:]:

            img = F.interpolate(
                img,
                size=depth.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        depth_mean = torch.mean(
            depth,
            dim=[2, 3],
            keepdim=True
        )

        depth = depth / (
            depth_mean + 1e-6
        )

        dx = torch.abs(
            depth[:, :, :, :-1] -
            depth[:, :, :, 1:]
        )

        dy = torch.abs(
            depth[:, :, :-1, :] -
            depth[:, :, 1:, :]
        )

        ix = torch.mean(
            torch.abs(
                img[:, :, :, :-1] -
                img[:, :, :, 1:]
            ),
            dim=1,
            keepdim=True
        )

        iy = torch.mean(
            torch.abs(
                img[:, :, :-1, :] -
                img[:, :, 1:, :]
            ),
            dim=1,
            keepdim=True
        )

        smooth_x = dx * torch.exp(-ix)
        smooth_y = dy * torch.exp(-iy)

        smooth = (
            smooth_x.mean() +
            smooth_y.mean()
        )

        smooth = torch.nan_to_num(
            smooth,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return smooth

    # =====================================================
    # Backproject
    # =====================================================
    def backproject_depth(
        self,
        depth,
        K
    ):

        depth = depth.float()
        K = K.float()

        B, _, H, W = depth.shape

        device = depth.device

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

        ones = torch.ones_like(x)

        pix = torch.stack(
            [x, y, ones],
            dim=0
        )

        pix = pix.view(3, -1)

        pix = pix.unsqueeze(0).repeat(B, 1, 1)

        inv_K = torch.linalg.pinv(K)

        inv_K = torch.nan_to_num(
            inv_K,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        rays = torch.matmul(
            inv_K,
            pix
        )

        depth_flat = depth.view(B, 1, -1)

        pts = rays * depth_flat

        pts = torch.nan_to_num(
            pts,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return pts

    # =====================================================
    # Project
    # =====================================================
    def project_points(
        self,
        pts,
        K,
        T,
        H,
        W
    ):

        pts = pts.float()
        K = K.float()
        T = T.float()

        B, _, HW = pts.shape

        ones = torch.ones(
            (B, 1, HW),
            device=pts.device,
            dtype=torch.float32
        )

        pts_h = torch.cat(
            [pts, ones],
            dim=1
        )

        cam_pts = torch.matmul(
            T,
            pts_h
        )[:, :3]

        proj = torch.matmul(
            K,
            cam_pts
        )

        z = proj[:, 2:3]

        z = torch.where(
            z.abs() < 1e-3,
            torch.full_like(z, 1e-3),
            z
        )

        u = proj[:, 0:1] / z
        v = proj[:, 1:2] / z

        u_norm = (
            2.0 * u / max(W - 1, 1)
        ) - 1.0

        v_norm = (
            2.0 * v / max(H - 1, 1)
        ) - 1.0

        grid = torch.cat(
            [u_norm, v_norm],
            dim=1
        )

        grid = grid.permute(0, 2, 1)

        grid = grid.view(B, H, W, 2)

        grid = torch.nan_to_num(
            grid,
            nan=0.0,
            posinf=2.0,
            neginf=-2.0
        )

        return grid

    # =====================================================
    # Warp Source
    # =====================================================
    def warp_source(
        self,
        ref_depth,
        src_img,
        K_ref,
        K_src,
        E_ref,
        E_src
    ):

        B, _, H, W = ref_depth.shape

        pts = self.backproject_depth(
            ref_depth,
            K_ref
        )

        E_ref_inv = torch.linalg.pinv(
            E_ref.float()
        )

        T = torch.matmul(
            E_src.float(),
            E_ref_inv
        )

        grid = self.project_points(
            pts,
            K_src,
            T,
            H,
            W
        )

        grid = torch.clamp(
            grid,
            min=-2.0,
            max=2.0
        )

        warped = F.grid_sample(
            src_img.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True
        )

        valid = (
            (grid[..., 0] > -1.0) &
            (grid[..., 0] < 1.0) &
            (grid[..., 1] > -1.0) &
            (grid[..., 1] < 1.0)
        )

        valid = valid.float().unsqueeze(1)

        depth_valid = (
            ref_depth > 1e-3
        ).float()

        valid = valid * depth_valid

        warped = warped * valid

        return warped, valid

    # =====================================================
    # Charbonnier
    # =====================================================
    def charbonnier_loss(
        self,
        x,
        eps=1e-3
    ):

        return torch.sqrt(
            x * x + eps * eps
        )

    # =====================================================
    # Reprojection
    # =====================================================
    def reprojection_loss(
        self,
        depth,
        ref_img,
        src_imgs,
        intrinsics,
        extrinsics,
        conf
    ):

        B, _, H, W = depth.shape

        losses = []

        K_ref = intrinsics[:, 0]
        E_ref = extrinsics[:, 0]

        for i in range(src_imgs.shape[1]):

            src = src_imgs[:, i]

            if src.shape[-2:] != (H, W):

                src = F.interpolate(
                    src,
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False
                )

            K_src = intrinsics[:, i + 1]
            E_src = extrinsics[:, i + 1]

            warped, valid = self.warp_source(
                depth,
                src,
                K_ref,
                K_src,
                E_ref,
                E_src
            )

            photometric = self.charbonnier_loss(
                ref_img - warped
            )

            photometric = photometric.mean(
                dim=1,
                keepdim=True
            )

            weighted = (
                photometric *
                conf *
                valid
            )

            denom = torch.clamp(
                (conf * valid).sum(),
                min=1e-6
            )

            loss = weighted.sum() / denom

            losses.append(loss)

        if len(losses) == 0:

            return torch.zeros(
                1,
                device=depth.device
            )

        reproj = sum(losses) / len(losses)

        reproj = torch.nan_to_num(
            reproj,
            nan=0.0
        )

        return reproj

    # =====================================================
    # Forward
    # =====================================================
    def forward(
        self,
        outputs,
        mask,
        confidence=None,
        ref_img=None,
        src_imgs=None,
        gt_depth=None
    ):

        device = mask.device

        total_loss = torch.zeros(
            1,
            device=device
        )

        log = {}

        depth = outputs.get(
            "depth_est",
            outputs.get("depth")
        )

        if isinstance(depth, (list, tuple)):
            depth = depth[-1]

        depth = self._force4(depth)

        depth = torch.clamp(
            depth,
            min=1e-3,
            max=1000.0
        )

        depth = torch.nan_to_num(
            depth,
            nan=1e-3,
            posinf=1000.0,
            neginf=1e-3
        )

        mask = self._force4(mask)

        B, _, H, W = depth.shape

        if mask.shape[-2:] != (H, W):

            mask = F.interpolate(
                mask.float(),
                size=(H, W),
                mode="nearest"
            )

        if confidence is not None:

            confidence = self._force4(
                confidence
            )

            if confidence.shape[-2:] != (H, W):

                confidence = F.interpolate(
                    confidence,
                    size=(H, W),
                    mode="nearest"
                )

        conf = self.build_conf(
            mask,
            confidence
        )

        if ref_img is None:
            ref_img = outputs.get("ref_img")

        if src_imgs is None:
            src_imgs = outputs.get("src_imgs")

        intrinsics = outputs.get(
            "intrinsics"
        )

        extrinsics = outputs.get(
            "extrinsics"
        )

        # =================================================
        # Reprojection
        # =================================================
        if (
            ref_img is not None and
            src_imgs is not None and
            intrinsics is not None and
            extrinsics is not None
        ):

            reproj = self.reprojection_loss(
                depth,
                ref_img,
                src_imgs,
                intrinsics,
                extrinsics,
                conf
            )

            total_loss += (
                self.reproj_weight *
                reproj
            )

            log["reproj_loss"] = reproj

        # =================================================
        # Smoothness
        # =================================================
        if ref_img is not None:

            smooth = self.smoothness(
                depth,
                ref_img
            )

            total_loss += (
                self.smooth_weight *
                smooth
            )

            log["smooth_loss"] = smooth

        # =================================================
        # Direct Depth Supervision
        # =================================================
        if gt_depth is not None:

            gt_depth = self._force4(gt_depth)

            if gt_depth.shape[-2:] != (H, W):

                gt_depth = F.interpolate(
                    gt_depth,
                    size=(H, W),
                    mode="nearest"
                )

            valid_mask = (
                (gt_depth > 1e-3) &
                torch.isfinite(gt_depth)
            )

            valid_mask = valid_mask.float()

            if valid_mask.sum() > 100:

                depth_loss = F.l1_loss(
                    depth[valid_mask.bool()],
                    gt_depth[valid_mask.bool()]
                )

                depth_loss = torch.nan_to_num(
                    depth_loss,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0
                )

                total_loss += (
                    self.depth_weight *
                    depth_loss
                )

                log["depth_loss"] = depth_loss

        # =================================================
        # Variance Loss (Anti-collapse)
        # =================================================
        depth_std = depth.std()

        variance_loss = 1.0 / (
            depth_std + 1e-6
        )

        variance_loss = torch.clamp(
            variance_loss,
            min=0.0,
            max=100.0
        )

        variance_loss = torch.nan_to_num(
            variance_loss,
            nan=0.0,
            posinf=100.0,
            neginf=0.0
        )

        total_loss += (
            self.variance_weight *
            variance_loss
        )

        log["variance_loss"] = variance_loss

        # =================================================
        # Entropy
        # =================================================
        c = conf.clamp(
            min=1e-4,
            max=1.0 - 1e-4
        )

        entropy = -(
            c * torch.log(c) +
            (1.0 - c) *
            torch.log(1.0 - c)
        )

        entropy = entropy.mean()

        entropy = torch.nan_to_num(
            entropy,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        total_loss += (
            self.entropy_weight *
            entropy
        )

        log["entropy_loss"] = entropy

        # =================================================
        # Final sanitize
        # =================================================
        total_loss = torch.nan_to_num(
            total_loss,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        total_loss = torch.clamp(
            total_loss,
            min=0.0,
            max=1000.0
        )

        log["mean_conf"] = conf.mean()

        log["depth_std"] = depth_std

        log["total_loss"] = total_loss

        return log

