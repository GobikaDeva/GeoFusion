# -*- coding: utf-8 -*-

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
        conf_power=1.5,
        use_edge_smoothness=True,
        edge_smooth_weight=0.02,
        use_confidence_supervision=True,
        confidence_weight=0.02,
        use_geometric_consistency=True,
        geometric_weight=0.05
    ):
        super().__init__()
        self.reproj_weight = reproj_weight
        self.smooth_weight = smooth_weight
        self.entropy_weight = entropy_weight
        self.depth_weight = depth_weight
        self.variance_weight = variance_weight
        self.conf_power = conf_power
        
        self.use_edge_smoothness = use_edge_smoothness
        self.edge_smooth_weight = edge_smooth_weight
        self.use_confidence_supervision = use_confidence_supervision
        self.confidence_weight = confidence_weight
        self.use_geometric_consistency = use_geometric_consistency
        self.geometric_weight = geometric_weight

    def edge_aware_smoothness(self, depth, img):
        depth = self._force4(depth)
        img = self._force4(img)
        if img.shape[-2:] != depth.shape[-2:]:
            img = F.interpolate(img, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        
        mean_depth = torch.clamp(depth.mean(dim=[2, 3], keepdim=True), min=1e-3)
        depth = depth / mean_depth
        
        grad_depth_x = torch.abs(depth[:, :, :, 1:] - depth[:, :, :, :-1])
        grad_depth_y = torch.abs(depth[:, :, 1:, :] - depth[:, :, :-1, :])
        grad_img_x = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]), dim=1, keepdim=True)
        grad_img_y = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]), dim=1, keepdim=True)
        weight_x = torch.exp(-5.0 * grad_img_x)
        weight_y = torch.exp(-5.0 * grad_img_y)
        loss = (grad_depth_x * weight_x).mean() + (grad_depth_y * weight_y).mean()
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def smoothness(self, depth, img):
        """
        Computes the standard smoothness loss.
        """
        depth = self._force4(depth)
        img = self._force4(img)
        
        # Calculate gradients
        grad_depth_x = torch.abs(depth[:, :, :, 1:] - depth[:, :, :, :-1])
        grad_depth_y = torch.abs(depth[:, :, 1:, :] - depth[:, :, :-1, :])
        
        # Calculate image gradients to weight depth gradients
        grad_img_x = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]), dim=1, keepdim=True)
        grad_img_y = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]), dim=1, keepdim=True)
        
        # Apply weighting
        weight_x = torch.exp(-grad_img_x)
        weight_y = torch.exp(-grad_img_y)
        
        loss = (grad_depth_x * weight_x).mean() + (grad_depth_y * weight_y).mean()
        return loss

    def confidence_supervision_loss(self, pred_conf, pseudo_conf):
        """
        Calculates loss using binary_cross_entropy_with_logits for AMP safety.
        Expects pred_conf to be raw logits.
        """
        # Ensure correct shape
        pred_conf = self._force4(pred_conf)
        pseudo_conf = self._force4(pseudo_conf).detach()

        # Clamp pseudo targets to stabilize training, but do not clamp logits
        pseudo_conf = pseudo_conf.clamp(1e-4, 1.0 - 1e-4)

        # F.binary_cross_entropy_with_logits is safe for autocast
        loss = F.binary_cross_entropy_with_logits(pred_conf, pseudo_conf)
        
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
    def geometric_consistency_loss(self, depth, intrinsics, extrinsics):
        depth = self._force4(depth)
        
        if intrinsics is None or extrinsics is None or extrinsics.shape[1] < 2:
            return depth.new_tensor(0.0)
            
        pts = self.backproject_depth(depth, intrinsics[:, 0])
        E_ref, E_src = extrinsics[:, 0], extrinsics[:, 1]
        T = torch.matmul(E_src, torch.linalg.pinv(E_ref))
        reproj_grid = self.project_points(pts, intrinsics[:, 0], T, depth.shape[-2], depth.shape[-1])
        reproj_depth = F.grid_sample(depth, reproj_grid, mode="bilinear", align_corners=True, padding_mode="border")
        
        valid = (depth > 1e-3).float()
        loss = F.smooth_l1_loss(depth * valid, reproj_depth * valid)
        loss = torch.clamp(loss, min=0.0, max=5.0)
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
 
    def backproject_depth(self, depth, intrinsics):
        """
        Backprojects depth map to 3D point cloud.
        """
        batch, _, h, w = depth.shape
        # Create grid
        y, x = torch.meshgrid([torch.arange(0, h, device=depth.device), 
                               torch.arange(0, w, device=depth.device)], indexing='ij')
        x = x.flatten().float().view(1, 1, h, w)
        y = y.flatten().float().view(1, 1, h, w)
        
        # Calculate camera coordinates
        fx, fy = intrinsics[:, 0, 0].view(-1, 1, 1, 1), intrinsics[:, 1, 1].view(-1, 1, 1, 1)
        cx, cy = intrinsics[:, 0, 2].view(-1, 1, 1, 1), intrinsics[:, 1, 2].view(-1, 1, 1, 1)
        
        z = depth
        x = (x - cx) * z / fx
        y = (y - cy) * z / fy
        
        return torch.cat([x, y, z], dim=1)

    def project_points(self, pts, intrinsics, extrinsics, h, w):
        """
        Projects 3D points to 2D image coordinates.
        """
        # Apply transformation
        batch = pts.shape[0]
        ones = torch.ones(batch, 1, h, w, device=pts.device)
        pts_hom = torch.cat([pts, ones], dim=1).view(batch, 4, -1)
        
        pts_trans = torch.bmm(extrinsics, pts_hom)
        pts_trans = pts_trans[:, :3, :]
        
        # Camera projection
        pts_proj = torch.bmm(intrinsics, pts_trans)
        pts_proj = pts_proj[:, :2, :] / pts_proj[:, 2:, :].clamp(min=1e-6)
        
        # Normalize to [-1, 1] for grid_sample
        pts_proj[:, 0, :] = pts_proj[:, 0, :] / ((w - 1) / 2) - 1
        pts_proj[:, 1, :] = pts_proj[:, 1, :] / ((h - 1) / 2) - 1
        
        return pts_proj.view(batch, 2, h, w).permute(0, 2, 3, 1)
  
    def _force4(self, x):
        """
        Ensures the input tensor x has 4 dimensions.
        If it has 3, it adds a channel dimension.
        """
        if x.dim() == 3:
            return x.unsqueeze(1)
        return x
    
    def reprojection_loss(
        self,
        depth,
        ref_img,
        src_imgs,
        intrinsics,
        extrinsics,
        conf=None
    ):
        depth = self._force4(depth)
        ref_img = self._force4(ref_img)
        
        pts = self.backproject_depth(
            depth,
            intrinsics[:, 0]
        )

        reproj_losses = []
        num_views = extrinsics.shape[1] - 1

        for i in range(num_views):
            E_ref = extrinsics[:, 0]
            E_src = extrinsics[:, i + 1]

            T = torch.matmul(
                E_src,
                torch.linalg.pinv(E_ref)
            )

            reproj_grid = self.project_points(
                pts,
                intrinsics[:, 0],
                T,
                depth.shape[-2],
                depth.shape[-1]
            )

            warped_img = F.grid_sample(
                src_imgs[:, i],
                reproj_grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True
            )

            # --------------------------------------------------
            # Stage 2 Fix 1
            # Valid reprojection mask
            # --------------------------------------------------
            valid_mask = (
                (reproj_grid[..., 0] >= -1.0)
                &
                (reproj_grid[..., 0] <= 1.0)
                &
                (reproj_grid[..., 1] >= -1.0)
                &
                (reproj_grid[..., 1] <= 1.0)
            ).unsqueeze(1).float()

            # --------------------------------------------------
            # Photometric Error
            # --------------------------------------------------
            photo_error = torch.abs(
                warped_img - ref_img
            ).mean(
                dim=1,
                keepdim=True
            )

            photo_error = photo_error * valid_mask

            # --------------------------------------------------
            # Stage 2 Fix 2
            # Confidence weighting
            # --------------------------------------------------
            if conf is not None:
                conf_local = self._force4(conf)

                if conf_local.shape[-2:] != photo_error.shape[-2:]:
                    conf_local = F.interpolate(
                        conf_local,
                        size=photo_error.shape[-2:],
                        mode="bilinear",
                        align_corners=False
                    )

                conf_local = (
                    conf_local
                    .detach()
                    .clamp(0.05, 1.0)
                )

                photo_error = photo_error * conf_local

            # --------------------------------------------------
            # Stage 2 Fix 3
            # Stable averaging
            # --------------------------------------------------
            valid_pixels = valid_mask.sum().clamp(min=1.0)
            loss = photo_error.sum() / valid_pixels

            loss = torch.nan_to_num(
                loss,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            reproj_losses.append(loss)

        if len(reproj_losses) == 0:
            return depth.new_tensor(0.0)

        reproj_loss = torch.stack(
            reproj_losses
        ).mean()

        reproj_loss = torch.nan_to_num(
            reproj_loss,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return reproj_loss
    def forward(self, outputs, mask, confidence=None, ref_img=None, src_imgs=None, gt_depth=None):
        # 0. Initialize the log dictionary to prevent NameError
        log = {}
        total_loss = 0.0
        
        # Extract necessary inputs
        depth = outputs.get("depth")
        intrinsics = outputs.get("intrinsics")
        extrinsics = outputs.get("extrinsics")
        conf = outputs.get("confidence", confidence)

        # 1. Reprojection Loss
        reproj_loss = self.reprojection_loss(depth, ref_img, src_imgs, intrinsics, extrinsics, conf)
        total_loss += self.reproj_weight * reproj_loss
        log["reproj_loss"] = reproj_loss

        # 2. Geometric Consistency Loss (Mandatory Fix 2)
        if self.use_geometric_consistency:
            geo_loss = self.geometric_consistency_loss(depth, intrinsics, extrinsics)
            total_loss += self.geometric_weight * geo_loss
            log["geometric_loss"] = geo_loss

        # 3. Depth Supervision (if applicable)
        if gt_depth is not None:
            depth_loss = self.depth_loss(depth, gt_depth)
            total_loss += self.depth_weight * depth_loss
            log["depth_loss"] = depth_loss

        # 4. Confidence Supervision (Mandatory Fix 3)
        if self.use_confidence_supervision and conf is not None:
            pseudo_conf = torch.exp(-torch.abs(depth - F.avg_pool2d(depth, 3, 1, 1)))
            pseudo_conf = torch.nan_to_num(pseudo_conf, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.05, 0.95)
            conf_loss = self.confidence_supervision_loss(conf, pseudo_conf)
            total_loss += self.confidence_weight * conf_loss
            log["confidence_loss"] = conf_loss

        # 5. Smoothness and Edge-aware Smoothness (Mandatory Fix 1)
        smooth_loss = self.smoothness(depth, ref_img)
        total_loss += self.smooth_weight * smooth_loss
        log["smooth_loss"] = smooth_loss

        if self.use_edge_smoothness and ref_img is not None:
            edge_loss = self.edge_aware_smoothness(depth, ref_img)
            total_loss += self.edge_smooth_weight * edge_loss
            log["edge_smooth_loss"] = edge_loss

        # Finalize
        log["total_loss"] = total_loss
        
        return log
