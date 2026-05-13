# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class MVSLoss(nn.Module):
    def __init__(self,
                 depth_weight=1.0,
                 photo_weight=0.5,
                 smooth_weight=0.1,
                 prob_weight=0.1):
        super(MVSLoss, self).__init__()

        self.depth_weight = depth_weight
        self.photo_weight = photo_weight
        self.smooth_weight = smooth_weight
        self.prob_weight = prob_weight

    def forward(self, outputs, target_depth, mask):

        device = target_depth.device

        total_loss = torch.tensor(0.0, device=device)

        loss_dict = {}

        # ============================
        # DEPTH LOSS
        # ============================
        depth = outputs.get('depth_est', outputs.get('depth'))

        if depth is not None:
            if depth.dim() == 3:
                depth = depth.unsqueeze(1)

            valid_mask = mask > 0

            if valid_mask.sum() > 0:
                depth_loss = F.l1_loss(
                    depth[valid_mask],
                    target_depth[valid_mask]
                )
            else:
                depth_loss = torch.zeros(1, device=device, requires_grad=True)

            total_loss = total_loss + self.depth_weight * depth_loss
            loss_dict["depth_loss"] = depth_loss

        # ============================
        # PHOTOMETRIC LOSS (if available)
        # ============================
        if "photo" in outputs:
            photo = outputs["photo"]

            # Ensure it's a tensor
            if isinstance(photo, torch.Tensor):
                photo_loss = photo.mean()
            else:
                photo_loss = torch.zeros(1, device=device, requires_grad=True)

            total_loss = total_loss + self.photo_weight * photo_loss
            loss_dict["photo_loss"] = photo_loss

        # ============================
        # SMOOTHNESS LOSS (simple gradient smoothness)
        # ============================
        if depth is not None:

            dx = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
            dy = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])

            smooth_loss = dx.mean() + dy.mean()

            total_loss = total_loss + self.smooth_weight * smooth_loss
            loss_dict["smooth_loss"] = smooth_loss

        # ============================
        # PROBABILITY LOSS (if exists)
        # ============================
        if "prob" in outputs:
            prob = outputs["prob"]

            if isinstance(prob, torch.Tensor):
                prob_loss = prob.mean()
            else:
                prob_loss = torch.zeros(1, device=device, requires_grad=True)

            total_loss = total_loss + self.prob_weight * prob_loss
            loss_dict["prob_loss"] = prob_loss

        # ============================
        # FINAL CHECK (IMPORTANT)
        # ============================
        if not total_loss.requires_grad:
            print("[ERROR] total_loss has no grad! Forcing dummy grad...")
            total_loss = total_loss + 0.0 * depth.mean()

        loss_dict["total_loss"] = total_loss

        return loss_dict