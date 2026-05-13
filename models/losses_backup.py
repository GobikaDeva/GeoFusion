# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any


class MVSLoss(nn.Module):
    """
    FINAL STABLE: Hybrid Confidence-Aware MVS Loss

    Fixes:
      - No NaNs
      - Stable confidence normalization
      - Safe competition loss
      - Masked entropy
      - Gradient-safe everywhere
    """

    def __init__(
        self,
        depth_weight: float = 0.5,
        photo_weight: float = 1.0,
        smooth_weight: float = 0.1,
        conf_power: float = 1.5,
        entropy_weight: float = 0.005   # slightly reduced for stability
    ):
        super().__init__()
        self.depth_weight = depth_weight
        self.photo_weight = photo_weight
        self.smooth_weight = smooth_weight
        self.conf_power = conf_power
        self.entropy_weight = entropy_weight

    # ============================================================
    # Utility
    # ============================================================
    @staticmethod
    def _force_4d(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None

        if t.dim() == 5:
            t = t[:, 0]
        if t.dim() == 4 and t.shape[1] > 1:
            t = t[:, 0:1]
        elif t.dim() == 3:
            t = t.unsqueeze(1)
        elif t.dim() == 2:
            t = t.unsqueeze(0).unsqueeze(0)

        return t

    # ============================================================
    # Hybrid Confidence
    # ============================================================
    def build_confidence(self, outputs, mask, input_conf):

        conf = mask.float()

        # Input confidence
        if input_conf is not None:
            input_conf = self._force_4d(input_conf)
            conf = conf * input_conf

        # Photometric confidence (SAFE)
        if "photo_loss_map" in outputs:
            photo_err = self._force_4d(outputs["photo_loss_map"]).detach()
            photo_err = torch.clamp(photo_err, 0, 10)  # ?? prevent exp overflow
            conf = conf * torch.exp(-photo_err)

        # View consistency
        if "view_var" in outputs:
            view_var = self._force_4d(outputs["view_var"]).detach()
            view_var = torch.clamp(view_var, 0, 10)
            conf = conf * torch.exp(-view_var)

        # Mask
        valid_mask = (mask > 0).float()
        conf = conf * valid_mask

        # Stable normalization
        denom = valid_mask.sum() + 1e-6
        conf_mean = conf.sum() / denom
        conf = conf / (conf_mean + 1e-6)

        # Clamp
        conf = conf.clamp(0.1, 0.9)

        # Sharpen
        conf = conf ** self.conf_power

        return conf

    # ============================================================
    # Smoothness
    # ============================================================
    def edge_aware_smoothness(self, depth, img):

        depth = self._force_4d(depth)
        img = self._force_4d(img)

        _, _, H, W = depth.shape

        if img.shape[-2:] != (H, W):
            img = F.interpolate(img, size=(H, W), mode='bilinear', align_corners=True)

        d_dx = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
        d_dy = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])
        i_dx = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])
        i_dy = torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :])

        return (d_dx * torch.exp(-i_dx)).mean() + \
               (d_dy * torch.exp(-i_dy)).mean()

    # ============================================================
    # Forward
    # ============================================================
    def forward(self, outputs, target_depth, mask, confidence=None):

        device = target_depth.device
        total_loss = torch.zeros(1, device=device)

        loss_dict = {}

        depth = outputs.get('depth_est', outputs.get('depth'))

        if isinstance(depth, (list, tuple)):
            depth = depth[-1]

        if depth is not None:
            depth = self._force_4d(depth)

            B, _, H, W = depth.shape

            t_depth = self._force_4d(target_depth)[:B]
            t_mask = self._force_4d(mask)[:B]

            if confidence is not None:
                confidence = self._force_4d(confidence)[:B]

            # Resize
            if t_depth.shape[-2:] != (H, W):
                t_depth = F.interpolate(t_depth, (H, W), mode='nearest')
                t_mask = F.interpolate(t_mask, (H, W), mode='nearest')

                if confidence is not None:
                    confidence = F.interpolate(confidence, (H, W), mode='nearest')

            # Confidence
            hybrid_conf = self.build_confidence(outputs, t_mask, confidence)

            valid_mask = (t_mask > 0)

            if valid_mask.any():

                # =========================
                # PRIOR LOSS
                # =========================
                diff_prior = torch.abs(depth - t_depth)
                loss_prior = (hybrid_conf * diff_prior)[valid_mask].mean()

                # =========================
                # SELF LOSS (STABLE)
                # =========================
                if "photo_loss_map" in outputs:
                    diff_self = self._force_4d(outputs["photo_loss_map"])
                else:
                    dx = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
                    dy = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])
                    diff_self = F.pad(dx, (0, 1, 0, 0)) + F.pad(dy, (0, 0, 0, 1))

                loss_self = ((1 - hybrid_conf) * diff_self)[valid_mask].mean()

                # ?? FIX: NO DIVISION (removed unstable normalization)

                depth_loss = loss_prior + 0.3 * loss_self  # scaled instead

                total_loss = total_loss + self.depth_weight * depth_loss

                loss_dict["depth_loss"] = depth_loss
                loss_dict["loss_prior"] = loss_prior
                loss_dict["loss_self"] = loss_self
                loss_dict["mean_conf"] = hybrid_conf.mean()

                # =========================
                # ENTROPY (SAFE)
                # =========================
                conf = hybrid_conf.clamp(1e-4, 1 - 1e-4)

                entropy = - (conf * torch.log(conf) +
                             (1 - conf) * torch.log(1 - conf))

                entropy_loss = (entropy * valid_mask).sum() / (valid_mask.sum() + 1e-6)

                total_loss = total_loss + self.entropy_weight * entropy_loss
                loss_dict["conf_entropy"] = entropy_loss

        # =========================
        # Photometric
        # =========================
        if "photo_loss" in outputs:
            total_loss = total_loss + self.photo_weight * outputs["photo_loss"]
            loss_dict["photo_loss"] = outputs["photo_loss"]

        # =========================
        # Smoothness
        # =========================
        if depth is not None and "ref_img" in outputs:
            smooth_loss = self.edge_aware_smoothness(depth, outputs["ref_img"])
            total_loss = total_loss + self.smooth_weight * smooth_loss
            loss_dict["smooth_loss"] = smooth_loss

        loss_dict["total_loss"] = total_loss

        return loss_dict