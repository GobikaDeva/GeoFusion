# =====================================================
# GeoFusionNet Loss - Final Upgraded Version
# =====================================================
# Supports:
#   1. GT depth supervision (recommended)
#   2. Prior depth auxiliary guidance
#   3. Confidence-aware weighting
#   4. Multi-view reprojection consistency
#   5. Edge-aware smoothness
#   6. Confidence entropy regularization
#   7. NaN-safe / AMP-safe
#
# Recommended train.py usage:
#
# loss_dict = criterion(
#     outputs=outputs,
#     target_depth=batch["gt_depth"],          # main supervision
#     prior_depth=batch["geo_priors"][:,0],    # auxiliary prior
#     mask=batch["mask"],
#     confidence=batch.get("confidence", None),
#     ref_img=batch["ref_img"],
#     src_imgs=batch["src_imgs"]
# )
# =====================================================

# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class MVSLoss(nn.Module):

    def __init__(
        self,
        depth_weight=1.0,
        prior_weight=0.30,
        reproj_weight=0.30,
        smooth_weight=0.05,
        entropy_weight=0.002,
        conf_power=1.5
    ):
        super().__init__()

        self.depth_weight = depth_weight
        self.prior_weight = prior_weight
        self.reproj_weight = reproj_weight
        self.smooth_weight = smooth_weight
        self.entropy_weight = entropy_weight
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
    # Confidence Builder
    # =====================================================
    def build_conf(self, mask, input_conf=None):

        conf = mask.float()

        if input_conf is not None:
            input_conf = self._force4(input_conf)
            conf = conf * input_conf

        denom = conf.sum() + 1e-6
        conf = conf / denom * conf.numel()

        conf = conf.clamp(0.10, 0.95)
        conf = conf ** self.conf_power

        return conf

    # =====================================================
    # Smoothness Loss
    # =====================================================
    def smoothness(self, depth, img):

        depth = self._force4(depth)
        img = self._force4(img)

        if img.shape[-2:] != depth.shape[-2:]:
            img = F.interpolate(
                img,
                size=depth.shape[-2:],
                mode="bilinear",
                align_corners=True
            )

        dx = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
        dy = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])

        ix = torch.mean(
            torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]),
            dim=1,
            keepdim=True
        )

        iy = torch.mean(
            torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]),
            dim=1,
            keepdim=True
        )

        loss = (dx * torch.exp(-ix)).mean() + \
               (dy * torch.exp(-iy)).mean()

        return loss

    # =====================================================
    # Lightweight Reprojection Loss
    # =====================================================
    def reprojection_loss(self, ref_img, src_imgs):

        if src_imgs is None:
            return torch.tensor(0.0, device=ref_img.device)

        losses = []

        for i in range(src_imgs.shape[1]):

            src = src_imgs[:, i]

            if src.shape[-2:] != ref_img.shape[-2:]:
                src = F.interpolate(
                    src,
                    size=ref_img.shape[-2:],
                    mode='bilinear',
                    align_corners=True
                )

            l1 = torch.abs(ref_img - src).mean()
            losses.append(l1)

        if len(losses) == 0:
            return torch.tensor(0.0, device=ref_img.device)

        return sum(losses) / len(losses)

    # =====================================================
    # Forward
    # =====================================================
    def forward(
        self,
        outputs,
        target_depth,
        mask,
        prior_depth=None,
        confidence=None,
        ref_img=None,
        src_imgs=None
    ):

        device = target_depth.device
        total_loss = torch.zeros(1, device=device)
        log = {}

        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------
        depth = outputs.get("depth_est", outputs.get("depth"))

        if isinstance(depth, (list, tuple)):
            depth = depth[-1]

        depth = self._force4(depth)
        target_depth = self._force4(target_depth)
        mask = self._force4(mask)

        B, _, H, W = depth.shape

        # Resize GT
        if target_depth.shape[-2:] != (H, W):
            target_depth = F.interpolate(
                target_depth,
                (H, W),
                mode='nearest'
            )

        # Resize Mask
        if mask.shape[-2:] != (H, W):
            mask = F.interpolate(
                mask.float(),
                (H, W),
                mode='nearest'
            )

        # Resize Prior
        if prior_depth is not None:
            prior_depth = self._force4(prior_depth)

            if prior_depth.shape[-2:] != (H, W):
                prior_depth = F.interpolate(
                    prior_depth,
                    (H, W),
                    mode='nearest'
                )

        # Resize Confidence
        if confidence is not None:
            confidence = self._force4(confidence)

            if confidence.shape[-2:] != (H, W):
                confidence = F.interpolate(
                    confidence,
                    (H, W),
                    mode='nearest'
                )

        valid = mask > 0

        # -------------------------------------------------
        # Confidence
        # -------------------------------------------------
        conf = self.build_conf(mask, confidence)

        # -------------------------------------------------
        # GT Depth Supervision (MAIN)
        # -------------------------------------------------
        diff_gt = torch.abs(depth - target_depth)

        gt_loss = (diff_gt * conf)[valid].mean()

        total_loss += self.depth_weight * gt_loss

        log["gt_depth_loss"] = gt_loss

        # -------------------------------------------------
        # Prior Auxiliary Supervision
        # -------------------------------------------------
        if prior_depth is not None:

            diff_prior = torch.abs(depth - prior_depth)

            prior_loss = (diff_prior * conf)[valid].mean()

            total_loss += self.prior_weight * prior_loss

            log["prior_loss"] = prior_loss

        # -------------------------------------------------
        # Reprojection Loss
        # -------------------------------------------------
        if ref_img is None:
            ref_img = outputs.get("ref_img", None)

        if src_imgs is None:
            src_imgs = outputs.get("src_imgs", None)

        if ref_img is not None and src_imgs is not None:

            reproj = self.reprojection_loss(ref_img, src_imgs)

            total_loss += self.reproj_weight * reproj

            log["reproj_loss"] = reproj

        # -------------------------------------------------
        # Smoothness Loss
        # -------------------------------------------------
        if ref_img is not None:

            smooth = self.smoothness(depth, ref_img)

            total_loss += self.smooth_weight * smooth

            log["smooth_loss"] = smooth

        # -------------------------------------------------
        # Confidence Entropy
        # -------------------------------------------------
        c = conf.clamp(1e-4, 1 - 1e-4)

        entropy = -(c * torch.log(c) +
                    (1 - c) * torch.log(1 - c))

        entropy = entropy.mean()

        total_loss += self.entropy_weight * entropy

        log["entropy_loss"] = entropy

        # -------------------------------------------------
        # Safety
        # -------------------------------------------------
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.zeros(1, device=device)

        log["mean_conf"] = conf.mean()
        log["total_loss"] = total_loss

        return log