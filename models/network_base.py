# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoder import DualStreamEncoder
from models.regularization import CostRegTransformer, build_cost_volume


class GeoFusionNet(nn.Module):
    """
    Final Corrected GeoFusionNet

    Fixes Included
    --------------
    1. Proper feature extraction for all views
    2. Uses REAL depth values in cost volume (not normalized fake depths)
    3. Stable softmax probability volume
    4. Soft-argmax depth regression using actual depth hypotheses
    5. Confidence estimation
    6. AMP-safe / NaN-safe
    7. Training-ready with GT supervision
    """

    def __init__(self):
        super().__init__()

        # -----------------------------------------
        # Feature Encoder
        # -----------------------------------------
        self.encoder = DualStreamEncoder()

        # -----------------------------------------
        # Cost Volume Regularizer
        # -----------------------------------------
        self.regularizer = CostRegTransformer(in_ch=32)

    # =====================================================
    # Utility
    # =====================================================
    def extract_feat(self, img, prior):
        feat = self.encoder(img, prior)

        if isinstance(feat, (list, tuple)):
            feat = feat[-1]

        return feat

    # =====================================================
    # Forward
    # =====================================================
    def forward(self, batch):

        imgs = batch["imgs"]                 # (B,V,3,H,W)
        priors = batch["geo_priors"]        # (B,V,1,H,W)
        intrinsics = batch["intrinsics"]    # (B,V,3,3)
        extrinsics = batch["extrinsics"]    # (B,V,4,4)
        depth_vals = batch["depth_values"]  # (B,D)

        B, V, _, H, W = imgs.shape
        device = imgs.device

        # =================================================
        # 1. Feature Extraction
        # =================================================
        ref_feat = self.extract_feat(
            imgs[:, 0],
            priors[:, 0]
        )

        src_feats = []

        for i in range(1, V):
            feat = self.extract_feat(
                imgs[:, i],
                priors[:, i]
            )
            src_feats.append(feat)

        # =================================================
        # 2. Build Cost Volume
        # IMPORTANT:
        # Use REAL depth hypotheses
        # =================================================
        volume = build_cost_volume(
            ref_feat,
            src_feats,
            intrinsics,
            extrinsics,
            depth_vals
        )

        # =================================================
        # 3. Regularization Network
        # =================================================
        logits = self.regularizer(volume)

        # Expected shape: (B,D,H,W)
        if logits.dim() == 5:
            logits = logits.squeeze(1)

        # =================================================
        # 4. Stable Softmax
        # =================================================
        logits = logits - logits.max(dim=1, keepdim=True)[0]

        prob = F.softmax(logits, dim=1)
        prob = torch.clamp(prob, min=1e-8, max=1.0)

        # Renormalize after clamp
        prob = prob / (prob.sum(dim=1, keepdim=True) + 1e-8)

        _, D, Hc, Wc = prob.shape

        # =================================================
        # 5. Soft Argmax using REAL depth values
        # =================================================
        depth_hyp = depth_vals.view(B, D, 1, 1)

        depth = torch.sum(prob * depth_hyp, dim=1)   # (B,H,W)

        # =================================================
        # 6. Confidence Map
        # =================================================
        confidence = torch.max(prob, dim=1)[0]

        # =================================================
        # 7. Resize if needed
        # =================================================
        if Hc != H or Wc != W:

            depth = F.interpolate(
                depth.unsqueeze(1),
                size=(H, W),
                mode="bilinear",
                align_corners=False
            ).squeeze(1)

            confidence = F.interpolate(
                confidence.unsqueeze(1),
                size=(H, W),
                mode="bilinear",
                align_corners=False
            ).squeeze(1)

        # =================================================
        # 8. NaN / Inf Safety
        # =================================================
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        confidence = torch.nan_to_num(confidence, nan=0.0)

        # =================================================
        # Output
        # =================================================
        return {
            "depth": depth.unsqueeze(1),          # (B,1,H,W)
            "depth_est": depth.unsqueeze(1),      # compatibility
            "confidence": confidence.unsqueeze(1),

            "ref_img": imgs[:, 0],
            "src_imgs": imgs[:, 1:],

            "intrinsics": intrinsics,
            "extrinsics": extrinsics
        }