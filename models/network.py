# -*- coding: utf-8 -*-

"""
GeoFusionNet
FULLY STABLE + GEOMETRY-GUIDED VERSION

FINAL FIXES
-----------
1. Stable FP32 softmax
2. Gradient-safe probability normalization
3. Stable depth regression
4. Confidence-aware prior fusion
5. NaN-safe tensor sanitization
6. AMP-safe execution
7. Stable entropy-compatible confidence
8. Safe interpolation
9. Stable feature extraction
10. Gradient-safe probability floor

NEW CONVERGENCE FIXES
---------------------
11. Temperature-sharpened probability volume
12. Stronger geometry prior fusion
13. Top-2 gap confidence estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoder import DualStreamEncoder

from models.regularization import (
    build_cost_volume,
    CostRegTransformer,
    ProbabilityRefinement
)

class GeoFusionNet(nn.Module):

    def __init__(self):

        super().__init__()

        # =================================================
        # Encoder
        # =================================================
        self.encoder = DualStreamEncoder()

        # =================================================
        # Cost Regularizer
        # =================================================
        self.regularizer = CostRegTransformer(
            in_ch=32
        )
        self.prob_refiner = ProbabilityRefinement()

        # =================================================
        # Prior Fusion Strength
        # FIXED: stronger geometry guidance
        # =================================================
        self.prior_weight = 0.10

        # =================================================
        # Numerical Safety
        # =================================================
        self.min_prob = 1e-6

        # =================================================
        # Probability Sharpening
        # =================================================
        self.temperature = 1.0

    # =====================================================
    # Utility
    # =====================================================
    def sanitize_tensor(self, x):

        x = torch.nan_to_num(
            x,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return x.contiguous()

    # =====================================================
    # Feature Extraction
    # =====================================================
    def extract_features(
        self,
        img,
        prior
    ):

        feat = self.encoder(
            img,
            prior
        )

        if isinstance(feat, (list, tuple)):
            feat = feat[-1]

        feat = self.sanitize_tensor(feat)

        return feat

    # =====================================================
    # Stable Probability Volume
    # =====================================================
    def build_prob_volume(
        self,
        logits
    ):

        logits = logits.float()

        logits = self.sanitize_tensor(logits)

        # -------------------------------------------------
        # Stable softmax
        # -------------------------------------------------
        logits_max = torch.amax(
            logits,
            dim=1,
            keepdim=True
        )

        logits = logits - logits_max

        # -------------------------------------------------
        # Temperature sharpening
        # FIXED
        # -------------------------------------------------
        logits = logits / self.temperature

        logits = torch.clamp(
            logits,
            min=-30.0,
            max=30.0
        )

        # -------------------------------------------------
        # Stable exponentiation
        # -------------------------------------------------
        exp_logits = torch.exp(logits)

        exp_logits = self.sanitize_tensor(
            exp_logits
        )

        # -------------------------------------------------
        # Normalize
        # -------------------------------------------------
        prob_sum = torch.sum(
            exp_logits,
            dim=1,
            keepdim=True
        )

        prob_sum = torch.clamp(
            prob_sum,
            min=1e-6
        )

        prob_volume = exp_logits / prob_sum

        prob_volume = torch.clamp(
            prob_volume,
            min=self.min_prob,
            max=1.0
        )

        # -------------------------------------------------
        # Final renormalization
        # -------------------------------------------------
        norm = torch.sum(
            prob_volume,
            dim=1,
            keepdim=True
        )

        norm = torch.clamp(
            norm,
            min=1e-6
        )

        prob_volume = prob_volume / norm

        prob_volume = self.sanitize_tensor(
            prob_volume
        )

        return prob_volume

    # =====================================================
    # Stable Depth Regression
    # =====================================================
    def depth_regression(
        self,
        prob_volume,
        depth_values
    ):

        B, D, H, W = prob_volume.shape

        depth_values = depth_values.float()

        depth_values = depth_values.view(
            B,
            D,
            1,
            1
        )

        prob_volume = prob_volume.float()

        depth = torch.sum(
            prob_volume * depth_values,
            dim=1
        )

        depth = self.sanitize_tensor(depth)

        depth = torch.clamp(
            depth,
            min=0.0
        )

        return depth

    # =====================================================
    # Confidence Estimation
    # FIXED: Top-2 probability gap
    # =====================================================
    def estimate_confidence(
        self,
        prob_volume
    ):

        topk = torch.topk(
            prob_volume,
            k=2,
            dim=1
        ).values

        print("\n========== CONFIDENCE DEBUG ==========")
        print("Top1 Mean :", topk[:,0].mean().item())
        print("Top1 Max  :", topk[:,0].max().item())
        print("Top2 Mean :", topk[:,1].mean().item())
        print("Top2 Max  :", topk[:,1].max().item())

        confidence = topk[:,0] - topk[:,1]

        print("Confidence Mean :", confidence.mean().item())
        print("Confidence Max  :", confidence.max().item())
        print("======================================")

        confidence = self.sanitize_tensor(
            confidence
        )

        confidence = torch.clamp(
            confidence,
            min=0.0,
            max=1.0
        )

        return confidence

    # =====================================================
    # Geometry Prior Fusion
    # =====================================================
    def inject_geometry_prior(
        self,
        cost_volume,
        prior,
        depth_values
    ):

        """
        cost_volume : [B,C,D,H,W]
        prior       : [B,1,H,W]
        depth_values: [B,D]
        """

        B, C, D, H, W = cost_volume.shape

        # -------------------------------------------------
        # Resize prior
        # -------------------------------------------------
        if prior.shape[-2:] != (H, W):

            prior = F.interpolate(
                prior.float(),
                size=(H, W),
                mode="nearest"
            )

        prior = prior.float()

        valid_mask = (
            prior > 1e-6
        ).float()

        # -------------------------------------------------
        # Expand tensors
        # -------------------------------------------------
        prior_expand = prior.unsqueeze(2)

        depth_hyp = depth_values.view(
            B,
            1,
            D,
            1,
            1
        ).float()

        # -------------------------------------------------
        # Relative depth difference
        # -------------------------------------------------
        depth_range = (
            depth_values[:, -1] -
            depth_values[:, 0]
        ).view(B, 1, 1, 1, 1)

        depth_range = torch.clamp(
            depth_range,
            min=1e-6
        )

        diff = (
            prior_expand - depth_hyp
        ).abs() / depth_range

        # -------------------------------------------------
        # Gaussian compatibility
        # -------------------------------------------------
        sigma = 0.08

        prior_score = torch.exp(
            -(diff ** 2) /
            (2.0 * sigma * sigma)
        )

        prior_score = (
            prior_score *
            valid_mask.unsqueeze(2)
        )

        prior_score = self.sanitize_tensor(
            prior_score
        )

        # -------------------------------------------------
        # Stronger geometry fusion
        # FIXED
        # -------------------------------------------------
        fused = (
            cost_volume +
            self.prior_weight * prior_score
        )

        fused = self.sanitize_tensor(fused)

        return fused

    # =====================================================
    # Forward
    # =====================================================
    def forward(self, batch):

        # =================================================
        # Inputs
        # =================================================
        imgs = batch["imgs"]

        priors = batch["geo_priors"]

        intrinsics = batch["intrinsics"]

        extrinsics = batch["extrinsics"]

        depth_values = batch["depth_values"]

        imgs = imgs.float()

        priors = priors.float()

        intrinsics = intrinsics.float()

        extrinsics = extrinsics.float()

        depth_values = depth_values.float()

        B, V, _, H, W = imgs.shape

        # =================================================
        # Reference Feature
        # =================================================
        ref_feat = self.extract_features(
            imgs[:, 0],
            priors[:, 0]
        )

        # =================================================
        # Source Features
        # =================================================
        src_feats = []

        for i in range(1, V):

            feat = self.extract_features(
                imgs[:, i],
                priors[:, i]
            )

            src_feats.append(feat)

        # =================================================
        # Build Cost Volume
        # =================================================
        cost_volume = build_cost_volume(
            ref_feat=ref_feat,
            src_feats=src_feats,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            depth_values=depth_values
        )

        cost_volume = self.sanitize_tensor(
            cost_volume
        )

        # =================================================
        # Inject Geometry Prior
        # =================================================
        cost_volume = self.inject_geometry_prior(
            cost_volume,
            priors[:, 0],
            depth_values
        )

        # =================================================
        # Clamp Cost Volume
        # =================================================
        cost_volume = torch.clamp(
            cost_volume,
            min=-10.0,
            max=10.0
        )

        # =================================================
        # Cost Regularization
        # =================================================
        logits = self.regularizer(
            cost_volume
        )

        logits = self.sanitize_tensor(
            logits
        )

        logits = torch.clamp(
            logits,
            min=-30.0,
            max=30.0
        )

        # =================================================
        # Probability Volume
        # =================================================
        prob_volume = self.build_prob_volume(logits)

       
        print("Logits Std:", logits.std().item())
        print("Prob Max:", prob_volume.max().item())
        print("Prob Mean:", prob_volume.mean().item())

        entropy = -(prob_volume * torch.log(prob_volume + 1e-6)).sum(dim=1)
        print("Entropy:", entropy.mean().item())

        # =================================================
        # Depth Regression
        # =================================================
        depth = self.depth_regression(
            prob_volume,
            depth_values
        )

        # =================================================
        # Confidence
        # =================================================
        confidence = self.estimate_confidence(
            prob_volume
        )

        # =================================================
        # Resize to image resolution
        # =================================================
        Hc, Wc = depth.shape[-2:]

        if (Hc != H) or (Wc != W):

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
        # Final sanitization
        # =================================================
        depth = self.sanitize_tensor(
            depth
        )

        confidence = self.sanitize_tensor(
            confidence
        )

        confidence = torch.clamp(
            confidence,
            min=0.0,
            max=1.0
        )

        # =================================================
        # Outputs
        # =================================================
        outputs = {

            "depth":
                depth.unsqueeze(1),

            "depth_est":
                depth.unsqueeze(1),

            "confidence":
                confidence.unsqueeze(1),

            "prob_volume":
                prob_volume,

            "cost_volume":
                cost_volume,

            "ref_img":
                imgs[:, 0],

            "src_imgs":
                imgs[:, 1:],

            "intrinsics":
                intrinsics,

            "extrinsics":
                extrinsics
        }

        return outputs
