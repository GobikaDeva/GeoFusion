# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import BiAttnModule


def sanitize_tensor(x):
    return torch.nan_to_num(
        x,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).contiguous()



# =========================================================
# BASIC CONV BLOCK
# =========================================================
class Conv2dBR(nn.Module):
    """
    Conv + BN + ReLU

    FIXES:
    - inplace=False for autograd safety
    - contiguous outputs
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        stride=1,
        kernel_size=3
    ):

        super().__init__()

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride,
            kernel_size // 2,
            bias=False
        )

        self.bn = nn.InstanceNorm2d(
            out_ch,
            affine=True
        )

        # IMPORTANT FIX
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):

        x = self.conv(x)

        x = self.bn(x)

        x = self.relu(x)

        x = sanitize_tensor(x)

        return x


# =========================================================
# DUAL STREAM ENCODER
# =========================================================
class DualStreamEncoder(nn.Module):
    """
    Geometry-aware dual-stream encoder.

    Components
    ----------
    1. RGB feature extraction
    2. Geometry prior extraction
    3. Bidirectional transformer fusion
    4. FPN refinement
    """

    def __init__(self):

        super().__init__()

        # -------------------------------------------------
        # RGB STREAM
        # -------------------------------------------------
        self.rgb_base = Conv2dBR(
            3,
            8,
            stride=1
        )

        self.rgb_stage1 = Conv2dBR(
            8,
            16,
            stride=2
        )

        self.rgb_stage2 = Conv2dBR(
            16,
            32,
            stride=2
        )

        # -------------------------------------------------
        # GEOMETRY STREAM
        # -------------------------------------------------
        self.geo_base = Conv2dBR(
            1,
            8,
            stride=1
        )

        self.geo_stage1 = Conv2dBR(
            8,
            16,
            stride=2
        )

        self.geo_stage2 = Conv2dBR(
            16,
            32,
            stride=2
        )

        # -------------------------------------------------
        # BIDIRECTIONAL FUSION
        # -------------------------------------------------
        self.fusion_deep = BiAttnModule(
            channels=32
        )

        self.fusion_mid = BiAttnModule(
            channels=16
        )

        # -------------------------------------------------
        # FPN OUTPUT
        # -------------------------------------------------
        self.out_conv = nn.Sequential(

            Conv2dBR(
                48,
                32,
                stride=1
            ),

            nn.Conv2d(
                32,
                32,
                kernel_size=1,
                bias=False
            )
        )



        self._init_weights()

    def _init_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.InstanceNorm2d, nn.BatchNorm2d)):
                if getattr(m, "weight", None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    # =====================================================
    # FORWARD
    # =====================================================
    def forward(
        self,
        img,
        prior
    ):

        # -------------------------------------------------
        # Prior shape safety
        # -------------------------------------------------
        if prior.dim() == 3:

            prior = prior.unsqueeze(1)

        prior = prior.contiguous()

        # =================================================
        # RGB STREAM
        # =================================================
        r0 = self.rgb_base(img)

        r1 = self.rgb_stage1(r0)

        r2 = self.rgb_stage2(r1)

        # =================================================
        # GEOMETRY STREAM
        # =================================================
        g0 = self.geo_base(prior)

        g1 = self.geo_stage1(g0)

        g2 = self.geo_stage2(g1)

        # =================================================
        # BIDIRECTIONAL FUSION
        # =================================================
        f_deep = self.fusion_deep(
            r2,
            g2
        )

        f_mid = self.fusion_mid(
            r1,
            g1
        )

        # =================================================
        # TOP-DOWN FPN
        # =================================================
        f_deep_up = F.interpolate(
            f_deep,
            size=f_mid.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        f_deep_up = f_deep_up.contiguous()

        combined = torch.cat(
            [f_deep_up, f_mid],
            dim=1
        ).contiguous()

        combined = sanitize_tensor(combined)

        refined = self.out_conv(combined)

        refined = sanitize_tensor(refined)

        # =================================================
        # FINAL OUTPUT
        # =================================================
        out = F.avg_pool2d(
            refined,
            kernel_size=2,
            stride=2
        )

        out = sanitize_tensor(out)

        return out