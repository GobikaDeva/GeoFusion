import torch
import torch.nn as nn
import torch.nn.functional as F
from models.fusion import BiAttnModule

class Conv2dBR(nn.Module):
    """
    Standard Convolution + Batch Normalization + ReLU block.
    Maintains spatial consistency for high-precision matching.
    """
    def __init__(self, in_ch, out_ch, stride=1, kernel_size=3):
        super().__init__()
        # Padding is essential to keep coordinates aligned across views
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, kernel_size//2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class DualStreamEncoder(nn.Module):
    """
    High-Precision FPN Encoder for GeoFusionNet.
    Uses Lateral Connections to preserve 0.3mm surface textures 
    that are usually lost in standard downsampling backbones.
    """
    def __init__(self):
        super().__init__()

        # --- RGB Stream: Bottom-Up Path ---
        # Extracts visual textures (edges, gradients, shadows)
        self.rgb_base = Conv2dBR(3, 8, 1)           # 1:1 Scale (Original Res)
        self.rgb_stage1 = Conv2dBR(8, 16, 2)        # 1:2 Scale (High-Res Detail Anchor)
        self.rgb_stage2 = Conv2dBR(16, 32, 2)       # 1:4 Scale (Deep Semantics)

        # --- Geo Stream: Bottom-Up Path ---
        # Processes Geometric Priors from Phase 1/Phase 2
        self.geo_base = Conv2dBR(1, 8, 1)           # 1:1 Scale
        self.geo_stage1 = Conv2dBR(8, 16, 2)        # 1:2 Scale
        self.geo_stage2 = Conv2dBR(16, 32, 2)       # 1:4 Scale

        # --- FPN: Lateral Fusion Modules ---
        # Fuses RGB and Geometry at multiple resolutions to anchor 3D space
        self.fusion_deep = BiAttnModule(channels=32) # Level 2 (1/4 Resolution)
        self.fusion_mid = BiAttnModule(channels=16)  # Level 1 (1/2 Resolution - CRITICAL)

        # --- FPN: Final Projection ---
        # Combines the Top-Down refined features into a single 32-ch map
        self.out_conv = nn.Sequential(
            Conv2dBR(32 + 16, 32, 1), # Fuses [1/4 semantic] + [1/2 spatial]
            nn.Conv2d(32, 32, kernel_size=1)
        )

    def forward(self, img, prior):
        """
        Input: 
            img: [B, 3, H, W]
            prior: [B, 1, H, W] or [B, H, W]
        Output: 
            features: [B, 32, H/4, W/4] - Sharp, semantically aware features.
        """
        if prior.dim() == 3:
            prior = prior.unsqueeze(1)

        # 1. BOTTOM-UP PATH (Feature Extraction)
        # RGB Path
        r0 = self.rgb_base(img)
        r1 = self.rgb_stage1(r0) # [B, 16, H/2, W/2]
        r2 = self.rgb_stage2(r1) # [B, 32, H/4, W/4]

        # Geometric Prior Path
        g0 = self.geo_base(prior)
        g1 = self.geo_stage1(g0) # [B, 16, H/2, W/2]
        g2 = self.geo_stage2(g1) # [B, 32, H/4, W/4]

        # 2. LATERAL FUSION (Feature Merging)
        # Deep Fusion provides structural "Knowledge"
        f_deep = self.fusion_deep(r2, g2)
        
        # Mid Fusion provides 0.3mm "Detail"
        f_mid = self.fusion_mid(r1, g1)

        # 3. TOP-DOWN PATH (FPN Logic)
        # We upsample the deep structural info and merge it with sharp mid-level info.
        # 'align_corners=True' ensures sub-pixel geometry doesn't drift.
        f_deep_up = F.interpolate(
            f_deep, 
            scale_factor=2, 
            mode='bilinear', 
            align_corners=True
        )
        
        # Lateral Connection: Concatenate deep semantic + mid spatial
        # Shape becomes [B, 48, H/2, W/2]
        combined = torch.cat([f_deep_up, f_mid], dim=1)
        
        # Project back to 32 channels for Cost Volume compatibility
        refined_feat_1_2 = self.out_conv(combined)
        
        # 4. FINAL OUTPUT
        # We downsample to 1/4 resolution for the 3D cost volume, 
        # but the features now carry the 'memory' of the 1/2 resolution edges.
        return F.avg_pool2d(refined_feat_1_2, 2)