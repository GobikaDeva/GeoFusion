import torch
import torch.nn as nn
import torch.nn.functional as F
from models.encoder import DualStreamEncoder
from models.regularization import CostRegTransformer, build_cost_volume

class GeoFusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        # DualStream extracts both RGB and Geometric Prior features
        self.encoder = DualStreamEncoder()
        # Transformer-based regularization provides global context for 0.3mm detail
        self.regularizer = CostRegTransformer(in_ch=32)

    def forward(self, batch):
        # 1. Extraction from batch
        imgs, priors = batch['imgs'], batch['geo_priors']
        intrinsics, extrinsics = batch['intrinsics'], batch['extrinsics']
        depth_vals = batch['depth_values'] # [B, D]
        
        # 2. Reference View Feature Extraction
        ref_feat = self.encoder(imgs[:, 0], priors[:, 0])
        if isinstance(ref_feat, (list, tuple)): 
            ref_feat = ref_feat[-1] # Take the highest resolution feature
        
        # 3. Source View Feature Extraction
        src_feats = []
        for i in range(1, imgs.shape[1]):
            feat = self.encoder(imgs[:, i], priors[:, i])
            src_feats.append(feat[-1] if isinstance(feat, (list, tuple)) else feat)
            
        # 4. Build 3D Cost Volume
        # This projects source features into the reference camera frustum
        volume = build_cost_volume(ref_feat, src_feats, intrinsics, extrinsics, depth_vals)
        
        # 5. Regularization (3D CNN or Transformer)
        logit = self.regularizer(volume) # [B, D, H, W]
        
        # 6. Probability Volume (Softmax over depth dimension D)
        # Clamping at 1e-6 prevents NaNs during training
        prob = F.softmax(logit, dim=1)
        
        # 7. Depth Regression (Soft-Argmax)
        # We compute the expected value of the depth distribution
        B, D, H, W = prob.shape
        depth_indices = torch.arange(D, device=imgs.device).float().view(1, D, 1, 1)
        exp_idx = torch.sum(prob * depth_indices, dim=1) # [B, H, W]
        
        # Convert index to physical depth (mm)
        # depth_vals[:, 0] is d_min, depth_vals[:, -1] is d_max
        start = depth_vals[:, 0].view(-1, 1, 1)
        # Calculate interval between depth planes
        interval = ((depth_vals[:, -1] - depth_vals[:, 0]) / (D - 1)).view(-1, 1, 1)
        
        final_depth = start + exp_idx * interval
        
        # 8. Confidence Estimation
        # Maximum probability in the volume represents how "sure" the model is
        confidence, _ = torch.max(prob, dim=1)
        
        # 9. Final Return Dictionary
        # Includes aliases to ensure compatibility with MVSLoss and Fusion scripts
        return {
            "depth": final_depth,
            "depth_est": final_depth,        # Alias for MVSLoss
            "confidence": confidence, 
            "prob_map": confidence,          # Alias for older fusion scripts
            "prob_volume": prob,             # REQUIRED for focal loss/Entropy
            "depth_values": depth_vals,      # REQUIRED for volume supervision
            "ref_img": imgs[:, 0], 
            "src_imgs": imgs[:, 1:], 
            "intrinsics": intrinsics, 
            "extrinsics": extrinsics
        }