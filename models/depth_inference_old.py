import torch
import torch.nn as nn

class DepthInference(nn.Module):
    """
    Helper module for the testing/inference script.
    Transforms regularized 3D probability volumes into 2D depth maps and softer confidence maps.
    Outputs both continuous sub-pixel depth and top-k photometric confidence,
    which is essential for the upcoming dynamic geometric filtering in the fusion stage.
    """
    def __init__(self, top_k=4):
        super(DepthInference, self).__init__()
        self.top_k = top_k

    def forward(self, prob_volume, depth_values):
        """
        Args:
            prob_volume: 3D probability volume from the network (B, D, H, W)
            depth_values: Depth hypotheses for the frustum (B, D)
        """
        B, D, H, W = prob_volume.shape
        
        # 1. Continuous Depth Regression (Soft-argmin)
        # Using the exact interval logic from GeoFusionNet to maintain coordinate scale
        depth_indices = torch.arange(D, device=prob_volume.device).float().view(1, D, 1, 1)
        exp_idx = torch.sum(prob_volume * depth_indices, dim=1)
        
        start = depth_values[:, 0].view(-1, 1, 1)
        interval = ((depth_values[:, -1] - depth_values[:, 0]) / (D - 1)).view(-1, 1, 1)
        
        depth_est = start + exp_idx * interval
        
        # 2. Photometric Confidence Map Extraction
        # Instead of taking just the max probability, we sum the top-K probabilities.
        # This mitigates artificial sharpness in the confidence map and aids in retaining
        # completeness along thin structures, setting up the 0.375/0.278 split.
        top_probs, _ = torch.topk(prob_volume, k=self.top_k, dim=1)
        prob_map = torch.sum(top_probs, dim=1)
        
        return depth_est, prob_map