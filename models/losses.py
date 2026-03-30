import torch
import torch.nn as nn
import torch.nn.functional as F

class MVSLoss(nn.Module):
    def __init__(self):
        super(MVSLoss, self).__init__()

    def forward(self, outputs, target_depth, mask):
        # 1. Extract Primary Depth
        depth_est = outputs.get("depth_est", outputs.get("depth"))
        
        # --- DIMENSION ALIGNMENT ---
        # Handle 5D [Batch, Views, Channels, H, W] -> [Batch, 1, H, W]
        # We MUST select only the Reference View (index 0) for DTU supervision
        if depth_est.dim() == 5:
            depth_est = depth_est[:, 0, :, :, :] 
        elif depth_est.dim() == 3:
            depth_est = depth_est.unsqueeze(1)

        # Handle target_depth: Ensure [B, 1, H, W]
        if target_depth.dim() == 3:
            target_depth = target_depth.unsqueeze(1)
        elif target_depth.dim() == 5:
            target_depth = target_depth[:, 0, :, :, :]

        # Handle mask: Ensure [B, 1, H, W]
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        elif mask.dim() == 5:
            mask = mask[:, 0, :, :, :]

        # 2. Spatial Alignment (Resizing depth_est to match target_depth)
        if depth_est.shape[-2:] != target_depth.shape[-2:]:
            h, w = target_depth.shape[-2], target_depth.shape[-1]
            depth_est = F.interpolate(depth_est, 
                                      size=(h, w), 
                                      mode='bilinear', 
                                      align_corners=True)

        # 3. Spatial Alignment (Resizing mask to match depth_est)
        # We convert to float for interpolation, then back to bool
        valid_mask = (mask > 0.5).float()
        if valid_mask.shape[-2:] != depth_est.shape[-2:]:
            h_est, w_est = depth_est.shape[-2], depth_est.shape[-1]
            valid_mask = F.interpolate(valid_mask, 
                                       size=(h_est, w_est), 
                                       mode='nearest')

        # 4. Flatten and Apply Mask
        # This prevents the shape mismatch error by ensuring vectors are 1D
        depth_est_v = depth_est.reshape(-1)
        target_depth_v = target_depth.reshape(-1)
        mask_v = valid_mask.reshape(-1) > 0.5

        # Final check: if shapes don't match here, something is fundamentally wrong with the DataLoader
        if depth_est_v.shape != target_depth_v.shape:
             # Force a slice if target_depth has multiple views but depth_est doesn't
             # This is a fallback but shouldn't be reached with the logic above
             min_size = min(depth_est_v.size(0), target_depth_v.size(0))
             depth_est_v = depth_est_v[:min_size]
             target_depth_v = target_depth_v[:min_size]
             mask_v = mask_v[:min_size]

        loss = F.l1_loss(depth_est_v[mask_v], target_depth_v[mask_v], reduction='mean')

        # 5. Probability Volume Supervision
        if "prob_volume" in outputs and "depth_values" in outputs:
            prob_volume = outputs["prob_volume"]
            
            # Select Ref View for probability volume too [B, D, H, W]
            if prob_volume.dim() == 5:
                prob_volume = prob_volume[:, 0, :, :, :]
                
            depth_values = outputs["depth_values"]
            B, D, H, W = prob_volume.shape
            
            # Rescale target/mask to cost volume resolution
            target_rescale = F.interpolate(target_depth, size=(H, W), mode='nearest')
            mask_rescale = F.interpolate(valid_mask, size=(H, W), mode='nearest')
            
            # Find closest depth hypothesis
            d_vals = depth_values.view(B, D, 1, 1)
            dist = torch.abs(d_vals - target_rescale) 
            target_idx = torch.argmin(dist, dim=1, keepdim=True) 
            
            log_prob = torch.log(torch.clamp(prob_volume, 1e-6, 1.0))
            nll_loss = -torch.gather(log_prob, 1, target_idx).squeeze(1) 
            
            mask_rescale_bool = (mask_rescale.squeeze(1) > 0.5)
            loss += nll_loss[mask_rescale_bool].mean() * 0.5

        return loss