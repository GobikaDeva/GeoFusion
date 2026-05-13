import torch
import torch.nn as nn

class BiAttnModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.scale = channels ** -0.5
        
        # Projections
        self.q_rgb = nn.Conv2d(channels, channels, 1)
        self.k_geo = nn.Conv2d(channels, channels, 1)
        self.v_geo = nn.Conv2d(channels, channels, 1)
        
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.InstanceNorm2d(channels)

    def forward(self, rgb, geo):
        B, C, H, W = rgb.shape
        
        # Flatten spatial
        q = self.q_rgb(rgb).view(B, C, -1).permute(0, 2, 1) # [B, HW, C]
        k = self.k_geo(geo).view(B, C, -1)                  # [B, C, HW]
        v = self.v_geo(geo).view(B, C, -1).permute(0, 2, 1) # [B, HW, C]
        
        # --- UPDATED SYNTAX ---
        # Fixed the deprecation warning
        with torch.amp.autocast('cuda', enabled=False):
            q_fp32 = q.to(torch.float32)
            k_fp32 = k.to(torch.float32)
            
            attn = torch.bmm(q_fp32, k_fp32) * self.scale
            attn = attn.softmax(dim=-1)
            
        # Cast back to original precision for the rest of the network
        attn = attn.to(v.dtype)
        # ----------------------
        
        out = torch.bmm(attn, v).permute(0, 2, 1).view(B, C, H, W)
        
        # Residual connection
        return self.norm(rgb + self.proj(out))

def apply_geometric_consistency(depth_ref, depth_src, t_r, t_source, prob_map, prob_threshold):
    """
    Filters point cloud based on confidence and multi-view reprojection constraints.
    Applied during the depth map to point cloud fusion phase.
    """
    valid_conf = prob_map >= prob_threshold
    spatial_dist = torch.norm(t_r - t_source, dim=-1) < 1.0
    rel_depth_err = torch.abs(depth_ref - depth_src) / torch.max(depth_ref, depth_src) < 0.01
    
    valid_geometry_mask = valid_conf & spatial_dist & rel_depth_err
    return valid_geometry_mask