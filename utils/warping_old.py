import torch
import torch.nn.functional as F

def get_homographies(intrinsics, extrinsics, depth_values):
    """
    Vectorized Homography calculation for all 192 depth planes at once.
    Eliminates the Python loop bottleneck.
    """
    B, V, _, _ = intrinsics.shape
    D = depth_values.shape[1]
    device = intrinsics.device
    
    ref_K = intrinsics[:, 0]
    ref_ext = extrinsics[:, 0]
    K_ref_inv = torch.inverse(ref_K)
    
    R_ref = ref_ext[:, :3, :3]
    t_ref = ref_ext[:, :3, 3:4]
    
    homographies_list = []
    
    for i in range(1, V):
        src_K = intrinsics[:, i]
        src_ext = extrinsics[:, i]
        R_src = src_ext[:, :3, :3]
        t_src = src_ext[:, :3, 3:4]

        # R_rel = R_src @ R_ref.T | t_rel = t_src - R_rel @ t_ref
        R_rel = torch.matmul(R_src, R_ref.transpose(1, 2))
        t_rel = t_src - torch.matmul(R_rel, t_ref)
        
        # rot_part: [B, 3, 3] | trans_part: [B, 3, 1]
        rot_part = torch.matmul(src_K, torch.matmul(R_rel, K_ref_inv))
        trans_part = torch.matmul(src_K, t_rel)
        
        # VECTORIZED DEPTH EXPANSION
        # [B, 1, 192]
        depth_inv = 1.0 / (depth_values.unsqueeze(1) + 1e-7)
        
        # Generate all 192 homographies via outer product
        # H = rot_part (repeat) + trans_part @ n^T / d
        # In MVSNet, n^T is [0, 0, 1] for fronto-parallel planes
        H_depths = rot_part.unsqueeze(1).repeat(1, D, 1, 1)
        # Add translation to the 3rd column: [B, 192, 3, 1]
        H_depths[:, :, :, 2:3] += trans_part.unsqueeze(1) * depth_inv.unsqueeze(-1)
        
        homographies_list.append(H_depths)
        
    return torch.stack(homographies_list, dim=1) # [B, V-1, D, 3, 3]

def homography_warping(src_feat, homography, H_ref, W_ref):
    """
    Vectorized Warping using a single grid_sample call (if memory allows) 
    or a highly optimized loop.
    """
    B, C, H_src, W_src = src_feat.shape
    D = homography.shape[1]
    device = src_feat.device
    
    # Pre-calculate coordinates
    y, x = torch.meshgrid(torch.arange(H_ref, device=device), 
                          torch.arange(W_ref, device=device), indexing='ij')
    # [3, H*W]
    coords = torch.stack((x, y, torch.ones_like(x))).float().view(3, -1)
    # [B, 3, H*W]
    coords = coords.unsqueeze(0).repeat(B, 1, 1)
    
    warped_volume = []
    
    # Even with D=192, we loop over depth to save VRAM, 
    # but the math inside is now pure matrix operations.
    for d in range(D):
        H_d = homography[:, d] # [B, 3, 3]
        p_src = torch.matmul(H_d, coords) # [B, 3, H*W]
        
        # Perspective division
        grid_x = p_src[:, 0, :] / (p_src[:, 2, :] + 1e-7)
        grid_y = p_src[:, 1, :] / (p_src[:, 2, :] + 1e-7)
        
        # Precise Normalization for align_corners=True
        norm_x = 2.0 * grid_x / (W_src - 1) - 1.0
        norm_y = 2.0 * grid_y / (H_src - 1) - 1.0
        
        grid = torch.stack((norm_x, norm_y), dim=2).view(B, H_ref, W_ref, 2)
        
        warped = F.grid_sample(src_feat, grid, mode='bilinear', 
                               padding_mode='zeros', align_corners=True)
        warped_volume.append(warped)
        
    return torch.stack(warped_volume, dim=2)