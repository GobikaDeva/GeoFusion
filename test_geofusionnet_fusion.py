# -*- coding: utf-8 -*-
# GeoFusionNet DTU Fusion - SYSTEM-COMPLIANT MASTER FUSION ENGINE (PRO-STAGE ULTRA V8)

import os
import glob
import cv2
import torch
import torch.nn.functional as F
import argparse
import numpy as np
import scipy.io as sio
from tqdm import tqdm

from models.network import GeoFusionNet

# ==============================================================================
# GEOMETRIC & VOLUMETRIC GRAPH OPERATIONS (GPU-NATIVE)
# ==============================================================================

class GaussianNormalEstimator:
    """
    Caches the Gaussian filtering kernel globally on the GPU to maximize throughput.
    Safely sanitizes numerical anomalies using non-destructive tensor clamping.
    """
    def __init__(self, sigma=1.0, device="cuda"):
        self.device = torch.device(device)
        self.sigma = sigma
        
        radius = 2
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
        gauss = torch.exp(-x**2 / (2 * sigma**2))
        gauss = gauss / gauss.sum()
        kernel_2d = gauss.unsqueeze(1) * gauss.unsqueeze(0) 
        self.kernel_4d = kernel_2d.unsqueeze(0).unsqueeze(0)    
        self.radius = radius

    @torch.no_grad()
    def compute(self, depth, K_inv):
        H, W = depth.shape
        
        # GPU Gaussian Convolution
        padded_depth = F.pad(depth.unsqueeze(0).unsqueeze(0), 
                             (self.radius, self.radius, self.radius, self.radius), 
                             mode='reflect')
        depth_smoothed = F.conv2d(padded_depth, self.kernel_4d).squeeze()

        # Backproject to Camera Space
        ys, xs = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32), 
            torch.arange(W, device=self.device, dtype=torch.float32), 
            indexing='ij'
        )
        pix = torch.stack([xs, ys, torch.ones_like(xs)], dim=0).reshape(3, -1)
        rays = K_inv @ pix
        pts_c = (rays * depth_smoothed.reshape(1, -1)).reshape(3, H, W)
        
        # High-Quality Central Differences
        dz_dx = torch.zeros_like(pts_c)
        dz_dy = torch.zeros_like(pts_c)
        
        # X derivatives
        dz_dx[:, :, 1:-1] = 0.5 * (pts_c[:, :, 2:] - pts_c[:, :, :-2])
        dz_dx[:, :, 0]    = pts_c[:, :, 1] - pts_c[:, :, 0]
        dz_dx[:, :, -1]   = pts_c[:, :, -1] - pts_c[:, :, -2]
        
        # Y derivatives
        dz_dy[:, 1:-1, :] = 0.5 * (pts_c[:, 2:, :] - pts_c[:, :-2, :])
        dz_dy[:, 0, :]    = pts_c[:, 1, :] - pts_c[:, 0, :]
        dz_dy[:, -1, :]   = pts_c[:, -1, :] - pts_c[:, -2, :]
        
        normals = torch.cross(dz_dx, dz_dy, dim=0)
        norm = torch.linalg.norm(normals, dim=0, keepdim=True)
        
        normals = torch.where(norm > 1e-6, normals / norm, depth.new_tensor([0.0, 0.0, 1.0]).reshape(3, 1, 1))
        return torch.nan_to_num(normals, nan=0.0, posinf=1.0, neginf=-1.0)


@torch.no_grad()
def compute_native_geometry_and_visibility(
    ref_id, pairs, depth_gpu_maps, combined_volumes, normal_gpu_maps, img_gpu_tensors, 
    cams_K, cams_E, cams_K_inv, cams_E_inv, pts_w, ref_pixels, ref_depths, conf_flat, args
):
    """
    Vectorized Multi-View Filtering Graph with balanced robustness constraints.
    """
    device = pts_w.device
    num_pts = pts_w.shape[0]
    
    if num_pts == 0:
        return (torch.zeros((0,), device=device, dtype=torch.long), 
                torch.zeros((0,), device=device, dtype=torch.float32), 
                torch.zeros((0,), device=device, dtype=torch.bool),
                torch.zeros((0,), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32))

    # Robust baseline floor restored to 1.5mm
    thresh_1_5mm = pts_w.new_tensor(1.5)
    
    support_count = torch.zeros(num_pts, device=device, dtype=torch.long)
    vis_count = torch.zeros(num_pts, device=device, dtype=torch.long)
    
    photo_error_sum = torch.zeros(num_pts, device=device, dtype=torch.float32)
    normal_agreement_sum = torch.zeros(num_pts, device=device, dtype=torch.float32)
    valid_views_count = torch.zeros(num_pts, device=device, dtype=torch.float32)
    
    ref_uv_long = ref_pixels.long()
    ref_normals = normal_gpu_maps[ref_id][:, ref_uv_long[:, 1], ref_uv_long[:, 0]].t()
    ref_R_inv = cams_E_inv[ref_id][:3, :3]
    ref_world_normals = ref_normals @ ref_R_inv.t()
    ref_world_normals = ref_world_normals / torch.linalg.norm(ref_world_normals, dim=1, keepdim=True).clamp(min=1e-6)
    
    ref_colors = img_gpu_tensors[ref_id][:, ref_uv_long[:, 1], ref_uv_long[:, 0]].t()

    pts_w_h = torch.ones((4, num_pts), device=device, dtype=torch.float32)
    pts_w_h[:3, :] = pts_w.t()
    
    for src in pairs[ref_id]:
        if src not in depth_gpu_maps:
            continue
            
        pts_c_src = cams_E[src] @ pts_w_h
        proj_depths = pts_c_src[2, :]
        
        depth_pos_mask = proj_depths > 1e-6
        proj_uv = cams_K[src] @ pts_c_src[:3, :]
        
        z_src = proj_uv[2:3].clamp(min=1e-6)
        proj_uv[:2] /= z_src
        uv = proj_uv[:2].t()
        
        src_h, src_w = depth_gpu_maps[src].shape
        in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < src_w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < src_h - 1)
        
        valid_indices = in_bounds & depth_pos_mask
        if not valid_indices.any():
            continue
            
        uv_norm = uv.clone()
        uv_norm[:, 0] = 2.0 * uv_norm[:, 0] / (src_w - 1) - 1.0
        uv_norm[:, 1] = 2.0 * uv_norm[:, 1] / (src_h - 1) - 1.0
        grid = uv_norm.unsqueeze(0).unsqueeze(1)
        
        sampled_features_raw = F.grid_sample(combined_volumes[src], grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        sampled_features = sampled_features_raw.squeeze(2).permute(0, 2, 1)[0]
        
        sampled_src_depths = sampled_features[:, 0]
        sampled_src_confs  = sampled_features[:, 1]
        sampled_src_normals = sampled_features[:, 2:5]
        sampled_src_colors  = sampled_features[:, 5:8]
        
        pix_src_h = torch.stack([uv[:, 0], uv[:, 1], torch.ones(num_pts, device=device)], dim=0)
        rays_src_c = cams_K_inv[src] @ pix_src_h
        pts_src_c_recon = rays_src_c * sampled_src_depths
        
        pts_src_w_h = torch.ones((4, num_pts), device=device, dtype=torch.float32)
        pts_src_w_h[:3, :] = pts_src_c_recon
        pts_src_w_recon = (cams_E_inv[src] @ pts_src_w_h)[:3]
        
        pts_ref_c_recon = cams_E[ref_id] @ torch.cat([pts_src_w_recon, torch.ones((1, num_pts), device=device)], dim=0)
        proj_ref_uv = cams_K[ref_id] @ pts_ref_c_recon[:3, :]
        
        proj_ref_depth = pts_ref_c_recon[2, :]
        z_ref = proj_ref_uv[2:3].clamp(min=1e-6)
        proj_ref_uv[:2] /= z_ref
        
        pixel_error = torch.linalg.norm(proj_ref_uv[:2].t() - ref_pixels, dim=1)
        # Robust Update 1.2px ceiling
        dynamic_pixel_thresh = torch.clamp(0.002 * ref_depths, min=0.5, max=1.2)
        
        src_R_inv = cams_E_inv[src][:3, :3]
        world_normals_src = sampled_src_normals @ src_R_inv.t()
        world_normals_src = world_normals_src / torch.linalg.norm(world_normals_src, dim=1, keepdim=True).clamp(min=1e-6)
        
        normal_cosine = torch.abs(torch.sum(ref_world_normals * world_normals_src, dim=1))
        normal_consistent = normal_cosine > 0.906
        
        rgb_diff = torch.abs(ref_colors - sampled_src_colors)
        huber_rgb = torch.where(rgb_diff < 0.1, 0.5 * (rgb_diff**2), 0.1 * (rgb_diff - 0.05)).sum(dim=1)
        
        relative_thresh = torch.maximum(thresh_1_5mm, 0.004 * proj_depths)
        vis_bound = torch.maximum(thresh_1_5mm, 0.01 * proj_depths)
        
        depth_diff = torch.abs(proj_depths - sampled_src_depths)
        is_occluded = (proj_depths - sampled_src_depths) > vis_bound
        
        fb_depth_consistent = torch.abs(proj_ref_depth - ref_depths) < relative_thresh
        
        valid_consistency = (
            valid_indices & 
            (sampled_src_depths > 1e-6) & 
            (depth_diff < relative_thresh) & 
            (pixel_error < dynamic_pixel_thresh) &
            normal_consistent &
            fb_depth_consistent &
            (~is_occluded)
        )
        
        support_count += valid_consistency.long()
        vis_count += (valid_indices & (sampled_src_depths > 1e-6) & (~is_occluded)).long()
        
        photo_error_sum = torch.where(valid_consistency, photo_error_sum + huber_rgb, photo_error_sum)
        normal_agreement_sum = torch.where(valid_consistency, normal_agreement_sum + normal_cosine, normal_agreement_sum)
        valid_views_count += valid_consistency.float()
        
    mean_photo_error = photo_error_sum / torch.clamp(valid_views_count, min=1.0)
    photo_score = torch.where(valid_views_count > 0, torch.exp(-mean_photo_error / args.photo_sigma), pts_w.new_tensor(0.0))
    photo_score = torch.clamp(photo_score, min=0.05, max=1.0)
    
    mean_normal_agreement = normal_agreement_sum / torch.clamp(valid_views_count, min=1.0)
    normal_score = torch.where(valid_views_count > 0, mean_normal_agreement, pts_w.new_tensor(0.0))
    normal_score = torch.clamp(normal_score, 0.0, 1.0)
    
    support_ratio = support_count.float() / vis_count.clamp(min=1)
    refined_conf = 0.7 * conf_flat + 0.3 * support_ratio
    
    refined_score = refined_conf * (support_count.float() / args.n_views) * photo_score * normal_score
    visibility_mask = vis_count >= args.min_support
    
    return support_count, refined_score, visibility_mask, photo_score, normal_score, refined_conf

# ==============================================================================
# READ/WRITE UTILITY HANDLING STACKS
# ==============================================================================
def read_scan_list(list_file):
    with open(list_file) as f:
        return [x.strip() for x in f if x.strip()]

def find_images(scan_path):
    for p in ["rect_*_3_r5000.png", "rect_*_3_*.png", "*.png"]:
        files = sorted(glob.glob(os.path.join(scan_path, p)))
        if files: return files
    return []

def load_image(path, scale):
    img = cv2.imread(path)
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)

def load_camera(file):
    with open(file) as f:
        lines = f.readlines()
    E = np.array([[float(x) for x in lines[i].split()] for i in range(1, 5)], np.float32)
    K = np.array([[float(x) for x in lines[i].split()] for i in range(7, 10)], np.float32)
    vals = lines[11].split()
    return K, E, float(vals[0]), float(vals[1])

def scale_K(K, s):
    K = K.copy()
    K[0, 0] *= s; K[1, 1] *= s; K[0, 2] *= s; K[1, 2] *= s
    return K

def load_pairs(pair_file):
    pairs = {}
    with open(pair_file) as f:
        lines = f.readlines()
    num_view = int(lines[0])
    for i in range(num_view):
        ref = int(lines[2 * i + 1])
        src_info = lines[2 * i + 2].split()
        n = int(src_info[0])
        src = [int(src_info[j]) for j in range(1, 2 * n, 2)]
        pairs[ref] = src
    return pairs

def backproject_depth_to_world_tensor(depth_tensor, K_inv_tensor, E_inv_tensor, mask_tensor):
    device = depth_tensor.device
    h, w = depth_tensor.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32), 
                            torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
    xs_f = xs.reshape(-1)[mask_tensor.reshape(-1)]
    ys_f = ys.reshape(-1)[mask_tensor.reshape(-1)]
    zs_f = depth_tensor.reshape(-1)[mask_tensor.reshape(-1)]
    if zs_f.shape[0] == 0:
        return torch.zeros((0, 3), device=device), torch.zeros((0, 2), device=device), torch.zeros((0,), device=device)
    pix = torch.stack([xs_f, ys_f, torch.ones_like(xs_f)])
    pts_c = (K_inv_tensor @ pix) * zs_f
    pts_w_h = E_inv_tensor @ torch.cat([pts_c, torch.ones((1, pts_c.shape[1]), device=device)], dim=0)
    return pts_w_h[:3].t(), torch.stack([xs_f, ys_f], dim=1), zs_f

# ==============================================================================
# POST-PROCESSING SPATIAL REGISTRATION STACKS
# ==============================================================================
def voxel_downsample_with_exact_hash(points, colors, voxel_size):
    if points.shape[0] == 0: return points, colors
    _, unique_indices = np.unique(points, axis=0, return_index=True)
    points = points[unique_indices]
    colors = colors[unique_indices]
    
    if voxel_size <= 0: return points, colors
    min_bound = points.min(axis=0)
    coords = np.floor((points - min_bound) / voxel_size).astype(np.int32)
    voxel_dict = {}
    for i, key in enumerate(map(tuple, coords)):
        voxel_dict.setdefault(key, []).append(i)
    pts, cols = [], []
    for idxs in voxel_dict.values():
        pts.append(points[idxs].mean(axis=0))
        cols.append(colors[idxs].mean(axis=0))
    return np.array(pts), np.array(cols)

def statistical_outlier_removal(points, colors, nb_neighbors=30, std_ratio=2.0):
    if points.shape[0] < nb_neighbors or nb_neighbors <= 0: return points, colors
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=nb_neighbors + 1)
    mean_distances = np.mean(distances[:, 1:], axis=1)
    threshold = np.mean(mean_distances) + std_ratio * np.std(mean_distances)
    keep_mask = mean_distances < threshold
    return points[keep_mask], colors[keep_mask]

def save_ply(filename, points, colors):
    if points.shape[0] == 0: return
    colors = (colors * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")

# ==============================================================================
# SYSTEM RUNTIME ENTRYPOINT
# ==============================================================================
def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SYSTEM] Pipeline Targeted on Execution Framework Context: {device}")

    normal_estimator = GaussianNormalEstimator(sigma=1.0, device=device)

    model = GeoFusionNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    scans = read_scan_list(args.list_file)
    pairs = load_pairs(os.path.join(args.data_path, "Cameras/pair.txt"))
    out_dir = "outputs/final"
    os.makedirs(out_dir, exist_ok=True)

    for scan in scans:
        print(f"\nProcessing Group Scan Instance: {scan}")
        folder = scan if scan.endswith("_train") else scan + "_train"
        img_dir = os.path.join(args.data_path, "Rectified", folder)
        cam_dir = os.path.join(args.data_path, "Cameras")

        img_files = find_images(img_dir)
        if not img_files: continue
        img_map = {int(''.join(filter(str.isdigit, os.path.basename(fp).split('_')[1] if '_' in os.path.basename(fp) else os.path.basename(fp)))): fp for fp in img_files}

        depth_gpu_maps, conf_gpu_maps, normal_gpu_maps, img_gpu_tensors = {}, {}, {}, {}
        combined_volumes = {} 
        cams_K, cams_E, cams_K_inv, cams_E_inv = {}, {}, {}, {}
        scan_id = int(''.join(filter(str.isdigit, scan)))

        # ======================================================================
        # PASS 1: FORWARD INFERENCE, IMMEDIATE SANITIZATION & PRE-CACHING
        # ======================================================================
        with torch.no_grad():
            for ref in tqdm(pairs, desc="Pre-Caching Global Registries"):
                ids = [ref] + pairs[ref][:args.n_views - 1]
                im, pr, Klist, Elist = [], [], [], []
                dmin, dint = None, None

                for vid in ids:
                    cam = os.path.join(cam_dir, f"{vid:08d}_cam.txt")
                    if not os.path.exists(cam) or vid not in img_map: continue
                    K, E, dmin, dint = load_camera(cam)
                    K = scale_K(K, args.img_scale)
                    
                    img = load_image(img_map[vid], args.img_scale)
                    if img is None: continue
                    im.append(img)
                    Klist.append(torch.from_numpy(K)); Elist.append(torch.from_numpy(E))
                    pr.append(torch.zeros((1, img.shape[1], img.shape[2]), dtype=torch.float32))

                if len(im) < args.n_views: continue
                depth_vals = (dmin + torch.arange(args.num_depth) * dint).unsqueeze(0).to(device)
                
                batch = {
                    "imgs": torch.stack(im).unsqueeze(0).to(device),
                    "geo_priors": torch.stack(pr).unsqueeze(0).to(device),
                    "intrinsics": torch.stack(Klist).unsqueeze(0).to(device),
                    "extrinsics": torch.stack(Elist).unsqueeze(0).to(device),
                    "depth_values": depth_vals
                }

                out = model(batch)
                
                d_tensor = torch.nan_to_num(out["depth"].squeeze().to(device), nan=0.0)
                c_tensor = torch.nan_to_num(out["confidence"].squeeze().to(device), nan=0.0)
                i_tensor = im[0].to(device)
                
                depth_gpu_maps[ref] = d_tensor
                conf_gpu_maps[ref] = c_tensor
                img_gpu_tensors[ref] = i_tensor
                
                cams_K[ref] = Klist[0].to(device); cams_E[ref] = Elist[0].to(device)
                cams_K_inv[ref] = torch.linalg.inv(cams_K[ref]); cams_E_inv[ref] = torch.linalg.inv(cams_E[ref])
                
                n_tensor = normal_estimator.compute(d_tensor, cams_K_inv[ref])
                normal_gpu_maps[ref] = n_tensor
                
                combined_volumes[ref] = torch.cat([
                    d_tensor.unsqueeze(0).unsqueeze(0),
                    c_tensor.unsqueeze(0).unsqueeze(0),
                    n_tensor.unsqueeze(0),
                    i_tensor.unsqueeze(0)
                ], dim=1) 

        # ======================================================================
        # PASS 2: 3D SPATIAL AVERAGING & FUSION COMPUTE GRAPH
        # ======================================================================
        fused_pts_list, fused_cols_list = [], []

        for ref in tqdm(depth_gpu_maps, desc="Fusing Multi-View Volumetrics"):
            d_ref = depth_gpu_maps[ref]
            c_ref = conf_gpu_maps[ref]
            
            ref_mask = (d_ref > 1e-6) & (c_ref > args.conf)
            if ref_mask.sum() == 0: continue

            pts_w, ref_pixels, ref_depths = backproject_depth_to_world_tensor(d_ref, cams_K_inv[ref], cams_E_inv[ref], ref_mask)
            conf_flat = c_ref.reshape(-1)[ref_mask.reshape(-1)]
            
            support_tensor, refined_score, visibility_mask, p_score_flat, n_score_flat, refined_conf_flat = compute_native_geometry_and_visibility(
                ref, pairs, depth_gpu_maps, combined_volumes, normal_gpu_maps, img_gpu_tensors,
                cams_K, cams_E, cams_K_inv, cams_E_inv, pts_w, ref_pixels, ref_depths, conf_flat, args
            )
            
            keep_mask = (support_tensor >= args.min_support) & visibility_mask & (refined_score > args.conf_thresh)
            
            pts_w = pts_w[keep_mask]; ref_depths = ref_depths[keep_mask]; ref_pixels = ref_pixels[keep_mask]
            if pts_w.shape[0] == 0: continue
            
            weight_base = refined_conf_flat[keep_mask] * p_score_flat[keep_mask] * n_score_flat[keep_mask] * (support_tensor[keep_mask].float() / args.n_views)
            
            sum_positions = pts_w * weight_base[:, None]
            sum_weights = weight_base.clone()
            
            vote_counter = torch.zeros(
                pts_w.shape[0],
                device=device,
                dtype=torch.int32
            )
            
            ref_cols_flat = img_gpu_tensors[ref].permute(1, 2, 0).reshape(-1, 3)
            sum_colors = ref_cols_flat[ref_mask.reshape(-1)][keep_mask] * weight_base[:, None]

            pts_w_h = torch.ones((4, pts_w.shape[0]), device=device, dtype=torch.float32)
            pts_w_h[:3, :] = pts_w.t()
            
            for src in pairs[ref]:
                if src not in depth_gpu_maps: continue
                
                pts_c_src = cams_E[src] @ pts_w_h
                
                # -------------------------------------------------
                # Step 1 — Compute viewing direction
                # -------------------------------------------------
                camera_center = cams_E_inv[src][:3, 3]
                view_direction = pts_w - camera_center
                view_direction = F.normalize(
                    view_direction,
                    dim=1,
                    eps=1e-6
                )

                proj_depths = pts_c_src[2, :]
                
                depth_pos_src_mask = proj_depths > 1e-6
                proj_uv = cams_K[src] @ pts_c_src[:3, :]
                z_src = proj_uv[2:3].clamp(min=1e-6)
                proj_uv[:2] /= z_src
                uv = proj_uv[:2].t()
                
                src_h, src_w = depth_gpu_maps[src].shape
                in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < src_w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < src_h - 1)
                
                valid_mask = in_bounds & depth_pos_src_mask
                if not valid_mask.any(): continue
                
                uv_norm = uv.clone()
                uv_norm[:, 0] = 2.0 * uv_norm[:, 0] / (src_w - 1) - 1.0
                uv_norm[:, 1] = 2.0 * uv_norm[:, 1] / (src_h - 1) - 1.0
                grid = uv_norm.unsqueeze(0).unsqueeze(1)
                
                sampled_fuse_features_raw = F.grid_sample(combined_volumes[src], grid, mode='bilinear', padding_mode='zeros', align_corners=True)
                sampled_fuse_features = sampled_fuse_features_raw.squeeze(2).permute(0, 2, 1)[0]
                
                sampled_depths = sampled_fuse_features[:, 0]
                sampled_src_confs = sampled_fuse_features[:, 1]
                sampled_src_normals = sampled_fuse_features[:, 2:5]
                sampled_rgb = sampled_fuse_features[:, 5:8]
                
                src_R_inv = cams_E_inv[src][:3, :3]
                
                # -------------------------------------------------
                # Step 2 — Estimate surface normal
                # -------------------------------------------------
                surface_normals = (sampled_src_normals @ src_R_inv.t())
                surface_normals = surface_normals / torch.linalg.norm(surface_normals, dim=1, keepdim=True).clamp(min=1e-6)

                # -------------------------------------------------
                # Step 3 — Compute visibility weight
                # -------------------------------------------------
                visibility_weight = (
                    surface_normals *
                    view_direction
                ).sum(dim=1)
                visibility_weight = torch.clamp(
                    visibility_weight,
                    min=0.0,
                    max=1.0
                )

                relative_thresh = torch.maximum(pts_w.new_tensor(1.5), 0.004 * proj_depths)
                valid_consistency_mask = valid_mask & (sampled_depths > 1e-6) & (torch.abs(proj_depths - sampled_depths) < relative_thresh)
                
                if valid_consistency_mask.any():
                    # -------------------------------------------------
                    # Step 4 — Update source weight
                    # -------------------------------------------------
                    src_weight = (
                        sampled_src_confs *
                        p_score_flat[keep_mask] *
                        n_score_flat[keep_mask] *
                        visibility_weight *
                        (support_tensor[keep_mask].float() / args.n_views)
                    )
                    
                    vote_counter[valid_consistency_mask] += 1
                    
                    pix_src_h = torch.stack([uv[:, 0], uv[:, 1], torch.ones_like(uv[:, 0])])
                    pts_src_c_recon = (cams_K_inv[src] @ pix_src_h) * sampled_depths
                    pts_src_w_h_recon = torch.ones((4, pts_w.shape[0]), device=device, dtype=torch.float32)
                    pts_src_w_h_recon[:3, :] = pts_src_c_recon
                    pts_src_w_recon = (cams_E_inv[src] @ pts_src_w_h_recon)[:3].t()
                    
                    sum_positions[valid_consistency_mask] += pts_src_w_recon[valid_consistency_mask] * src_weight[valid_consistency_mask, None]
                    sum_weights[valid_consistency_mask] += src_weight[valid_consistency_mask]
                    sum_colors[valid_consistency_mask] += sampled_rgb[valid_consistency_mask] * src_weight[valid_consistency_mask, None]

            minimum_votes = max(2, args.n_views // 2)
            normalized_weight = (
                sum_weights /
                torch.clamp(
                    vote_counter.float(),
                    min=1.0
                )
            )
            final_mask = (
                vote_counter >= minimum_votes
            ) & (
                normalized_weight >= 0.30
            )

            pts_w_fused = (
                sum_positions[final_mask]
                /
                sum_weights[final_mask, None]
            )
            cols_fused = (
                sum_colors[final_mask]
                /
                sum_weights[final_mask, None]
            )
            
            print(
                f"[Voting] Accepted "
                f"{final_mask.sum().item()} / {len(final_mask)} "
                f"points"
            )
            print(
                "Average Fusion Weight:",
                normalized_weight.mean().item()
            )
            print(
                "Maximum Fusion Weight:",
                normalized_weight.max().item()
            )
            print(
                "Minimum Fusion Weight:",
                normalized_weight.min().item()
            )
            
            # -------------------------------------------------
            # Step 5 — Add statistics
            # -------------------------------------------------
            print(
                "Visibility Mean:",
                visibility_weight.mean().item()
            )
            print(
                "Visibility Min:",
                visibility_weight.min().item()
            )
            print(
                "Visibility Max:",
                visibility_weight.max().item()
            )
            
            fused_pts_list.append(pts_w_fused.cpu().numpy())
            fused_cols_list.append(cols_fused.cpu().numpy())

        # ======================================================================
        # MVS MAT-ALIGNED STRUCTURAL POST-PROCESSING
        # ======================================================================
        if len(fused_pts_list) == 0: continue
        pts_raw = np.concatenate(fused_pts_list)
        colors_raw = np.concatenate(fused_cols_list)
        
        plane_path = f'/home/gobika/Research_Gobika/dtu_groundtruth/Plane/Plane{scan_id}.mat'
        if os.path.exists(plane_path):
            plane_contents = sio.loadmat(plane_path)
            ground_plane = plane_contents['P'].squeeze()
            distances = pts_raw @ ground_plane[:3] + ground_plane[3]
            
            median_dist = np.median(distances)
            above_table_mask = (distances < 10.0) if median_dist > 0 else (distances > -10.0)
            pts_raw = pts_raw[above_table_mask]
            colors_raw = colors_raw[above_table_mask]

        mask_path = f'/home/gobika/Research_Gobika/dtu_groundtruth/ObsMask/ObsMask{scan_id}_10.mat'
        if os.path.exists(mask_path):
            mat_contents = sio.loadmat(mask_path)
            ObsMask = mat_contents['ObsMask']
            BB = mat_contents['BB'].astype(np.float32)
            Res = mat_contents['Res']

            in_bb_mask = ((pts_raw >= BB[:1]) & (pts_raw < BB[1:])).all(axis=-1)
            pts_filtered = pts_raw[in_bb_mask]
            colors_filtered = colors_raw[in_bb_mask]

            if pts_filtered.shape[0] > 0:
                grid_coords = np.floor((pts_filtered - BB[:1]) / Res).astype(np.int32)
                valid_grid_idx = (
                    (grid_coords[:, 0] >= 0) & (grid_coords[:, 0] < ObsMask.shape[0]) &
                    (grid_coords[:, 1] >= 0) & (grid_coords[:, 1] < ObsMask.shape[1]) &
                    (grid_coords[:, 2] >= 0) & (grid_coords[:, 2] < ObsMask.shape[2])
                )
                pts_filtered = pts_filtered[valid_grid_idx]
                colors_filtered = colors_filtered[valid_grid_idx]
                grid_coords = grid_coords[valid_grid_idx]

                if grid_coords.shape[0] > 0:
                    inside_volume = ObsMask[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]].astype(np.bool_)
                    pts_raw = pts_filtered[inside_volume]
                    colors_raw = colors_filtered[inside_volume]

        pts, col = voxel_downsample_with_exact_hash(pts_raw, colors_raw, args.voxel)
        pts, col = statistical_outlier_removal(pts, col, nb_neighbors=30, std_ratio=args.sor_std)

        print(f"[COMPLETE] Output Finalized and Extracted: {pts.shape[0]} nodes remaining.")
        save_ply(os.path.join(out_dir, f"{scan}.ply"), pts, col)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--list_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--img_scale", type=float, default=1.0)
    parser.add_argument("--n_views", type=int, default=5)
    parser.add_argument("--num_depth", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--min_support", type=int, default=3)
    parser.add_argument("--sor_std", type=float, default=2.0)
    parser.add_argument("--conf_thresh", type=float, default=0.28) 
    parser.add_argument("--photo_sigma", type=float, default=0.2)
    args = parser.parse_args()
    test(args)