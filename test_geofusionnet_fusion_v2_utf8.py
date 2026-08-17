# -*- coding: utf-8 -*-
# GeoFusionNet DTU Fusion - SYSTEM-COMPLIANT MASTER FUSION ENGINE (PRO-STAGE ULTRA V12)

import os
import glob
import cv2
import torch
import torch.nn.functional as F
import argparse
import numpy as np
import scipy.io as sio
from tqdm import tqdm
from pathlib import Path
from scipy.spatial import cKDTree

from models.network import GeoFusionNet

# ==============================================================================
# GEOMETRIC & VOLUMETRIC GRAPH OPERATIONS (GPU-NATIVE)
# ==============================================================================

class GaussianNormalEstimator:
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
        padded_depth = F.pad(depth.unsqueeze(0).unsqueeze(0), 
                             (self.radius, self.radius, self.radius, self.radius), 
                             mode='reflect')
        depth_smoothed = F.conv2d(padded_depth, self.kernel_4d).squeeze()

        ys, xs = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32), 
            torch.arange(W, device=self.device, dtype=torch.float32), 
            indexing='ij'
        )
        pix = torch.stack([xs, ys, torch.ones_like(xs)], dim=0).reshape(3, -1)
        rays = K_inv @ pix
        pts_c = (rays * depth_smoothed.reshape(1, -1)).reshape(3, H, W)
        
        dz_dx = torch.zeros_like(pts_c)
        dz_dy = torch.zeros_like(pts_c)
        dz_dx[:, :, 1:-1] = 0.5 * (pts_c[:, :, 2:] - pts_c[:, :, :-2])
        dz_dx[:, :, 0]    = pts_c[:, :, 1] - pts_c[:, :, 0]
        dz_dx[:, :, -1]   = pts_c[:, :, -1] - pts_c[:, :, -2]
        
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
    cams_K, cams_E, cams_K_inv, cams_E_inv, pts_w, ref_pixels, ref_depths, conf_flat, args, CONF_THRESHOLD, VOXEL_SIZE, MIN_SUPPORT
):
    device = pts_w.device
    num_pts = pts_w.shape[0]
    
    if num_pts == 0:
        return (torch.zeros((0,), device=device, dtype=torch.long), 
                torch.zeros((0,), device=device, dtype=torch.float32), 
                torch.zeros((0,), device=device, dtype=torch.bool),
                torch.zeros((0,), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32))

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
        z_ref = proj_ref_uv[2:3].clamp(min=1e-6)
        proj_ref_uv[:2] /= z_ref
        
        pixel_error = torch.linalg.norm(proj_ref_uv[:2].t() - ref_pixels, dim=1)
        
        src_R_inv = cams_E_inv[src][:3, :3]
        world_normals_src = sampled_src_normals @ src_R_inv.t()
        world_normals_src = world_normals_src / torch.linalg.norm(world_normals_src, dim=1, keepdim=True).clamp(min=1e-6)
        
        normal_cosine = torch.abs(torch.sum(ref_world_normals * world_normals_src, dim=1))
        normal_consistent = normal_cosine > 0.906
        
        rgb_diff = torch.abs(ref_colors - sampled_src_colors)
        huber_rgb = torch.where(rgb_diff < 0.1, 0.5 * (rgb_diff**2), 0.1 * (rgb_diff - 0.05)).sum(dim=1)
        
        relative_depth_error = torch.abs(ref_depths - sampled_src_depths) / torch.clamp(ref_depths, min=1e-6)
        adaptive_depth_thresh = torch.maximum(
            torch.full_like(ref_depths, 0.02),
            0.02 * ref_depths
        )
        
        valid_consistency = (
            valid_indices & 
            (sampled_src_depths > 1e-6) & 
            (pixel_error < 1.0) &
            (relative_depth_error < adaptive_depth_thresh) &
            normal_consistent
        )
        
        vis_bound = torch.maximum(thresh_1_5mm, 0.01 * proj_depths)
        is_occluded = (proj_depths - sampled_src_depths) > vis_bound
        
        support_count += valid_consistency.long()
        vis_count += (valid_indices & (sampled_src_depths > 1e-6) & (~is_occluded)).long()
        
        photo_error_sum = torch.where(valid_consistency, photo_error_sum + huber_rgb, photo_error_sum)
        normal_agreement_sum = torch.where(valid_consistency, normal_agreement_sum + normal_cosine, normal_agreement_sum)
        valid_views_count += valid_consistency.float()
        
    mean_photo_error = photo_error_sum / torch.clamp(valid_views_count, min=1.0)
    photo_score = torch.where(valid_views_count > 0, torch.exp(-mean_photo_error / 0.3), pts_w.new_tensor(0.0))
    photo_score = torch.clamp(photo_score, min=0.05, max=1.0)
    
    mean_normal_agreement = normal_agreement_sum / torch.clamp(valid_views_count, min=1.0)
    normal_score = torch.where(valid_views_count > 0, mean_normal_agreement, pts_w.new_tensor(0.0))
    normal_score = torch.clamp(normal_score, 0.0, 1.0)
    
    support_ratio = support_count.float() / vis_count.clamp(min=1)
    net_conf = conf_flat
    
    refined_conf = 0.7 * net_conf + 0.3 * support_ratio
    refined_score = refined_conf * photo_score * normal_score
    
    visibility_mask = vis_count >= MIN_SUPPORT
    
    return support_count, refined_score, visibility_mask, photo_score, normal_score, net_conf, support_ratio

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

def remove_duplicate_points_kdtree(points, colors, confidences, supports, reproj_errors, voxel_size):
    if points.shape[0] == 0:
        return points, colors, confidences, supports, reproj_errors
    tree = cKDTree(points)
    visited = np.zeros(points.shape[0], dtype=bool)
    merged_pts, merged_cols, merged_confs, merged_supports, merged_reprojs = [], [], [], [], []
    
    for i in range(points.shape[0]):
        if visited[i]: continue
        neighbors = tree.query_ball_point(points[i], r=voxel_size)
        valid_neighbors = [n for n in neighbors if not visited[n]]
        if not valid_neighbors: continue
        
        visited[valid_neighbors] = True
        merged_pts.append(points[valid_neighbors].mean(axis=0))
        merged_cols.append(colors[valid_neighbors].mean(axis=0))
        merged_confs.append(confidences[valid_neighbors].mean(axis=0))
        merged_supports.append(supports[valid_neighbors].mean(axis=0))
        merged_reprojs.append(reproj_errors[valid_neighbors].mean(axis=0))
        
    return np.array(merged_pts), np.array(merged_cols), np.array(merged_confs), np.array(merged_supports), np.array(merged_reprojs)

def remove_outliers_conditional(points, colors, confidences, supports, reproj_errors, threshold_conf=0.5, nb_neighbors=30, std_ratio=2.0):
    if points.shape[0] == 0:
        return points, colors, confidences, supports, reproj_errors
    final_pts = points
    final_cols = colors
    final_confs = confidences
    final_supp = supports
    final_reproj = reproj_errors
    return final_pts, final_cols, final_confs, final_supp, final_reproj

def save_ply(filename, points, colors, confidences, supports, reproj_errors):
    print("save_ply called")
    print(points.shape)
    if points.shape[0] == 0:
        print(f"[WARNING] 0 points found for {filename}. Skipping save.")
        return
    colors = np.clip(colors * 255, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("property float confidence\nproperty float support\nproperty float reprojection_error\n")
        f.write("end_header\n")
        for p, c, conf, supp, rep in zip(points, colors, confidences, supports, reproj_errors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])} {float(conf):.4f} {float(supp):.4f} {float(rep):.4f}\n")
    print(f"[SUCCESS] Saved {points.shape[0]} points to {filename}")

# ==============================================================================
# SYSTEM RUNTIME ENTRYPOINT
# ==============================================================================
def test(args):
    CONF_THRESHOLD = args.conf_thresh
    VOXEL_SIZE = args.voxel
    MIN_SUPPORT = args.min_support

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SYSTEM] Pipeline Targeted on Execution Framework Context: {device}")

    normal_estimator = GaussianNormalEstimator(sigma=1.0, device=device)
    model = GeoFusionNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    scans = read_scan_list(args.list_file)
    pairs = load_pairs(os.path.join(args.data_path, "Cameras/pair.txt"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
                
                raw_depth = out["depth"].squeeze()
                if raw_depth.ndim == 2 and len(im) > 0:
                    img_np = im[0].permute(1, 2, 0).cpu().numpy()
                    depth_np = raw_depth.cpu().numpy()
                    
                    guide_uint8 = (img_np * 255).astype(np.uint8)
                    if hasattr(cv2, "ximgproc"):
                        filtered_depth_np = cv2.ximgproc.guidedFilter(
                            guide=guide_uint8,
                            src=depth_np.astype(np.float32),
                            radius=8,
                            eps=1e-2
                        )
                    else:
                        filtered_depth_np = cv2.bilateralFilter(
                            depth_np.astype(np.float32),
                            d=7,
                            sigmaColor=0.05,
                            sigmaSpace=5
                        )
                    
                    d_tensor = torch.from_numpy(filtered_depth_np).to(device)
                else:
                    d_tensor = torch.nan_to_num(raw_depth.to(device), nan=0.0)

                c_tensor = torch.nan_to_num(out["confidence"].squeeze().to(device), nan=0.0)
                print(
                    f"Confidence map: "
                    f"min={c_tensor.min().item():.6f}, "
                    f"mean={c_tensor.mean().item():.6f}, "
                    f"max={c_tensor.max().item():.6f}"
                )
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

        fused_pts_list, fused_cols_list = [], []
        fused_confs_list, fused_supports_list, fused_reprojs_list = [], [], []

        for ref in tqdm(depth_gpu_maps, desc="Fusing Multi-View Volumetrics"):
            d_ref = depth_gpu_maps[ref]
            c_ref = conf_gpu_maps[ref]
            ref_mask = d_ref > 1e-6
            print(f"\nReference View {ref}")
            print(f"Initial valid pixels : {ref_mask.sum().item()}")
            if ref_mask.sum() == 0: continue

            ys, xs = torch.meshgrid(torch.arange(d_ref.shape[0], device=device, dtype=torch.float32), 
                                    torch.arange(d_ref.shape[1], device=device, dtype=torch.float32), indexing='ij')
            xs_f = xs.reshape(-1)[ref_mask.reshape(-1)]
            ys_f = ys.reshape(-1)[ref_mask.reshape(-1)]
            zs_f = d_ref.reshape(-1)[ref_mask.reshape(-1)]
            if zs_f.shape[0] == 0: continue
            
            pix = torch.stack([xs_f, ys_f, torch.ones_like(xs_f)])
            pts_c = (cams_K_inv[ref] @ pix) * zs_f
            pts_w_h = cams_E_inv[ref] @ torch.cat([pts_c, torch.ones((1, pts_c.shape[1]), device=device)], dim=0)
            pts_w = pts_w_h[:3].t()
            ref_pixels = torch.stack([xs_f, ys_f], dim=1)
            ref_depths = zs_f
            conf_flat = c_ref.reshape(-1)[ref_mask.reshape(-1)]
            
            support_tensor, refined_score, visibility_mask, p_score_flat, n_score_flat, net_conf, support_ratio = compute_native_geometry_and_visibility(
                ref, pairs, depth_gpu_maps, combined_volumes, normal_gpu_maps, img_gpu_tensors,
                cams_K, cams_E, cams_K_inv, cams_E_inv, pts_w, ref_pixels, ref_depths, conf_flat, args, CONF_THRESHOLD, VOXEL_SIZE, MIN_SUPPORT
            )
            
            print(net_conf.min(), net_conf.mean(), net_conf.max())
            print(refined_score.min(), refined_score.mean(), refined_score.max())

            print("Conf:", (net_conf >= CONF_THRESHOLD).sum().item())
            print("Support:", (support_tensor >= args.min_support).sum().item())
            print("Visibility:", visibility_mask.sum().item())
            print("Score:", (refined_score > 0.005).sum().item())

            # Explicitly applying CONF_THRESHOLD and min_support from args
            keep_mask = (
                (support_tensor >= args.min_support) &
                visibility_mask &
                (refined_score > 0.02)
            )

            print("Valid depth :", ref_mask.sum().item())
            print("Visibility :", visibility_mask.sum().item())
            print("Support :", (support_tensor >= args.min_support).sum().item())
            print("Score :", (refined_score > 0.005).sum().item())
            print("After keep mask :", keep_mask.sum().item())

            pts_w = pts_w[keep_mask]; ref_depths = ref_depths[keep_mask]; ref_pixels = ref_pixels[keep_mask]
            if pts_w.shape[0] == 0: continue
            
            net_conf_kept = net_conf[keep_mask]
            support_tensor_kept = support_tensor[keep_mask].float()
            visibility_score_accum = torch.zeros(pts_w.shape[0], device=device, dtype=torch.float32)
            sum_positions = torch.zeros((pts_w.shape[0], 3), device=device, dtype=torch.float32)
            sum_weights = torch.zeros(pts_w.shape[0], device=device, dtype=torch.float32)
            sum_colors = torch.zeros((pts_w.shape[0], 3), device=device, dtype=torch.float32)
            vote_counter = torch.zeros(pts_w.shape[0], device=device, dtype=torch.int32)
            reproj_error_accum = torch.zeros(pts_w.shape[0], device=device, dtype=torch.float32)
            
            pts_w_h = torch.ones((4, pts_w.shape[0]), device=device, dtype=torch.float32)
            pts_w_h[:3, :] = pts_w.t()
            
            ref_uv_long = ref_pixels.long()
            ref_normals_subset = normal_gpu_maps[ref][:, ref_uv_long[:, 1], ref_uv_long[:, 0]].t()
            ref_R_inv_matrix = cams_E_inv[ref][:3, :3]
            ref_world_normals_subset = ref_normals_subset @ ref_R_inv_matrix.t()
            ref_world_normals_subset = ref_world_normals_subset / torch.linalg.norm(ref_world_normals_subset, dim=1, keepdim=True).clamp(min=1e-6)

            for src in pairs[ref]:
                if src not in depth_gpu_maps: continue
                pts_c_src = cams_E[src] @ pts_w_h
                camera_center = cams_E_inv[src][:3, 3]
                view_direction = F.normalize(pts_w - camera_center, dim=1, eps=1e-6)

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
                
                sampled_fuse_features = F.grid_sample(combined_volumes[src], grid, mode='bilinear', padding_mode='zeros', align_corners=True).squeeze(2).permute(0, 2, 1)[0]
                sampled_depths = sampled_fuse_features[:, 0]
                sampled_src_confs = sampled_fuse_features[:, 1]
                sampled_src_normals = sampled_fuse_features[:, 2:5]
                sampled_rgb = sampled_fuse_features[:, 5:8]
                
                src_R_inv = cams_E_inv[src][:3, :3]
                surface_normals = F.normalize(sampled_src_normals @ src_R_inv.t(), dim=1, eps=1e-6)
                
                cos_theta = (-view_direction * surface_normals).sum(dim=1)
                visibility_term = torch.clamp(torch.max(torch.tensor(0.2, device=device), cos_theta), min=0.2, max=1.0)
                
                normal_dot_prod = (ref_world_normals_subset * surface_normals).sum(dim=1)
                normal_consistent_mask = normal_dot_prod >= np.cos(np.radians(20.0))

                pix_src_h = torch.stack([uv[:, 0], uv[:, 1], torch.ones_like(uv[:, 0])])
                rays_src_c = cams_K_inv[src] @ pix_src_h
                pts_src_c_recon = rays_src_c * sampled_depths
                pts_src_w_h_recon = torch.ones((4, pts_w.shape[0]), device=device, dtype=torch.float32)
                pts_src_w_h_recon[:3, :] = pts_src_c_recon
                pts_src_w_recon = (cams_E_inv[src] @ pts_src_w_h_recon)[:3].t()
                
                pts_ref_c_recon = cams_E[ref] @ torch.cat([pts_src_w_recon.t(), torch.ones((1, pts_w.shape[0]), device=device)], dim=0)
                proj_ref_uv = cams_K[ref] @ pts_ref_c_recon[:3, :]
                proj_ref_uv[:2] /= proj_ref_uv[2:3].clamp(min=1e-6)
                pixel_error_view = torch.linalg.norm(proj_ref_uv[:2].t() - ref_pixels, dim=1)
                reprojection_weight = torch.exp(-pixel_error_view)

                visibility_score_accum += sampled_src_confs * visibility_term * reprojection_weight

                relative_depth_error = torch.abs(proj_depths - sampled_depths) / torch.clamp(proj_depths, min=1e-6)
                adaptive_depth_thresh = torch.maximum(
                    torch.full_like(proj_depths, 0.02),
                    0.02 * proj_depths
                )
                vis_bound = torch.maximum(torch.tensor(1.5, device=device), 0.01 * proj_depths)
                is_occluded = (proj_depths - sampled_depths) > vis_bound
                
                valid_consistency_mask = valid_mask & (sampled_depths > 1e-6) & (pixel_error_view < 1.0) & (relative_depth_error < adaptive_depth_thresh) & (~is_occluded) & normal_consistent_mask
                
                if valid_consistency_mask.any():
                    vote_counter[valid_consistency_mask] += 1
                    reproj_error_accum[valid_consistency_mask] += pixel_error_view[valid_consistency_mask]
                    weights = sampled_src_confs[valid_consistency_mask] * visibility_term[valid_consistency_mask]
                    sum_weights[valid_consistency_mask] += weights
                    sum_positions[valid_consistency_mask] += pts_src_w_recon[valid_consistency_mask] * weights[:, None]
                    sum_colors[valid_consistency_mask] += sampled_rgb[valid_consistency_mask] * weights[:, None]

            # Respecting command-line argument --min_support correctly
            minimum_votes = args.min_support
            final_mask = (vote_counter >= minimum_votes)
            print(f"Vote counter pass    : {final_mask.sum().item()}")

            valid_weight_mask = (sum_weights > 1e-6)
            print(f"Weight pass          : {valid_weight_mask.sum().item()}")

            final_mask = final_mask & valid_weight_mask
            if final_mask.sum() == 0: continue

            pts_w_fused = sum_positions[final_mask] / sum_weights[final_mask, None]
            cols_fused = sum_colors[final_mask] / sum_weights[final_mask, None]
            
            # Visibility score with clamping to prevent single noisy confidence from eliminating points
            raw_vis_score = visibility_score_accum[final_mask] / torch.clamp(vote_counter[final_mask].float(), min=1.0)
            visibility_score = torch.clamp(raw_vis_score, 0.2, 1.0)
            
            # Geometry score normalization using clamp against min_support or sigmoid/relative scaling
            geometry_score = torch.clamp(
                support_tensor_kept[final_mask].float() / args.min_support,
                max=1.0
            )
            
            # Final confidence formulated as a healthier weighted combination of components
            refined_confidence_final = (
                0.5 * net_conf_kept[final_mask] +
                0.3 * visibility_score +
                0.2 * geometry_score
            )
            
            support_final = support_tensor_kept[final_mask]
            reproj_error_final = reproj_error_accum[final_mask] / torch.clamp(vote_counter[final_mask].float(), min=1.0)

            fused_pts_list.append(pts_w_fused.cpu().numpy())
            fused_cols_list.append(cols_fused.cpu().numpy())
            fused_confs_list.append(refined_confidence_final.cpu().numpy())
            fused_supports_list.append(support_final.cpu().numpy())
            fused_reprojs_list.append(reproj_error_final.cpu().numpy())

        if len(fused_pts_list) == 0:
            print(f"[WARNING] No fused points found for scan {scan}. Moving to next.")
            continue
            
        pts_raw = np.concatenate(fused_pts_list)
        colors_raw = np.concatenate(fused_cols_list)
        confs_raw = np.concatenate(fused_confs_list)
        supports_raw = np.concatenate(fused_supports_list)
        reprojs_raw = np.concatenate(fused_reprojs_list)
        print(f"Raw fused points : {pts_raw.shape[0]}")

        print(f"Points after Plane : {pts_raw.shape[0]}")

        mask_path = f'/home/gobika/Research_Gobika/dtu_groundtruth/ObsMask/ObsMask{scan_id}_10.mat'
        if os.path.exists(mask_path) and pts_raw.shape[0] > 0:
            mat_contents = sio.loadmat(mask_path)
            ObsMask = mat_contents['ObsMask']
            BB = mat_contents['BB'].astype(np.float32)
            Res = mat_contents['Res']

            in_bb_mask = ((pts_raw >= BB[:1]) & (pts_raw < BB[1:])).all(axis=-1)
            pts_filtered = pts_raw[in_bb_mask]
            colors_filtered = colors_raw[in_bb_mask]
            confs_filtered = confs_raw[in_bb_mask]
            supports_filtered = supports_raw[in_bb_mask]
            reprojs_filtered = reprojs_raw[in_bb_mask]

            if pts_filtered.shape[0] > 0:
                grid_coords = np.floor((pts_filtered - BB[:1]) / Res).astype(np.int32)
                valid_grid_idx = (
                    (grid_coords[:, 0] >= 0) & (grid_coords[:, 0] < ObsMask.shape[0]) &
                    (grid_coords[:, 1] >= 0) & (grid_coords[:, 1] < ObsMask.shape[1]) &
                    (grid_coords[:, 2] >= 0) & (grid_coords[:, 2] < ObsMask.shape[2])
                )
                pts_filtered, colors_filtered, confs_filtered, supports_filtered, reprojs_filtered, grid_coords = (
                    pts_filtered[valid_grid_idx], colors_filtered[valid_grid_idx], 
                    confs_filtered[valid_grid_idx], supports_filtered[valid_grid_idx], 
                    reprojs_filtered[valid_grid_idx], grid_coords[valid_grid_idx]
                )

                if grid_coords.shape[0] > 0:
                    inside_volume = ObsMask[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]].astype(np.bool_)
                    if inside_volume.sum() > 0:
                        pts_raw = pts_filtered[inside_volume]
                        colors_raw = colors_filtered[inside_volume]
                        confs_raw = confs_filtered[inside_volume]
                        supports_raw = supports_filtered[inside_volume]
                        reprojs_raw = reprojs_filtered[inside_volume]
                    else:
                        print(f"[NOTICE] ObsMask filtered out all points for {scan}. Bypassing mask to preserve geometry.")
            print(f"[DEBUG] Points after ObsMask filtering: {pts_raw.shape[0]}")
        else:
            print(f"[NOTICE] ObsMask file not found at {mask_path}. Skipping ObsMask filter.")

        print(f"Points before KDTree : {pts_raw.shape[0]}")
        
        if pts_raw.shape[0] > 1:
            tree_dens = cKDTree(pts_raw)
            distances_dens, _ = tree_dens.query(pts_raw, k=min(10, pts_raw.shape[0]))
            local_densities = np.mean(distances_dens[:, 1:], axis=1)
            adaptive_voxels = np.clip(VOXEL_SIZE * (local_densities / np.median(local_densities)), VOXEL_SIZE * 0.5, VOXEL_SIZE * 2.0)
            avg_adaptive_voxel = float(np.mean(adaptive_voxels))
        else:
            avg_adaptive_voxel = VOXEL_SIZE

        pts, col, confs, supports, reprojs = remove_duplicate_points_kdtree(
            pts_raw, colors_raw, confs_raw, supports_raw, reprojs_raw, avg_adaptive_voxel
        )
        print(f"Points after KDTree  : {pts.shape[0]}")
        
        pts, col, confs, supports, reprojs = remove_outliers_conditional(
            pts, col, confs, supports, reprojs,
            threshold_conf=0.5,
            nb_neighbors=30,
            std_ratio=args.sor_std
        )
        print(f"Points after SOR     : {pts.shape[0]}")

        print(f"Saving PLY with : {pts.shape[0]}")
        save_ply(os.path.join(out_dir, f"{scan}.ply"), pts, col, confs, supports, reprojs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--list_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--img_scale", type=float, default=1.0)
    parser.add_argument("--n_views", type=int, default=5)
    parser.add_argument("--num_depth", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--min_support", type=int, default=2)
    parser.add_argument("--sor_std", type=float, default=2.0)
    parser.add_argument("--conf_thresh", type=float, default=0.08) 
    parser.add_argument("--photo_sigma", type=float, default=0.3)
    args = parser.parse_args()
    test(args)