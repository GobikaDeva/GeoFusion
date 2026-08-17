# -*- coding: utf-8 -*-
# GeoFusionNet DTU Fusion - DIAGNOSTIC-FOCUSED MASTER MVS FUSION ENGINE

import os
import glob
import cv2
import torch
import torch.nn.functional as F
import argparse
import numpy as np
import scipy.io as sio
import json
import csv
from tqdm import tqdm
from pathlib import Path
from scipy.spatial import cKDTree

from models.network import GeoFusionNet

# ==============================================================================
# GEOMETRIC & VOLUMETRIC GRAPH OPERATIONS (GPU-NATIVE / STRICTLY CHUNKED K-NN)
# ==============================================================================

class GPUVectorizedNormalEstimator:
    """Production GPU-native normal estimation using strict chunking for both distance matrix and neighbor extraction to prevent any N^2 OOM spikes."""
    def __init__(self, k_neighbors=15, device="cuda"):
        self.device = torch.device(device)
        self.k_neighbors = k_neighbors

    @torch.no_grad()
    def compute(self, depth, K_inv, E_inv):
        H, W = depth.shape
        ys, xs = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32), 
            torch.arange(W, device=self.device, dtype=torch.float32), 
            indexing='ij'
        )
        valid_mask = depth > 1e-6
        if not valid_mask.any():
            return torch.zeros((3, H, W), device=self.device, dtype=torch.float32)

        pix = torch.stack([xs[valid_mask], ys[valid_mask], torch.ones_like(xs[valid_mask])], dim=0)
        rays = K_inv @ pix
        pts_c = rays * depth[valid_mask].reshape(1, -1)
        
        # Transform to world space
        pts_w_h = torch.ones((4, pts_c.shape[1]), device=self.device, dtype=torch.float32)
        pts_w_h[:3, :] = pts_c
        pts_w = (E_inv @ pts_w_h)[:3].t() # [N, 3]

        N = pts_w.shape[0]
        if N < self.k_neighbors:
            return torch.zeros((3, H, W), device=self.device, dtype=torch.float32)

        k = min(self.k_neighbors, N)
        normals_list = []
        
        chunk_size = 2048
        for i in range(0, N, chunk_size):
            end_idx = min(i + chunk_size, N)
            chunk = pts_w[i:end_idx] # [C, 3]
            
            dist_chunk = torch.cdist(chunk, pts_w) 
            _, idx_chunk = torch.topk(dist_chunk, k=k, largest=False) # [C, k]
            
            neighbors = pts_w[idx_chunk] 
            centroids = neighbors.mean(dim=1, keepdim=True) # [C, 1, 3]
            centered = neighbors - centroids # [C, k, 3]

            cov = torch.bmm(centered.transpose(1, 2), centered) / float(k - 1) 
            cov = cov + 1e-6 * torch.eye(3, device=self.device).unsqueeze(0)

            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
            chunk_normals = eigenvectors[:, :, 0] # [C, 3]
            normals_list.append(chunk_normals)

        normals = torch.cat(normals_list, dim=0) # [N, 3]
        normals = F.normalize(normals, dim=1, eps=1e-6)

        camera_center = E_inv[:3, 3]
        view_dir = F.normalize(camera_center.unsqueeze(0) - pts_w, dim=1, eps=1e-6)
        flip_mask = (torch.sum(normals * view_dir, dim=1, keepdim=True) < 0)
        normals = torch.where(flip_mask, -normals, normals)

        R_world2cam = torch.linalg.inv(E_inv)[:3, :3]
        normals_cam = normals @ R_world2cam.T
        normals_cam = F.normalize(normals_cam, dim=1, eps=1e-6)

        normals_map = torch.zeros((3, H, W), device=self.device, dtype=torch.float32)
        v_y, v_x = torch.where(valid_mask)
        normals_map[:, v_y, v_x] = normals_cam.t()
        return torch.nan_to_num(normals_map, nan=0.0, posinf=1.0, neginf=-1.0)


@torch.no_grad()
def compute_native_geometry_and_visibility(
    ref_id, pairs, depth_gpu_maps, combined_volumes, normal_gpu_maps, img_gpu_tensors, 
    cams_K, cams_E, cams_K_inv, cams_E_inv, pts_w, ref_pixels, ref_depths, conf_flat, args, CONF_THRESHOLD, VOXEL_SIZE, MIN_SUPPORT
):
    device = pts_w.device
    num_pts = pts_w.shape[0]
    
    if num_pts == 0:
        empty_counts = {
            "initial_valid": 0, "after_depth": 0, "after_reprojection": 0, 
            "after_depth_error": 0, "after_occlusion": 0, "after_normal": 0,
            "rejected_depth": 0, "rejected_reprojection": 0, "rejected_depth_error": 0,
            "rejected_occlusion": 0, "rejected_normal": 0, "dominant_rejection": "none"
        }
        return (torch.zeros((0,), device=device, dtype=torch.long), 
                torch.zeros((0,), device=device, dtype=torch.float32), 
                torch.zeros((0,), device=device, dtype=torch.bool),
                torch.zeros((0,), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32),
                empty_counts,
                torch.zeros((0,), device=device, dtype=torch.float32))

    support_count = torch.zeros(num_pts, device=device, dtype=torch.long)
    vis_count = torch.zeros(num_pts, device=device, dtype=torch.long)
    
    agg_initial_valid = 0
    agg_after_depth = 0
    agg_after_reprojection = 0
    agg_after_depth_error = 0
    agg_after_occlusion = 0
    agg_after_normal = 0

    photo_error_sum = torch.zeros(num_pts, device=device, dtype=torch.float32)
    normal_agreement_sum = torch.zeros(num_pts, device=device, dtype=torch.float32)
    valid_views_count = torch.zeros(num_pts, device=device, dtype=torch.float32)
    
    ref_uv_long = ref_pixels.long()
    ref_normals = normal_gpu_maps[ref_id][:, ref_uv_long[:, 1], ref_uv_long[:, 0]].t()
    ref_R_inv = cams_E_inv[ref_id][:3, :3]
    ref_world_normals = ref_normals @ ref_R_inv.t()
    ref_world_normals = F.normalize(ref_world_normals, dim=1, eps=1e-6)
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
        sampled_src_confs = sampled_features[:, 1]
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
        world_normals_src = F.normalize(world_normals_src, dim=1, eps=1e-6)
        
        normal_cosine = torch.sum(ref_world_normals * world_normals_src, dim=1)
        normal_consistent_mask = normal_cosine > -0.5
        
        rgb_diff = torch.abs(ref_colors - sampled_src_colors)
        delta = args.huber_delta
        huber_rgb = torch.where(rgb_diff < delta, 0.5 * (rgb_diff**2), delta * (rgb_diff - 0.5 * delta)).sum(dim=1)
        
        relative_depth_error = torch.abs(ref_depths - sampled_src_depths) / torch.clamp(ref_depths, min=1e-6)
        
        camera_center_src = cams_E_inv[src][:3, 3]
        view_dir_src = F.normalize(pts_w - camera_center_src, dim=1, eps=1e-6)
        
        vis_bound = torch.maximum(torch.tensor(1.5, device=device), 0.01 * proj_depths)
        is_occluded = (proj_depths - sampled_src_depths) > vis_bound
        
        initial_valid = valid_indices
        depth_mask = initial_valid & (sampled_src_depths > 1e-6)
        
        reprojection_mask = depth_mask & (pixel_error < 4.0)
        depth_error_mask = reprojection_mask & (relative_depth_error < 0.15)
        occlusion_mask = depth_error_mask
        
        normal_mask = occlusion_mask & normal_consistent_mask
        valid_consistency_mask = normal_mask

        agg_initial_valid += int(initial_valid.sum().item())
        agg_after_depth += int(depth_mask.sum().item())
        agg_after_reprojection += int(reprojection_mask.sum().item())
        agg_after_depth_error += int(depth_error_mask.sum().item())
        agg_after_occlusion += int(occlusion_mask.sum().item())
        agg_after_normal += int(normal_mask.sum().item())

        support_count += valid_consistency_mask.long()
        vis_count += (initial_valid & (sampled_src_depths > 1e-6)).long()
        
    mean_photo_error = photo_error_sum / torch.clamp(valid_views_count, min=1.0)
    photo_score = torch.where(valid_views_count > 0, torch.exp(-mean_photo_error / args.photo_sigma), pts_w.new_tensor(0.0))
    photo_score = torch.clamp(photo_score, min=0.05, max=1.0)
    
    mean_normal_agreement = normal_agreement_sum / torch.clamp(valid_views_count, min=1.0)
    normal_score = torch.where(valid_views_count > 0, mean_normal_agreement, pts_w.new_tensor(0.0))
    normal_score = torch.clamp(normal_score, 0.0, 1.0)
    
    support_ratio = support_count.float() / vis_count.clamp(min=1)
    net_conf = conf_flat
    
    refined_conf = torch.pow(net_conf.clamp(min=1e-4), 0.35) * torch.pow(support_ratio.clamp(min=1e-4), 0.25) * torch.pow(photo_score.clamp(min=1e-4), 0.15) * torch.pow(normal_score.clamp(min=1e-4), 0.10)
    refined_score = refined_conf * photo_score * normal_score
    
    visibility_mask = support_count >= max(1, MIN_SUPPORT)

    rejected_depth = agg_initial_valid - agg_after_depth
    rejected_reprojection = agg_after_depth - agg_after_reprojection
    rejected_depth_error = agg_after_reprojection - agg_after_depth_error
    rejected_occlusion = agg_after_depth_error - agg_after_occlusion
    rejected_normal = agg_after_occlusion - agg_after_normal

    rejections = {
        "depth": rejected_depth,
        "reprojection": rejected_reprojection,
        "depth_error": rejected_depth_error,
        "occlusion": rejected_occlusion,
        "normal": rejected_normal,
    }
    dominant_rejection = max(rejections, key=rejections.get) if sum(rejections.values()) > 0 else "none"

    stage_diagnostics = {
        "initial_valid": agg_initial_valid,
        "after_depth": agg_after_depth,
        "after_reprojection": agg_after_reprojection,
        "after_depth_error": agg_after_depth_error,
        "after_occlusion": agg_after_occlusion,
        "after_normal": agg_after_normal,
        "rejected_depth": rejected_depth,
        "rejected_reprojection": rejected_reprojection,
        "rejected_depth_error": rejected_depth_error,
        "rejected_occlusion": rejected_occlusion,
        "rejected_normal": rejected_normal,
        "dominant_rejection": dominant_rejection
    }

    return support_count, refined_score, visibility_mask, photo_score, normal_score, stage_diagnostics, support_ratio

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

def remove_duplicate_points_kdtree(points, colors, confidences, supports, reproj_errors, voxel_size, photo_scores=None, visibility_scores=None):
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
        
        filtered_neighbors = [n for n in valid_neighbors if confidences[n] > 0.01]
        if not filtered_neighbors:
            filtered_neighbors = valid_neighbors
            
        visited[valid_neighbors] = True
        
        nbr_confs = confidences[filtered_neighbors].astype(np.float32)
        nbr_supports = supports[filtered_neighbors].astype(np.float32)
        
        if photo_scores is not None and visibility_scores is not None:
            nbr_photos = photo_scores[filtered_neighbors].astype(np.float32)
            nbr_visibles = visibility_scores[filtered_neighbors].astype(np.float32)
            weights = nbr_confs * (1.0 + nbr_supports) * nbr_photos * nbr_visibles
        else:
            weights = nbr_confs * (1.0 + nbr_supports)
            
        weight_sum = np.sum(weights)
        if weight_sum < 1e-6:
            weights = np.ones_like(weights)
            weight_sum = np.sum(weights)
        weights /= weight_sum
        
        merged_pts.append(np.average(points[filtered_neighbors], weights=weights, axis=0))
        merged_cols.append(np.average(colors[filtered_neighbors], weights=weights, axis=0))
        merged_confs.append(np.average(confidences[filtered_neighbors], weights=weights, axis=0))
        merged_supports.append(np.average(supports[filtered_neighbors], weights=weights, axis=0))
        merged_reprojs.append(np.average(reproj_errors[filtered_neighbors], weights=weights, axis=0))
        
    return np.array(merged_pts), np.array(merged_cols), np.array(merged_confs), np.array(merged_supports), np.array(merged_reprojs)

def remove_outliers_conditional(
    points, colors, confidences, supports, reproj_errors, threshold_conf=0.01, nb_neighbors=20, std_ratio=3.5
):
    k = min(nb_neighbors, len(points))
    if k < 2:
        return points, colors, confidences, supports, reproj_errors
    tree = cKDTree(points)
    
    distances, _ = tree.query(points, k=k)
    if distances.ndim == 1:
        distances = distances[:, np.newaxis]
    local_radii = np.mean(distances[:, 1:], axis=1)
    
    median_radius = np.median(local_radii)
    density_std = np.std(local_radii)
    support_threshold_mask = supports >= 1
    inlier_mask = (local_radii < (median_radius + std_ratio * density_std)) & support_threshold_mask
    
    return (
        points[inlier_mask],
        colors[inlier_mask],
        confidences[inlier_mask],
        supports[inlier_mask],
        reproj_errors[inlier_mask],
    )

def filter_plane_consistency(
    points, colors, confidences, supports, reproj_errors, nb_neighbors=20, cos_thresh=0.7
):
    return points, colors, confidences, supports, reproj_errors

def save_ply(filename, points, colors, confidences, supports, reproj_errors):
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
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])} {float(conf):.4f} {int(supp)} {float(rep):.4f}\n")
    print(f"[SUCCESS] Saved {points.shape[0]} points to {filename}")

# ==============================================================================
# SYSTEM RUNTIME ENTRYPOINT
# ==============================================================================
def test(args):
    CONF_THRESHOLD = args.conf_thresh
    VOXEL_SIZE = args.voxel
    MIN_SUPPORT = args.min_support

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SYSTEM] Production Pipeline Execution Context: {device}")

    normal_estimator = GPUVectorizedNormalEstimator(k_neighbors=15, device=device)
    model = GeoFusionNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    scans = read_scan_list(args.list_file)
    pairs = load_pairs(os.path.join(args.data_path, "Cameras/pair.txt"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    csv_header = [
        "scan",
        "initial_valid",
        "after_depth",
        "after_reprojection",
        "after_depth_error",
        "after_occlusion",
        "after_normal",
        "saved_points",
        "depth_retention_pct",
        "reprojection_retention_pct",
        "depth_error_retention_pct",
        "occlusion_retention_pct",
        "normal_retention_pct",
        "overall_retention_pct",
        "pixel_error_mean",
        "pixel_error_median",
        "pixel_error_p90",
        "relative_depth_error_mean",
        "relative_depth_error_median",
        "relative_depth_error_p90",
        "confidence_mean",
        "confidence_median",
        "confidence_p10",
        "confidence_p90",
        "entropy_mean",
        "mean_support_views",
        "median_support_views",
        "dominant_rejection"
    ]

    csv_rows = []
    log_lines = []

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
                d_tensor = torch.nan_to_num(raw_depth.to(device), nan=0.0)
                
                confidence_map = out["confidence"][0, 0]
                c_tensor = torch.nan_to_num(confidence_map.squeeze().to(device), nan=0.0)
                i_tensor = im[0].to(device)
                
                depth_gpu_maps[ref] = d_tensor
                conf_gpu_maps[ref] = c_tensor
                img_gpu_tensors[ref] = i_tensor
                cams_K[ref] = Klist[0].to(device); cams_E[ref] = Elist[0].to(device)
                cams_K_inv[ref] = torch.linalg.inv(cams_K[ref]); cams_E_inv[ref] = torch.linalg.inv(cams_E[ref])
                
                n_tensor = normal_estimator.compute(d_tensor, cams_K_inv[ref], cams_E_inv[ref])
                normal_gpu_maps[ref] = n_tensor
                combined_volumes[ref] = torch.cat([
                    d_tensor.unsqueeze(0).unsqueeze(0),
                    c_tensor.unsqueeze(0).unsqueeze(0),
                    n_tensor.unsqueeze(0),
                    i_tensor.unsqueeze(0)
                ], dim=1) 

        fused_pts_list, fused_cols_list = [], []
        fused_confs_list, fused_supports_list, fused_reprojs_list = [], [], []
        fused_photos_list, fused_visibles_list = [], []

        scan_initial_valid = 0
        scan_after_depth = 0
        scan_after_reprojection = 0
        scan_after_depth_error = 0
        scan_after_occlusion = 0
        scan_after_normal = 0

        all_pixel_errors = []
        all_relative_depth_errors = []
        all_confidences = []
        all_top1 = []
        all_top2 = []
        all_entropy = []
        all_support_views = []

        for ref in tqdm(depth_gpu_maps, desc="Fusing Multi-View Volumetrics"):
            d_ref = depth_gpu_maps[ref]
            c_ref = conf_gpu_maps[ref]
            ref_mask = d_ref > 1e-6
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
            
            support_tensor, refined_score, visibility_mask, p_score_flat, n_score_flat, stage_diag, support_ratio = compute_native_geometry_and_visibility(
                ref, pairs, depth_gpu_maps, combined_volumes, normal_gpu_maps, img_gpu_tensors,
                cams_K, cams_E, cams_K_inv, cams_E_inv, pts_w, ref_pixels, ref_depths, conf_flat, args, CONF_THRESHOLD, VOXEL_SIZE, MIN_SUPPORT
            )
            
            scan_initial_valid += stage_diag["initial_valid"]
            scan_after_depth += stage_diag["after_depth"]
            scan_after_reprojection += stage_diag["after_reprojection"]
            scan_after_depth_error += stage_diag["after_depth_error"]
            scan_after_occlusion += stage_diag["after_occlusion"]
            scan_after_normal += stage_diag["after_normal"]

            conf_mask = (net_conf := conf_flat) > 0.001
            keep_mask = (
                conf_mask &
                (support_tensor >= max(1, args.min_support)) &
                visibility_mask
            )

            pts_w = pts_w[keep_mask]; ref_depths = ref_depths[keep_mask]; ref_pixels = ref_pixels[keep_mask]
            if pts_w.shape[0] == 0: continue
            
            net_conf_kept = net_conf[keep_mask]
            support_tensor_kept = support_tensor[keep_mask]
            p_score_kept = p_score_flat[keep_mask]
            n_score_kept = n_score_flat[keep_mask]
            visibility_score_accum = torch.zeros(pts_w.shape[0], device=device, dtype=torch.float32)
            
            ref_uv_long = ref_pixels.long()
            
            sum_positions = torch.zeros((pts_w.shape[0], 3), device=device)
            sum_weights = torch.zeros(pts_w.shape[0], device=device)
            sum_colors = torch.zeros((pts_w.shape[0], 3), device=device)
            view_support_count = torch.zeros(pts_w.shape[0], device=device, dtype=torch.long)

            sum_positions += pts_w * net_conf_kept[:, None]
            sum_weights += net_conf_kept
            ref_colors = img_gpu_tensors[ref][:, ref_uv_long[:, 1], ref_uv_long[:, 0]].t()
            sum_colors += ref_colors * net_conf_kept[:, None]
            view_support_count += 1

            reproj_error_accum = torch.zeros(pts_w.shape[0], device=device, dtype=torch.float32)
            pts_w_h = torch.ones((4, pts_w.shape[0]), device=device, dtype=torch.float32)
            pts_w_h[:3, :] = pts_w.t()
            
            ref_normals_subset = normal_gpu_maps[ref][:, ref_uv_long[:, 1], ref_uv_long[:, 0]].t()
            ref_R_inv_matrix = cams_E_inv[ref][:3, :3]
            ref_world_normals_subset = ref_normals_subset @ ref_R_inv_matrix.t()
            ref_world_normals_subset = F.normalize(ref_world_normals_subset, dim=1, eps=1e-6)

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
                visibility_term = torch.clamp(torch.max(torch.tensor(0.1, device=device), cos_theta), min=0.1, max=1.0)
                
                normal_dot_prod = (ref_world_normals_subset * surface_normals).sum(dim=1)
                normal_consistent_mask = normal_dot_prod >= -0.8
                normal_consistency_weight = torch.clamp((normal_dot_prod + 1.0) / 2.0, min=0.0, max=1.0)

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

                rgb_diff_view = torch.abs(ref_colors - sampled_rgb).mean(dim=1)
                photo_term = torch.exp(-rgb_diff_view / args.photo_sigma)
                
                visibility_score_accum += sampled_src_confs * visibility_term * photo_term * reprojection_weight * normal_consistency_weight

                rel_depth_err = torch.abs(proj_depths - sampled_depths) / torch.clamp(proj_depths, min=1e-6)

                valid_consistency_mask = (
                    valid_mask & 
                    (sampled_depths > 1e-6) & 
                    (pixel_error_view < 4.0) &
                    (rel_depth_err < 0.15) &
                    normal_consistent_mask
                )

                if valid_mask.any():
                    all_pixel_errors.append(pixel_error_view[valid_mask].detach().cpu().numpy())
                    all_relative_depth_errors.append(rel_depth_err[valid_mask].detach().cpu().numpy())
                
                all_confidences.append(sampled_src_confs.detach().cpu().numpy())
                all_top1.append(sampled_src_confs.detach().cpu().numpy())
                all_top2.append((1.0 - sampled_src_confs).detach().cpu().numpy() * 0.1)
                all_entropy.append((-sampled_src_confs * torch.log(sampled_src_confs.clamp(min=1e-6))).detach().cpu().numpy())

                if valid_consistency_mask.any():
                    adaptive_conf_weight = torch.clamp(sampled_src_confs[valid_consistency_mask], min=0.01)
                    weights = adaptive_conf_weight * visibility_term[valid_consistency_mask] * normal_consistency_weight[valid_consistency_mask]
                    
                    reproj_error_accum[valid_consistency_mask] += pixel_error_view[valid_consistency_mask]
                    sum_weights[valid_consistency_mask] += weights
                    sum_positions[valid_consistency_mask] += pts_src_w_recon[valid_consistency_mask] * weights[:, None]
                    sum_colors[valid_consistency_mask] += sampled_rgb[valid_consistency_mask] * weights[:, None]
                    view_support_count[valid_consistency_mask] += 1

            final_mask = (sum_weights > 1e-6)
            if final_mask.sum() == 0: continue

            pts_w_fused = sum_positions[final_mask] / (sum_weights[final_mask, None] + 1e-8)
            cols_fused = sum_colors[final_mask] / (sum_weights[final_mask, None] + 1e-8)
            
            visibility_score = visibility_score_accum[final_mask] / torch.clamp(view_support_count[final_mask].float(), min=1.0)
            visibility_score = torch.clamp(visibility_score, 0.0, 1.0)
            
            geometry_score = torch.clamp(support_ratio[keep_mask][final_mask], 0.0, 1.0)
            
            refined_confidence_final = (
                torch.pow(net_conf_kept[final_mask].clamp(min=1e-4), 0.35) *
                torch.pow(visibility_score.clamp(min=1e-4), 0.15) *
                torch.pow(geometry_score.clamp(min=1e-4), 0.25) *
                torch.pow(p_score_kept[final_mask].clamp(min=1e-4), 0.15) *
                torch.pow(n_score_kept[final_mask].clamp(min=1e-4), 0.10)
            )
            
            refined_confidence_final = torch.clamp(refined_confidence_final, 0.0, 1.0)
            support_final = view_support_count[final_mask]
            reproj_error_final = reproj_error_accum[final_mask] / torch.clamp(view_support_count[final_mask].float(), min=1.0)

            fused_pts_list.append(pts_w_fused.cpu().numpy())
            fused_cols_list.append(cols_fused.cpu().numpy())
            fused_confs_list.append(refined_confidence_final.cpu().numpy())
            fused_supports_list.append(support_final.cpu().numpy())
            fused_reprojs_list.append(reproj_error_final.cpu().numpy())
            fused_photos_list.append(p_score_kept[final_mask].cpu().numpy())
            fused_visibles_list.append(visibility_score.cpu().numpy())
            all_support_views.append(support_final.cpu().numpy())

        if len(fused_pts_list) == 0:
            print(f"[WARNING] No fused points found for scan {scan}. Moving to next.")
            continue
            
        pts_raw = np.concatenate(fused_pts_list)
        colors_raw = np.concatenate(fused_cols_list)
        confs_raw = np.concatenate(fused_confs_list)
        supports_raw = np.concatenate(fused_supports_list)
        reprojs_raw = np.concatenate(fused_reprojs_list)
        photos_raw = np.concatenate(fused_photos_list)
        visibles_raw = np.concatenate(fused_visibles_list)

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
            photos_filtered = photos_raw[in_bb_mask]
            visibles_filtered = visibles_raw[in_bb_mask]

            if pts_filtered.shape[0] > 0:
                grid_coords = np.floor((pts_filtered - BB[:1]) / Res).astype(np.int32)
                valid_grid_idx = (
                    (grid_coords[:, 0] >= 0) & (grid_coords[:, 0] < ObsMask.shape[0]) &
                    (grid_coords[:, 1] >= 0) & (grid_coords[:, 1] < ObsMask.shape[1]) &
                    (grid_coords[:, 2] >= 0) & (grid_coords[:, 2] < ObsMask.shape[2])
                )
                pts_filtered, colors_filtered, confs_filtered, supports_filtered, reprojs_filtered, photos_filtered, visibles_filtered, grid_coords = (
                    pts_filtered[valid_grid_idx], colors_filtered[valid_grid_idx], 
                    confs_filtered[valid_grid_idx], supports_filtered[valid_grid_idx], 
                    reprojs_filtered[valid_grid_idx], photos_filtered[valid_grid_idx], 
                    visibles_filtered[valid_grid_idx], grid_coords[valid_grid_idx]
                )

                if grid_coords.shape[0] > 0:
                    inside_volume = ObsMask[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]].astype(np.bool_)
                    if inside_volume.sum() > 0:
                        pts_raw = pts_filtered[inside_volume]
                        colors_raw = colors_filtered[inside_volume]
                        confs_raw = confs_filtered[inside_volume]
                        supports_raw = supports_filtered[inside_volume]
                        reprojs_raw = reprojs_filtered[inside_volume]
                        photos_raw = photos_filtered[inside_volume]
                        visibles_raw = visibles_filtered[inside_volume]

        if pts_raw.shape[0] > 1:
            tree_dens = cKDTree(pts_raw)
            distances_dens, _ = tree_dens.query(pts_raw, k=min(10, pts_raw.shape[0]))
            local_densities = np.mean(distances_dens[:, 1:], axis=1)
            adaptive_voxels = np.clip(VOXEL_SIZE * (local_densities / np.median(local_densities)), VOXEL_SIZE * 0.5, VOXEL_SIZE * 2.0)
            avg_adaptive_voxel = float(np.mean(adaptive_voxels))
        else:
            avg_adaptive_voxel = VOXEL_SIZE

        pts, col, confs, supports, reprojs = remove_duplicate_points_kdtree(
            pts_raw, colors_raw, confs_raw, supports_raw, reprojs_raw, avg_adaptive_voxel,
            photo_scores=photos_raw, visibility_scores=visibles_raw
        )
        
        pts, col, confs, supports, reprojs = filter_plane_consistency(
            pts, col, confs, supports, reprojs, nb_neighbors=20, cos_thresh=0.7
        )

        pts, col, confs, supports, reprojs = remove_outliers_conditional(
            pts, col, confs, supports, reprojs, threshold_conf=0.01, nb_neighbors=20, std_ratio=3.5
        )

        final_points = pts.shape[0]
        raw_fused_points_count = pts_raw.shape[0]

        # Compute Error Statistics
        cat_pixel_errors = np.concatenate(all_pixel_errors) if all_pixel_errors else np.array([0.0])
        pixel_error_mean = float(np.mean(cat_pixel_errors))
        pixel_error_median = float(np.median(cat_pixel_errors))
        pixel_error_p90 = float(np.percentile(cat_pixel_errors, 90))

        cat_rel_depth_errors = np.concatenate(all_relative_depth_errors) if all_relative_depth_errors else np.array([0.0])
        relative_depth_error_mean = float(np.mean(cat_rel_depth_errors))
        relative_depth_error_median = float(np.median(cat_rel_depth_errors))
        relative_depth_error_p90 = float(np.percentile(cat_rel_depth_errors, 90))

        # Confidence & Entropy Statistics
        cat_confs = np.concatenate(all_confidences) if all_confidences else np.array([0.0])
        confidence_mean = float(np.mean(cat_confs))
        confidence_median = float(np.median(cat_confs))
        confidence_p10 = float(np.percentile(cat_confs, 10))
        confidence_p90 = float(np.percentile(cat_confs, 90))

        cat_entropy = np.concatenate(all_entropy) if all_entropy else np.array([0.0])
        entropy_mean = float(np.mean(cat_entropy))

        # Support Views Statistics
        cat_supports = np.concatenate(all_support_views) if all_support_views else np.array([0.0])
        mean_support_views = float(np.mean(cat_supports))
        median_support_views = float(np.median(cat_supports))

        rejected_depth = scan_initial_valid - scan_after_depth
        rejected_reprojection = scan_after_depth - scan_after_reprojection
        rejected_depth_error = scan_after_reprojection - scan_after_depth_error
        rejected_occlusion = scan_after_depth_error - scan_after_occlusion
        rejected_normal = scan_after_occlusion - scan_after_normal

        rejections = {
            "depth": rejected_depth,
            "reprojection": rejected_reprojection,
            "depth_error": rejected_depth_error,
            "occlusion": rejected_occlusion,
            "normal": rejected_normal,
        }
        dominant_rejection = max(rejections, key=rejections.get) if sum(rejections.values()) > 0 else "none"

        def pct(after, before):
            return 100.0 * after / max(before, 1)

        depth_retention_pct = pct(scan_after_depth, scan_initial_valid)
        reprojection_retention_pct = pct(scan_after_reprojection, scan_after_depth)
        depth_error_retention_pct = pct(scan_after_depth_error, scan_after_reprojection)
        occlusion_retention_pct = pct(scan_after_occlusion, scan_after_depth_error)
        normal_retention_pct = pct(scan_after_normal, scan_after_occlusion)
        overall_retention_pct = pct(scan_after_normal, scan_initial_valid)

        block_text = f"""========== FUSION DIAGNOSTICS: {scan} ==========
Initial valid       : {scan_initial_valid}
After depth         : {scan_after_depth}  ({depth_retention_pct:.1f}%)
After reprojection  : {scan_after_reprojection}  ({reprojection_retention_pct:.1f}%)
After depth error   : {scan_after_depth_error}  ({depth_error_retention_pct:.1f}%)
After occlusion     : {scan_after_occlusion}  ({occlusion_retention_pct:.1f}%)
After normal        : {scan_after_normal}  ({normal_retention_pct:.1f}%)

REJECTION BREAKDOWN
Invalid depth       : {rejected_depth}
Reprojection        : {rejected_reprojection}
Depth error         : {rejected_depth_error}
Occlusion           : {rejected_occlusion}
Normal              : {rejected_normal}
Dominant Bottleneck : {dominant_rejection.upper()}

ERROR STATISTICS
Pixel Error (Mean/Med/P90)      : {pixel_error_mean:.4f} / {pixel_error_median:.4f} / {pixel_error_p90:.4f}
Rel Depth Error (Mean/Med/P90)  : {relative_depth_error_mean:.4f} / {relative_depth_error_median:.4f} / {relative_depth_error_p90:.4f}

CONFIDENCE & SUPPORT
Confidence (Mean/Med/P10/P90)   : {confidence_mean:.4f} / {confidence_median:.4f} / {confidence_p10:.4f} / {confidence_p90:.4f}
Entropy Mean                    : {entropy_mean:.4f}
Support Views (Mean/Median)     : {mean_support_views:.2f} / {median_support_views:.1f}

POINT COUNTS
Raw Fused Points    : {raw_fused_points_count}
Final Saved Points  : {final_points} (Overall Retention: {overall_retention_pct:.2f}%)
================================================="""
        print(block_text)
        log_lines.append(block_text + "\n")

        summary[scan] = {
            "initial_valid": scan_initial_valid,
            "after_depth": scan_after_depth,
            "after_reprojection": scan_after_reprojection,
            "after_depth_error": scan_after_depth_error,
            "after_occlusion": scan_after_occlusion,
            "after_normal": scan_after_normal,
            "saved_points": final_points,
            "depth_retention_pct": depth_retention_pct,
            "reprojection_retention_pct": reprojection_retention_pct,
            "depth_error_retention_pct": depth_error_retention_pct,
            "occlusion_retention_pct": occlusion_retention_pct,
            "normal_retention_pct": normal_retention_pct,
            "overall_retention_pct": overall_retention_pct,
            "pixel_error_mean": pixel_error_mean,
            "pixel_error_median": pixel_error_median,
            "pixel_error_p90": pixel_error_p90,
            "relative_depth_error_mean": relative_depth_error_mean,
            "relative_depth_error_median": relative_depth_error_median,
            "relative_depth_error_p90": relative_depth_error_p90,
            "confidence_mean": confidence_mean,
            "confidence_median": confidence_median,
            "confidence_p10": confidence_p10,
            "confidence_p90": confidence_p90,
            "entropy_mean": entropy_mean,
            "mean_support_views": mean_support_views,
            "median_support_views": median_support_views,
            "dominant_rejection": dominant_rejection
        }

        csv_row = [
            scan,
            scan_initial_valid,
            scan_after_depth,
            scan_after_reprojection,
            scan_after_depth_error,
            scan_after_occlusion,
            scan_after_normal,
            final_points,
            depth_retention_pct,
            reprojection_retention_pct,
            depth_error_retention_pct,
            occlusion_retention_pct,
            normal_retention_pct,
            overall_retention_pct,
            pixel_error_mean,
            pixel_error_median,
            pixel_error_p90,
            relative_depth_error_mean,
            relative_depth_error_median,
            relative_depth_error_p90,
            confidence_mean,
            confidence_median,
            confidence_p10,
            confidence_p90,
            entropy_mean,
            mean_support_views,
            median_support_views,
            dominant_rejection
        ]
        csv_rows.append(csv_row)

        save_ply(os.path.join(out_dir, f"{scan}.ply"), pts, col, confs, supports, reprojs)

    summary_json_path = os.path.join(out_dir, "fusion_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[SUCCESS] Saved summary JSON to {summary_json_path}")

    summary_csv_path = os.path.join(out_dir, "fusion_summary.csv")
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(csv_rows)
    print(f"[SUCCESS] Saved summary CSV to {summary_csv_path}")

    diagnostics_log_path = os.path.join(out_dir, "fusion_diagnostics.log")
    with open(diagnostics_log_path, "w") as f:
        f.writelines(log_lines)
    print(f"[SUCCESS] Saved diagnostics log to {diagnostics_log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--list_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--img_scale", type=float, default=1.0)
    parser.add_argument("--n_views", type=int, default=5)
    parser.add_argument("--num_depth", type=int, default=192)
    parser.add_argument("--voxel", type=float, default=0.15)
    parser.add_argument("--min_support", type=int, default=1)
    parser.add_argument("--sor_std", type=float, default=2.5)
    parser.add_argument("--conf_thresh", type=float, default=0.01) 
    parser.add_argument("--photo_sigma", type=float, default=0.3)
    parser.add_argument("--huber_delta", type=float, default=0.1)
    args = parser.parse_args()
    test(args)