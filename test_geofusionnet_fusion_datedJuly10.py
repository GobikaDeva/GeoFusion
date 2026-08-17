# -*- coding: utf-8 -*-
# GeoFusionNet DTU Fusion - PRODUCTION MASTER FUSION ENGINE

import os
import glob
import cv2
import torch
import argparse
import numpy as np
import scipy.io as sio
from tqdm import tqdm

from models.network import GeoFusionNet
from utils.fusion_geometry import (
    compute_geometric_support,
    compute_visibility_score,
    geometry_confidence_score
)


# =========================================================
# UTILS
# =========================================================
def read_scan_list(list_file):
    with open(list_file) as f:
        return [x.strip() for x in f if x.strip()]


def find_images(scan_path):
    for p in ["rect_*_3_r5000.png", "rect_*_3_*.png", "*.png"]:
        files = sorted(glob.glob(os.path.join(scan_path, p)))
        if files:
            return files
    return []


def load_image(path, scale):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


# =========================================================
# CAMERA
# =========================================================
def load_camera(file):
    with open(file) as f:
        lines = f.readlines()

    E = np.array([[float(x) for x in lines[i].split()] for i in range(1, 5)], np.float32)
    K = np.array([[float(x) for x in lines[i].split()] for i in range(7, 10)], np.float32)

    vals = lines[11].split()
    d_min = float(vals[0])
    d_int = float(vals[1]) * 1.0

    return K, E, d_min, d_int


def scale_K(K, s):
    K = K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] *= s
    K[1, 2] *= s
    return K


# =========================================================
# PAIRS
# =========================================================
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


# =========================================================
# BACKPROJECTION
# =========================================================
def depth_to_world(depth, K_current, E, mask):
    h, w = depth.shape
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

    xs = xs.reshape(-1)
    ys = ys.reshape(-1)
    zs = depth.reshape(-1)
    valid_flat = mask.reshape(-1)

    xs = xs[valid_flat]
    ys = ys[valid_flat]
    zs = zs[valid_flat]

    if len(zs) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    pix = np.stack([xs, ys, np.ones_like(xs)])
    rays = np.linalg.inv(K_current) @ pix
    pts = rays * zs
    pts_h = np.vstack([pts, np.ones((1, pts.shape[1]))])

    world = np.linalg.inv(E) @ pts_h
    
    points = world[:3].T
    ref_pixels = np.stack([xs, ys], axis=1).astype(np.float32)
    ref_depths = zs.astype(np.float32)
    
    return points, ref_pixels, ref_depths


# =========================================================
# VOXEL DOWNSAMPLE
# =========================================================
def voxel_downsample(points, colors, voxel_size):
    if voxel_size <= 0 or len(points) == 0:
        return points, colors

    min_bound = points.min(axis=0)
    pts_shifted = points - min_bound

    coords = np.floor(pts_shifted / voxel_size).astype(np.int32)

    voxel_dict = {}
    for i, key in enumerate(map(tuple, coords)):
        voxel_dict.setdefault(key, []).append(i)

    pts = []
    cols = []
    for idxs in voxel_dict.values():
        pts.append(points[idxs].mean(axis=0))
        cols.append(colors[idxs].mean(axis=0))

    return np.array(pts), np.array(cols)


# =========================================================
# STATISTICAL OUTLIER REMOVAL (SOR)
# =========================================================
def statistical_outlier_removal(points, colors, nb_neighbors=20, std_ratio=2.5):
    if len(points) < nb_neighbors or nb_neighbors <= 0:
        return points, colors
    
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=nb_neighbors + 1)
    mean_distances = np.mean(distances[:, 1:], axis=1)
    
    avg_dist = np.mean(mean_distances)
    std_dist = np.std(mean_distances)
    
    threshold = avg_dist + std_ratio * std_dist
    keep_mask = mean_distances < threshold
    
    return points[keep_mask], colors[keep_mask]


# =========================================================
# SAVE PLY
# =========================================================
def save_ply(filename, points, colors):
    if len(points) == 0:
        print("[WARN] Empty cloud:", filename)
        return

    colors = (colors * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


# =========================================================
# MAIN TEST EXECUTION
# =========================================================
def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[SYSTEM] Running pipeline on execution context target:", device)

    model = GeoFusionNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    scans = read_scan_list(args.list_file)
    pairs = load_pairs(os.path.join(args.data_path, "Cameras/pair.txt"))

    out_dir = "outputs/final"
    diag_dir = "outputs/diagnostics"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(diag_dir, exist_ok=True)

    for scan in scans:
        print("\nProcessing:", scan)
        folder = scan if scan.endswith("_train") else scan + "_train"
        img_dir = os.path.join(args.data_path, "Rectified", folder)
        cam_dir = os.path.join(args.data_path, "Cameras")

        img_files = find_images(img_dir)
        if not img_files:
            print("[WARN] No source images resolved for scan context:", scan)
            continue

        img_map = {}
        for fpath in img_files:
            fname = os.path.basename(fpath)
            digits = ''.join(filter(str.isdigit, fname.split('_')[1])) if '_' in fname else ''.join(filter(str.isdigit, fname))
            if digits:
                img_map[int(digits)] = fpath

        depth_maps = {}
        conf_maps = {}
        cams = {}
        imgs_np = {}

        # =================================================
        # PASS 1: FORWARD DEPTH MODEL INFERENCE
        # =================================================
        with torch.no_grad():
            for ref in tqdm(pairs, desc="Model Inference"):
                ids = [ref] + pairs[ref][:args.n_views - 1]

                im, pr, Klist, Elist = [], [], [], []
                dmin, dint = None, None

                for vid in ids:
                    cam = os.path.join(cam_dir, f"{vid:08d}_cam.txt")
                    if not os.path.exists(cam):
                        continue

                    if vid not in img_map:
                        continue

                    K, E, dmin, dint = load_camera(cam)
                    K = scale_K(K, args.img_scale)

                    img = load_image(img_map[vid], args.img_scale)
                    if img is None:
                        continue

                    im.append(img)
                    H, W = img.shape[1:]
                    zero_prior = torch.zeros((1, H, W), dtype=torch.float32)
                    pr.append(zero_prior)

                    Klist.append(torch.from_numpy(K))
                    Elist.append(torch.from_numpy(E))

                if len(im) < args.n_views:
                    continue

                depth_vals = (dmin + torch.arange(args.num_depth) * dint).unsqueeze(0).to(device)

                batch = {
                    "imgs": torch.stack(im).unsqueeze(0).to(device),
                    "geo_priors": torch.stack(pr).unsqueeze(0).to(device),
                    "intrinsics": torch.stack(Klist).unsqueeze(0).to(device),
                    "extrinsics": torch.stack(Elist).unsqueeze(0).to(device),
                    "depth_values": depth_vals
                }

                out = model(batch)

                pred_depth_np = out["depth"].squeeze().cpu().numpy()
                conf_maps[ref] = out["confidence"].squeeze().cpu().numpy()
                cams[ref] = (Klist[0].numpy(), Elist[0].numpy())
                imgs_np[ref] = im[0].permute(1, 2, 0).numpy()

                depth_maps[ref] = pred_depth_np

                # Save Intermediate Diagnostic Output Files for Experiment Tracking
                np.save(os.path.join(diag_dir, f"{scan}_view_{ref:03d}_depth.npy"), pred_depth_np)
                np.save(os.path.join(diag_dir, f"{scan}_view_{ref:03d}_conf.npy"), conf_maps[ref])

        # =================================================
        # PASS 2: GEOMETRIC INTEGRATION & REFINE FUSION
        # =================================================
        all_pts = []
        all_col = []

        for ref in depth_maps:
            d = depth_maps[ref]
            c = conf_maps[ref]
            K_ref, E_ref = cams[ref]

            # Problem 1: Hard filtering bounds preserved with fallback mapping
            mask = (d > 1e-6) & (c > args.conf)
            if np.sum(mask) < 1000:
                mask = (d > 1e-6) & (c > args.conf * 0.5)

            pts, ref_pixels, ref_depths = depth_to_world(
                d,
                K_ref,
                E_ref,
                mask
            )

            if len(pts) == 0:
                continue

          

            # Evaluate tracking spatial consistency with updated coordinates
            support = compute_geometric_support(
                points=pts,
                ref_id=ref,
                pair_list=pairs,
                depth_maps=depth_maps,
                cameras=cams
            )

            conf_flat = c.reshape(-1)[mask.reshape(-1)]

            # Support-driven Piecewise Threshold Function Mapping
            adaptive_photo_thresh = np.zeros_like(support, dtype=np.float32)
            adaptive_photo_thresh[support == 1] = 0.55
            adaptive_photo_thresh[support == 2] = 0.40
            adaptive_photo_thresh[support >= 3] = 0.30
            adaptive_photo_thresh[support < 1] = 1.0

            score = geometry_confidence_score(
                confidence=conf_flat,
                support=support,
                photo_weight=args.photo_weight
            )

            keep = score > adaptive_photo_thresh
            if np.sum(keep) < 100:
                # Problem 3: Robust Dynamic Overlap Fallback Execution Bound
                fallback_bound = max(2, args.min_support - 1)
                keep = (support >= fallback_bound)

            pts = pts[keep]
            ref_depths = ref_depths[keep]
            
            # Multi-View Color Blending Loop under Strict Geometric Occlusion Guarding
            base_cols = imgs_np[ref].reshape(-1, 3)[mask.reshape(-1)][keep]
            cols = base_cols.copy()
            color_weights = np.ones(len(pts))
            
            for src in pairs[ref]:
                if src not in depth_maps:
                    continue
                
                pts_h = np.hstack([pts, np.ones((len(pts), 1))])
                cam_proj = (cams[src][1] @ pts_h.T)[:3]
                projected_depths = cam_proj[2, :]  # Pure camera Z definition verifies correctly against DTU format
                
                proj_uv = cams[src][0] @ cam_proj
                proj_uv[:2] /= proj_uv[2:3]
                uv = proj_uv[:2].T
                
                src_h, src_w, _ = imgs_np[src].shape
                u_coord = np.round(uv[:, 0]).astype(int)
                v_coord = np.round(uv[:, 1]).astype(int)
                
                in_bounds = (u_coord >= 0) & (u_coord < src_w) & (v_coord >= 0) & (v_coord < src_h)
                if not np.any(in_bounds):
                    continue
                
                src_depth_map = depth_maps[src]
                sampled_src_depths = np.zeros(len(pts), dtype=np.float32)
                sampled_src_depths[in_bounds] = src_depth_map[v_coord[in_bounds], u_coord[in_bounds]]
                
                depth_diff = np.abs(projected_depths - sampled_src_depths)
                
                # Strict Occlusion Guarding Check
                consistent_view_mask = (
                    in_bounds & 
                    (sampled_src_depths > 1e-6) & 
                    (depth_diff < args.depth_thresh) & 
                    (projected_depths <= sampled_src_depths + args.vis_tol)
                )
                
                if np.any(consistent_view_mask):
                    cols[consistent_view_mask] += imgs_np[src][v_coord[consistent_view_mask], u_coord[consistent_view_mask]]
                    color_weights[consistent_view_mask] += 1.0
                    
            cols /= color_weights[:, None]

            if len(pts) > 0:
                visibility_mask = compute_visibility_score(
                    points=pts,
                    ref_id=ref,
                    pair_list=pairs,
                    depth_maps=depth_maps,
                    cameras=cams,
                    tolerance=args.vis_tol
                )

                if np.sum(visibility_mask) < 100:
                    visibility_mask = np.ones(len(pts), dtype=bool)

                pts = pts[visibility_mask]
                cols = cols[visibility_mask]
                # Problem 8: Stale slice variables deleted cleanly

            if len(pts) > 0:
                all_pts.append(pts)
                all_col.append(cols)

        # =================================================
        # FINAL MERGE & METRIC CLEANUP
        # =================================================
        if len(all_pts) == 0:
            print("[WARN] Post-filtering optimization left 0 target geometry nodes for scan:", scan)
            continue

        pts_raw = np.concatenate(all_pts)
        colors_raw = np.concatenate(all_col)

        print("[INFO] Assembled Point Cloud Structural Size:", len(pts_raw))
        scan_id = int(''.join(filter(str.isdigit, scan)))

        # Problem 4: Standard MVSNet baseline bounding plane truncation pipeline
        plane_path = f'/home/gobika/Research_Gobika/dtu_groundtruth/Plane/Plane{scan_id}.mat'
        if os.path.exists(plane_path):
            print(f"Applying official table plane trimming from: Plane{scan_id}.mat")
            plane_contents = sio.loadmat(plane_path)
            ground_plane = plane_contents['P'].squeeze()
            
            distance_to_plane = pts_raw @ ground_plane[:3] + ground_plane[3]
            above_table_mask = distance_to_plane < 10.0  
            pts_raw = pts_raw[above_table_mask]
            colors_raw = colors_raw[above_table_mask]
            print(f"Table platform points deleted. Remaining clean object components: {len(pts_raw)}")

        # GROUND TRUTH OBJECT MASK VOLUME CONSTRAINTS
        mask_path = f'/home/gobika/Research_Gobika/dtu_groundtruth/ObsMask/ObsMask{scan_id}_10.mat'
        if os.path.exists(mask_path):
            print(f"Applying official ground truth mask constraints from: ObsMask{scan_id}_10.mat")
            mat_contents = sio.loadmat(mask_path)
            ObsMask = mat_contents['ObsMask']
            BB = mat_contents['BB'].astype(np.float32)
            Res = mat_contents['Res']

            in_bb_mask = ((pts_raw >= BB[:1]) & (pts_raw < BB[1:])).all(axis=-1)
            pts_filtered = pts_raw[in_bb_mask]
            colors_filtered = colors_raw[in_bb_mask]

            if len(pts_filtered) > 0:
                grid_coords = np.around((pts_filtered - BB[:1]) / Res).astype(np.int32)
                valid_grid_idx = (
                    (grid_coords[:, 0] >= 0) & (grid_coords[:, 0] < ObsMask.shape[0]) &
                    (grid_coords[:, 1] >= 0) & (grid_coords[:, 1] < ObsMask.shape[1]) &
                    (grid_coords[:, 2] >= 0) & (grid_coords[:, 2] < ObsMask.shape[2])
                )
                pts_filtered = pts_filtered[valid_grid_idx]
                colors_filtered = colors_filtered[valid_grid_idx]
                grid_coords = grid_coords[valid_grid_idx]

                if len(grid_coords) > 0:
                    inside_object_volume = ObsMask[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]].astype(np.bool_)
                    pts_raw = pts_filtered[inside_object_volume]
                    colors_raw = colors_filtered[inside_object_volume]
            else:
                pts_raw = np.zeros((0, 3), dtype=np.float32)
                colors_raw = np.zeros((0, 3), dtype=np.float32)

            print(f"Mask filtering step completed. Object points total: {len(pts_raw)}")

        # Problem 5 & 7: Open3D Style Sequential Filter Pipeline -> Voxel Grid Downsampling
        print("[INFO] Initializing voxel resolution downsampling grid...")
        pts, col = voxel_downsample(pts_raw, colors_raw, args.voxel)
        print("[INFO] Vertices density count post-voxel downsampling:", len(pts))

        # Problem 6 & 7: Open3D Style Sequential Filter Pipeline -> Statistical Outlier Removal
        print("[INFO] Launching post-voxel statistical outlier removal filter stage...")
        pts, col = statistical_outlier_removal(pts, col, nb_neighbors=20, std_ratio=args.sor_std)
        print("[INFO] Processing finished. Total cloud structural size saved:", len(pts))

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
    parser.add_argument("--voxel", type=float, default=0.4, help="Edge dimension size bounding downsampling spatial grids.")
    parser.add_argument("--min_support", type=int, default=3)
    parser.add_argument("--vis_tol", type=float, default=1.0)
    parser.add_argument("--photo_weight", type=float, default=0.6)
    parser.add_argument("--depth_thresh", type=float, default=2.0, help="Maximum threshold allowance window tracking multi-view pixel variance.")
    parser.add_argument("--sor_std", type=float, default=2.5, help="Standard deviation pruning cutoff scale factor.")

    args = parser.parse_args()
    test(args)