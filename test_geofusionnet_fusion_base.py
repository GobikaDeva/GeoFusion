# -*- coding: utf-8 -*-
# GeoFusionNet DTU Fusion - BASELINE + GEOMETRIC CONSISTENCY (SAFE UPGRADE)

import os
import glob
import cv2
import torch
import argparse
import numpy as np
from tqdm import tqdm

from models.network import GeoFusionNet


# -----------------------------
# UTILS
# -----------------------------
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
        img = cv2.resize(img, None, fx=scale, fy=scale)

    img = img.astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


# -----------------------------
# PFM
# -----------------------------
def read_pfm(file):
    with open(file, "rb") as f:
        header = f.readline().decode().rstrip()
        color = header == "PF"

        dims = f.readline().decode()
        while dims.startswith("#"):
            dims = f.readline().decode()

        w, h = map(int, dims.split())
        scale = float(f.readline().decode().strip())
        endian = "<" if scale < 0 else ">"

        data = np.fromfile(f, endian + "f")
        shape = (h, w, 3) if color else (h, w)

        data = np.reshape(data, shape)
        data = np.flipud(data)

        return data.astype(np.float32)


def load_prior(path, scale):
    d = read_pfm(path)
    if d.ndim == 3:
        d = d[:, :, 0]

    if scale != 1.0:
        h, w = d.shape
        d = cv2.resize(d, (int(w * scale), int(h * scale)))

    return torch.from_numpy(d).unsqueeze(0)


# -----------------------------
# CAMERA
# -----------------------------
def load_camera(file):
    with open(file) as f:
        lines = f.readlines()

    E = np.array([[float(x) for x in lines[i].split()] for i in range(1, 5)], np.float32)
    K = np.array([[float(x) for x in lines[i].split()] for i in range(7, 10)], np.float32)

    vals = lines[11].split()
    d_min = float(vals[0])
    d_int = float(vals[1]) * 1.06

    return K, E, d_min, d_int


def scale_K(K, s):
    K = K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] *= s
    K[1, 2] *= s
    return K


# -----------------------------
# PAIRS
# -----------------------------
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


# -----------------------------
# BACKPROJECTION
# -----------------------------
def depth_to_world(depth, K, E):
    h, w = depth.shape
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

    xs, ys, zs = xs.reshape(-1), ys.reshape(-1), depth.reshape(-1)
    valid = zs > 1e-6

    xs, ys, zs = xs[valid], ys[valid], zs[valid]

    if len(zs) == 0:
        return np.zeros((0, 3)), valid

    pix = np.stack([xs, ys, np.ones_like(xs)])
    rays = np.linalg.inv(K) @ pix
    pts = rays * zs

    pts_h = np.vstack([pts, np.ones((1, pts.shape[1]))])
    world = np.linalg.inv(E) @ pts_h

    return world[:3].T, valid


# -----------------------------
# PROJECTION (for consistency)
# -----------------------------
def project(points, K, E):
    pts_h = np.hstack([points, np.ones((len(points), 1))])
    cam = (E @ pts_h.T)[:3]

    proj = K @ cam
    proj[:2] /= proj[2:3]

    return proj[:2].T, proj[2]


def check_consistency(pts, src_depth, K_src, E_src, thresh=2.0):
    xy, z = project(pts, K_src, E_src)

    h, w = src_depth.shape
    x = np.round(xy[:, 0]).astype(int)
    y = np.round(xy[:, 1]).astype(int)

    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)

    depth = np.zeros_like(z)
    depth[valid] = src_depth[y[valid], x[valid]]

    return (np.abs(depth - z) < thresh) & valid


# -----------------------------
# VOXEL (FIXED)
# -----------------------------
def voxel_downsample(points, colors, voxel_size):
    if voxel_size <= 0 or len(points) == 0:
        return points, colors

    print(f"[DEBUG] Voxel size: {voxel_size}")
    print(f"[DEBUG] Input points: {len(points)}")

    min_bound = points.min(axis=0)
    pts_shifted = points - min_bound

    coords = np.floor(pts_shifted / voxel_size).astype(np.int32)

    voxel_dict = {}
    for i, key in enumerate(map(tuple, coords)):
        voxel_dict.setdefault(key, []).append(i)

    pts, cols = [], []
    for idxs in voxel_dict.values():
        pts.append(points[idxs].mean(axis=0))
        cols.append(colors[idxs].mean(axis=0))

    pts = np.array(pts)
    cols = np.array(cols)

    print(f"[DEBUG] Output points: {len(pts)}")

    return pts, cols


# -----------------------------
# SAVE PLY
# -----------------------------
def save_ply(filename, points, colors):
    if len(points) == 0:
        print("[WARN] Empty cloud:", filename)
        return

    colors = (colors * 255).astype(np.uint8)

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")

        for p, c in zip(points, colors):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")

def check_visibility(pts, src_depth, K, E, tol=0.01):
    xy, z = project(pts, K, E)

    h, w = src_depth.shape
    x = np.round(xy[:, 0]).astype(int)
    y = np.round(xy[:, 1]).astype(int)

    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)

    depth = np.zeros_like(z)
    depth[valid] = src_depth[y[valid], x[valid]]

    # Visibility condition: point must not be behind surface
    visible = z <= depth + tol

    return visible & valid
# -----------------------------
# MAIN
# -----------------------------
def test(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[SYSTEM]", device)

    model = GeoFusionNet().to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    scans = read_scan_list(args.list_file)
    pairs = load_pairs(os.path.join(args.data_path, "Cameras/pair.txt"))

    out_dir = "outputs/final"
    os.makedirs(out_dir, exist_ok=True)

    for scan in scans:

        print("\nProcessing:", scan)

        folder = scan if scan.endswith("_train") else scan + "_train"

        img_dir = os.path.join(args.data_path, "Rectified", folder)
        depth_dir = os.path.join(args.data_path, "Depths", folder)
        cam_dir = os.path.join(args.data_path, "Cameras")

        imgs = find_images(img_dir)

        if not imgs:
            print("[WARN] No images:", scan)
            continue

        depth_maps, conf_maps, cams, imgs_np = {}, {}, {}, {}

        # -----------------------------
        # PASS 1: Predict depth
        # -----------------------------
        with torch.no_grad():
            for ref in tqdm(pairs):

                ids = [ref] + pairs[ref][:args.n_views - 1]

                im, pr, Klist, Elist = [], [], [], []

                for vid in ids:

                    cam = os.path.join(cam_dir, f"{vid:08d}_cam.txt")
                    pfm = os.path.join(depth_dir, f"depth_map_{vid:04d}.pfm")

                    if not os.path.exists(cam) or not os.path.exists(pfm):
                        continue

                    K, E, dmin, dint = load_camera(cam)
                    K = scale_K(K, args.img_scale)

                    if vid < len(imgs):
                        img = load_image(imgs[vid], args.img_scale)
                        if img is None:
                            continue
                        im.append(img)

                    pr.append(load_prior(pfm, args.img_scale))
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

                depth_maps[ref] = out["depth"].squeeze().cpu().numpy()
                conf_maps[ref] = out["confidence"].squeeze().cpu().numpy()
                cams[ref] = (Klist[0].numpy(), Elist[0].numpy())
                imgs_np[ref] = im[0].permute(1, 2, 0).numpy()

        # -----------------------------
        # PASS 2: Fusion
        # -----------------------------
        all_pts, all_col = [], []

        for ref in depth_maps:

            d = depth_maps[ref]
            c = conf_maps[ref]
            K_ref, E_ref = cams[ref]

            # DO NOT modify original depth
            mask = (d > 1e-6) & (c > args.conf)

            d_filtered = d.copy()
            d_filtered[~mask] = 0

            pts, valid = depth_to_world(d_filtered, K_ref, E_ref)

            if len(pts) == 0:
                continue

            support = np.zeros(len(pts))

            # -----------------------------
            # Multi-view consistency
            # -----------------------------
            for src in pairs[ref]:
                if src not in depth_maps:
                    continue

                valid_mask = check_consistency(
                    pts,
                    depth_maps[src],
                    cams[src][0],
                    cams[src][1]
                )

                support += valid_mask

            # -----------------------------
            # ?? Photometric + Geometric fusion
            # -----------------------------
            conf_flat = c.reshape(-1)[valid]

            conf_norm = (conf_flat - conf_flat.min()) / (conf_flat.max() - conf_flat.min() + 1e-6)
            support_norm = support / (np.max(support) + 1e-6)

            score = args.photo_weight * conf_norm + (1.0 - args.photo_weight) * support_norm

            keep = score > args.photo_thresh

            # SAFETY fallback
            if np.sum(keep) < 100:
                print("[DEBUG] fallback ? geometric only")
                keep = support >= args.min_support

            pts = pts[keep]
            cols = imgs_np[ref].reshape(-1, 3)[valid][keep]

            # -----------------------------
            # Visibility filtering
            # -----------------------------
            if len(pts) > 0:

                visibility_mask = np.zeros(len(pts), dtype=bool)

                for src in pairs[ref]:
                    if src not in depth_maps:
                        continue

                    xy, z = project(pts, cams[src][0], cams[src][1])

                    h, w = depth_maps[src].shape
                    x = np.round(xy[:, 0]).astype(int)
                    y = np.round(xy[:, 1]).astype(int)

                    valid_proj = (x >= 0) & (x < w) & (y >= 0) & (y < h)

                    depth_src = np.zeros_like(z)
                    depth_src[valid_proj] = depth_maps[src][y[valid_proj], x[valid_proj]]

                    vis = (z <= depth_src + args.vis_tol) & valid_proj

                    visibility_mask |= vis

                if np.sum(visibility_mask) < 100:
                    visibility_mask = np.ones(len(pts), dtype=bool)

                pts = pts[visibility_mask]
                cols = cols[visibility_mask]

            if len(pts) > 0:
                all_pts.append(pts)
                all_col.append(cols)

        # -----------------------------
        # FINAL MERGE
        # -----------------------------
        if len(all_pts) == 0:
            print("[WARN] No valid fused points:", scan)
            continue

        pts = np.concatenate(all_pts)
        col = np.concatenate(all_col)

        print("[DEBUG] Before voxel:", len(pts))

        pts, col = voxel_downsample(pts, col, args.voxel)

        print("[DEBUG] After voxel:", len(pts))

        save_ply(os.path.join(out_dir, f"{scan}.ply"), pts, col)

        print("Saved:", scan, "| Points:", len(pts))
# -----------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", required=True)
    parser.add_argument("--list_file", required=True)
    parser.add_argument("--checkpoint", required=True)

    parser.add_argument("--img_scale", type=float, default=1.0)
    parser.add_argument("--n_views", type=int, default=5)
    parser.add_argument("--num_depth", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.3)

    parser.add_argument("--voxel", type=float, default=1.0)

    # ?? NEW
    parser.add_argument("--min_support", type=int, default=2)
    parser.add_argument("--vis_tol", type=float, default=1.0)
    parser.add_argument("--photo_thresh", type=float, default=0.3)
    parser.add_argument("--photo_weight", type=float, default=0.6)

    args = parser.parse_args()

    test(args)