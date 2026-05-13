# -*- coding: utf-8 -*-
# GeoFusionNet DTU Fusion - PHASE 1 STABLE BASELINE (VISUALIZATION READY)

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
# VOXEL (safe)
# -----------------------------
def voxel_downsample(points, colors, voxel_size):
    if voxel_size <= 0 or len(points) == 0:
        return points, colors

    coords = np.floor(points / voxel_size)
    _, idx = np.unique(coords, axis=0, return_index=True)

    return points[idx], colors[idx]


# -----------------------------
# SAVE PLY (safe)
# -----------------------------
def save_ply(filename, points, colors):

    if len(points) == 0:
        print("[WARN] Empty point cloud skipped:", filename)
        return

    if colors.dtype != np.uint8:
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


# -----------------------------
# MAIN
# -----------------------------
def test(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[SYSTEM]", device)

    model = GeoFusionNet().to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    scans = read_scan_list(args.list_file)
    pair_file = os.path.join(args.data_path, "Cameras/pair.txt")
    pairs = load_pairs(pair_file)

    out_dir = "outputs/baseline"
    os.makedirs(out_dir, exist_ok=True)

    for scan in scans:

        print("\nProcessing:", scan)

        folder = scan if scan.endswith("_train") else scan + "_train"

        img_dir = os.path.join(args.data_path, "Rectified", folder)
        depth_dir = os.path.join(args.data_path, "Depths", folder)
        cam_dir = os.path.join(args.data_path, "Cameras")

        imgs = find_images(img_dir)

        if not imgs:
            print("[WARN] No images found:", scan)
            continue

        all_pts, all_col = [], []

        with torch.no_grad():

            for ref in tqdm(pairs):

                ids = [ref] + pairs[ref][:args.n_views - 1]

                im, pr, Klist, Elist = [], [], [], []

                K_ref, E_ref = None, None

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

                    if vid == ref:
                        K_ref, E_ref = K, E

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

                d = out["depth"].squeeze().cpu().numpy()
                c = out["confidence"].squeeze().cpu().numpy()

                mask = (c > args.conf) & (d > 1e-6)

                if np.sum(mask) < 100:
                    mask = d > 1e-6

                d[~mask] = 0

                pts, valid = depth_to_world(d, K_ref, E_ref)

                if len(pts) == 0:
                    continue

                img_np = im[0].permute(1, 2, 0).numpy()
                cols = img_np.reshape(-1, 3)[valid]

                all_pts.append(pts)
                all_col.append(cols)

        if not all_pts:
            print("[WARN] No points generated:", scan)
            continue

        pts = np.concatenate(all_pts)
        col = np.concatenate(all_col)

        pts, col = voxel_downsample(pts, col, args.voxel)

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
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--voxel", type=float, default=0.0)

    args = parser.parse_args()

    test(args)