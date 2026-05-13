# -*- coding: utf-8 -*-

import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from PIL import Image
import re
import glob


# ===============================
# PFM Loader
# ===============================
def read_pfm(path):
    with open(path, 'rb') as file:
        header = file.readline().decode('latin-1').rstrip()
        color = True if header == 'PF' else False

        dim_line = file.readline().decode('latin-1').strip()
        dims = re.findall(r'\d+', dim_line)

        if len(dims) != 2:
            raise ValueError(f"Malformed PFM header: {path}")

        width, height = map(int, dims)

        scale = float(file.readline().decode('latin-1').strip())
        endian = '<' if scale < 0 else '>'

        data = np.fromfile(file, endian + 'f')
        shape = (height, width, 3) if color else (height, width)

        return np.flipud(np.reshape(data, shape)), abs(scale)


# ===============================
# Camera Loader
# ===============================
def load_cam(file, interval_scale=1.06):
    with open(file) as f:
        words = f.read().split()

    extrinsic = np.array(words[1:17], dtype=np.float32).reshape((4, 4))
    intrinsic = np.array(words[18:27], dtype=np.float32).reshape((3, 3))

    depth_min = float(words[27])
    depth_interval = float(words[28]) * interval_scale

    return intrinsic, extrinsic, depth_min, depth_interval


# ===============================
# DTU Dataset
# ===============================
class DTUDataset(Dataset):
    def __init__(self, root_dir, list_file,
                 mode='train', n_views=3, img_scale=0.5):

        self.root_dir = root_dir
        self.n_views = n_views
        self.img_scale = img_scale

        with open(list_file) as f:
            scans = [line.strip() for line in f.readlines() if line.strip()]

        pair_file = os.path.join(root_dir, 'Cameras', 'pair.txt')

        self.metas = []

        with open(pair_file) as f:
            num_viewpoint = int(f.readline())

            for _ in range(num_viewpoint):
                ref_view = int(f.readline().strip())
                src_views = list(map(int, f.readline().strip().split()[1::2]))

                for scan in scans:
                    self.metas.append((
                        scan,
                        ref_view,
                        src_views[:self.n_views - 1]
                    ))

        print(f"[INFO] {mode} samples: {len(self.metas)}")

    def __len__(self):
        return len(self.metas)

    # ===============================
    # Image Loader
    # ===============================
    def read_img(self, filename):
        if not os.path.exists(filename):
            fallback = glob.glob(os.path.join(os.path.dirname(filename), "*.png"))
            if fallback:
                filename = fallback[0]
            else:
                raise FileNotFoundError(filename)

        img = Image.open(filename).convert("RGB")

        w, h = img.size
        img = img.resize(
            (int(w * self.img_scale), int(h * self.img_scale)),
            Image.BILINEAR
        )

        return np.array(img, dtype=np.float32) / 255.0

    # ===============================
    # Depth Loader (FIXED)
    # ===============================
    def load_depth(self, path, H, W):
        if not os.path.exists(path):
            return torch.zeros((1, H, W)), torch.zeros((1, H, W))

        try:
            depth, _ = read_pfm(path)
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)

            depth = torch.from_numpy(depth).float().unsqueeze(0)

            # ===============================
            # FIX 1: Valid mask
            # ===============================
            mask = (depth > 0).float()

            return depth, mask

        except:
            return torch.zeros((1, H, W)), torch.zeros((1, H, W))

    # ===============================
    # MAIN
    # ===============================
    def __getitem__(self, idx):

        scan, ref_view, src_views = self.metas[idx]
        view_ids = [ref_view] + src_views

        imgs, intrinsics, extrinsics = [], [], []
        depths, masks = [], []

        depth_values = None

        for i, vid in enumerate(view_ids):

            img_path = os.path.join(self.root_dir, "Rectified", scan,
                                    f"rect_{vid+1:03d}_3_r5000.png")

            cam_path = os.path.join(self.root_dir, "Cameras",
                                    f"{vid:08d}_cam.txt")

            depth_path = os.path.join(self.root_dir, "Depths", scan,
                                      f"depth_map_{vid:04d}.pfm")

            K, E, d_min, d_int = load_cam(cam_path)

            K[:2] *= self.img_scale

            img = self.read_img(img_path)
            H, W = img.shape[:2]

            # ===============================
            # FIX 2: Depth sampling + normalization
            # ===============================
            if i == 0:
                d_max = d_min + d_int * 96

                depth_values = 1.0 / torch.linspace(
                    1.0 / d_max,
                    1.0 / d_min,
                    96
                )

                # Normalize to [0,1]
                depth_values = (depth_values - d_min) / (d_max - d_min + 1e-6)

            depth, mask = self.load_depth(depth_path, H, W)

            # ===============================
            # FIX 3: Normalize GT depth
            # ===============================
            depth = (depth - d_min) / (d_max - d_min + 1e-6)
            depth = depth.clamp(0.0, 1.0)

            imgs.append(torch.from_numpy(img).permute(2, 0, 1))
            intrinsics.append(torch.from_numpy(K).float())
            extrinsics.append(torch.from_numpy(E).float())

            depths.append(depth)
            masks.append(mask)

        imgs = torch.stack(imgs)

        return {
            "imgs": imgs,
            "ref_img": imgs[0],
            "src_imgs": imgs[1:],

            "intrinsics": torch.stack(intrinsics),
            "extrinsics": torch.stack(extrinsics),

            "depth_values": depth_values,
            "geo_priors": torch.stack(depths),

            # ?? NEW (use this in loss)
            "mask": masks[0]   # reference mask
        }