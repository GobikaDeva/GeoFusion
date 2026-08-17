# -*- coding: utf-8 -*-

import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from PIL import Image
import re
import glob


# =====================================================
# PFM Loader
# =====================================================
def read_pfm(path):
    with open(path, 'rb') as file:
        header = file.readline().decode('latin-1').rstrip()
        color = header == 'PF'

        dim_line = file.readline().decode('latin-1').strip()
        dims = re.findall(r'\d+', dim_line)

        if len(dims) != 2:
            raise ValueError(f"Malformed PFM header: {path}")

        width, height = map(int, dims)

        scale = float(file.readline().decode('latin-1').strip())
        endian = '<' if scale < 0 else '>'

        data = np.fromfile(file, endian + 'f')
        shape = (height, width, 3) if color else (height, width)

        data = np.reshape(data, shape)
        data = np.flipud(data)

        return data, abs(scale)


# =====================================================
# Camera Loader
# =====================================================
def load_cam(file, interval_scale=1.06):
    with open(file) as f:
        words = f.read().split()

    extrinsic = np.array(words[1:17], dtype=np.float32).reshape((4, 4))
    intrinsic = np.array(words[18:27], dtype=np.float32).reshape((3, 3))

    depth_min = float(words[27])
    depth_interval = float(words[28]) * interval_scale

    return intrinsic, extrinsic, depth_min, depth_interval


# =====================================================
# Dataset
# =====================================================
class DTUDataset(Dataset):
    def __init__(
        self,
        root_dir,
        list_file,
        mode='train',
        n_views=5,
        img_scale=0.5
    ):

        self.root_dir = root_dir
        self.mode = mode
        self.n_views = n_views
        self.img_scale = img_scale

        with open(list_file) as f:
            scans = [line.strip() for line in f.readlines() if line.strip()]

        pair_file = os.path.join(root_dir, "Cameras", "pair.txt")

        self.metas = []

        with open(pair_file) as f:
            num_viewpoint = int(f.readline())

            for _ in range(num_viewpoint):

                ref_view = int(f.readline().strip())

                src_views = list(
                    map(
                        int,
                        f.readline().strip().split()[1::2]
                    )
                )

                for scan in scans:
                    self.metas.append(
                        (
                            scan,
                            ref_view,
                            src_views[:self.n_views - 1]
                        )
                    )

        print(f"[INFO] {mode} samples: {len(self.metas)}")

    def __len__(self):
        return len(self.metas)

    # =====================================================
    # RGB Loader
    # =====================================================
    def read_img(self, filename):

        if not os.path.exists(filename):
            fallback = glob.glob(
                os.path.join(
                    os.path.dirname(filename),
                    "*.png"
                )
            )

            if fallback:
                filename = fallback[0]
            else:
                raise FileNotFoundError(filename)

        img = Image.open(filename).convert("RGB")

        w, h = img.size

        img = img.resize(
            (
                int(w * self.img_scale),
                int(h * self.img_scale)
            ),
            Image.BILINEAR
        )

        img = np.array(img).astype(np.float32) / 255.0

        return img

    # =====================================================
    # Depth Loader
    # =====================================================
    def load_depth(self, path, H, W):

        if not os.path.exists(path):
            depth = torch.zeros((1, H, W), dtype=torch.float32)
            mask = torch.zeros((1, H, W), dtype=torch.float32)
            return depth, mask

        try:
            depth, _ = read_pfm(path)

            depth = cv2.resize(
                depth,
                (W, H),
                interpolation=cv2.INTER_NEAREST
            )

            depth = torch.from_numpy(depth).float().unsqueeze(0)

            mask = (depth > 0).float()

            return depth, mask

        except Exception:
            depth = torch.zeros((1, H, W), dtype=torch.float32)
            mask = torch.zeros((1, H, W), dtype=torch.float32)
            return depth, mask

    # =====================================================
    # Main
    # =====================================================
    def __getitem__(self, idx):

        scan, ref_view, src_views = self.metas[idx]

        view_ids = [ref_view] + src_views

        imgs = []
        intrinsics = []
        extrinsics = []
        priors = []

        gt_depth = None
        gt_mask = None
        depth_values = None

        ref_d_min = None
        ref_d_max = None

        for i, vid in enumerate(view_ids):

            img_path = os.path.join(
                self.root_dir,
                "Rectified",
                scan,
                f"rect_{vid+1:03d}_3_r5000.png"
            )

            cam_path = os.path.join(
                self.root_dir,
                "Cameras",
                f"{vid:08d}_cam.txt"
            )

            depth_path = os.path.join(
                self.root_dir,
                "Depths",
                scan,
                f"depth_map_{vid:04d}.pfm"
            )

            K, E, d_min, d_int = load_cam(cam_path)

            # Scale intrinsics
            K[:2] *= self.img_scale

            img = self.read_img(img_path)
            H, W = img.shape[:2]

            # -----------------------------------------
            # Reference view defines depth hypothesis
            # -----------------------------------------
            if i == 0:

                ref_d_min = d_min
                ref_d_max = d_min + d_int * 192

                depth_values = torch.linspace(
                    ref_d_min,
                    ref_d_max,
                    96
                ).float()

            depth, mask = self.load_depth(depth_path, H, W)

            # -----------------------------------------
            # SIMULATE 5% SPARSE SENSOR PRIOR (As claimed in Paper)
            # Prevents data leakage / Identity Mapping
            # -----------------------------------------
            sparsity = 0.05
            random_drop_mask = (torch.rand_like(depth) < sparsity).float()
            
            # Combine it with the actual valid object mask
            sparse_valid_mask = mask * random_drop_mask
            
            # Create the sparse depth map (zeros everywhere except the 5% points)
            sparse_depth = depth * sparse_valid_mask

            # -----------------------------------------
            # Prior normalization using reference range
            # -----------------------------------------
            prior = (sparse_depth - ref_d_min) / (
                ref_d_max - ref_d_min + 1e-6
            )

            # Ensure the empty spaces remain exactly 0.0 after normalization
            prior = prior * sparse_valid_mask
            prior = prior.clamp(0.0, 1.0)

            # -----------------------------------------
            # Reference GT only (MUST REMAIN DENSE FOR LOSS)
            # -----------------------------------------
            if i == 0:
                gt_depth = depth.clone()
                gt_mask = mask.clone()

            imgs.append(
                torch.from_numpy(img).permute(2, 0, 1).float()
            )

            intrinsics.append(
                torch.from_numpy(K).float()
            )

            extrinsics.append(
                torch.from_numpy(E).float()
            )

            priors.append(prior)

        imgs = torch.stack(imgs)
        priors = torch.stack(priors)

        confidence = gt_mask * 0.8

        return {

            # -----------------------------------------
            # Inputs
            # -----------------------------------------
            "imgs": imgs,
            "ref_img": imgs[0],
            "src_imgs": imgs[1:],

            # -----------------------------------------
            # Auxiliary priors (Sparse 5%)
            # -----------------------------------------
            "geo_priors": priors,

            # -----------------------------------------
            # Cameras
            # -----------------------------------------
            "intrinsics": torch.stack(intrinsics),
            "extrinsics": torch.stack(extrinsics),

            # -----------------------------------------
            # Depth hypothesis samples
            # -----------------------------------------
            "depth_values": depth_values,

            # -----------------------------------------
            # True supervision (Dense 100%)
            # -----------------------------------------
            "gt_depth": gt_depth,
            "gt_mask": gt_mask,
            "mask": gt_mask,

            # -----------------------------------------
            # Confidence
            # -----------------------------------------
            "confidence": confidence
        }
