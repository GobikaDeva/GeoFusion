# -*- coding: utf-8 -*-

import os
import glob
import random
import re

import cv2
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset


# =====================================================
# PFM Loader
# =====================================================
def read_pfm(path):

    with open(path, "rb") as file:

        header = file.readline().decode("latin-1").rstrip()

        color = header == "PF"

        dim_line = file.readline().decode("latin-1").strip()

        dims = re.findall(r"\d+", dim_line)

        if len(dims) != 2:

            raise ValueError(
                f"Malformed PFM header: {path}"
            )

        width, height = map(int, dims)

        scale = float(
            file.readline()
            .decode("latin-1")
            .strip()
        )

        endian = "<" if scale < 0 else ">"

        data = np.fromfile(
            file,
            endian + "f"
        )

        shape = (
            (height, width, 3)
            if color
            else (height, width)
        )

        data = np.reshape(data, shape)

        data = np.flipud(data)

        return data, abs(scale)


# =====================================================
# Camera Loader
# =====================================================
def load_cam(
    file,
    interval_scale=1.06
):

    with open(file) as f:

        words = f.read().split()

    extrinsic = np.array(
        words[1:17],
        dtype=np.float32
    ).reshape((4, 4))

    intrinsic = np.array(
        words[18:27],
        dtype=np.float32
    ).reshape((3, 3))

    depth_min = float(words[27])

    depth_interval = (
        float(words[28]) * interval_scale
    )

    return (
        intrinsic,
        extrinsic,
        depth_min,
        depth_interval
    )


# =====================================================
# Dataset
# =====================================================
class DTUDataset(Dataset):

    def __init__(
        self,
        root_dir,
        list_file,
        mode="train",
        n_views=5,
        img_scale=0.5,
        seed=42
    ):

        self.root_dir = root_dir

        self.mode = mode

        self.n_views = n_views

        self.img_scale = img_scale

        self.seed = seed

        # -------------------------------------------------
        # Deterministic behavior
        # -------------------------------------------------
        torch.manual_seed(seed)

        np.random.seed(seed)

        random.seed(seed)

        with open(list_file) as f:

            scans = [

                line.strip()

                for line in f.readlines()

                if line.strip()

            ]

        pair_file = os.path.join(

            root_dir,
            "Cameras",
            "pair.txt"

        )

        self.metas = []

        with open(pair_file) as f:

            num_viewpoint = int(
                f.readline()
            )

            for _ in range(num_viewpoint):

                ref_view = int(
                    f.readline().strip()
                )

                src_views = list(

                    map(

                        int,

                        f.readline()
                        .strip()
                        .split()[1::2]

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

        print(
            f"[INFO] {mode} samples: "
            f"{len(self.metas)}"
        )

    # =====================================================
    # Length
    # =====================================================
    def __len__(self):

        return len(self.metas)

    # =====================================================
    # Image Loader
    # =====================================================
    def read_img(self, filename):

        if not os.path.exists(filename):

            fallback = glob.glob(

                os.path.join(
                    os.path.dirname(filename),
                    "*.png"
                )

            )

            if len(fallback) > 0:

                filename = fallback[0]

            else:

                raise FileNotFoundError(
                    filename
                )

        img = Image.open(
            filename
        ).convert("RGB")

        w, h = img.size

        img = img.resize(

            (
                int(w * self.img_scale),
                int(h * self.img_scale)
            ),

            Image.BILINEAR

        )

        img = np.array(img).astype(
            np.float32
        ) / 255.0

        return img

    # =====================================================
    # Depth Loader
    # =====================================================
    def load_depth(
        self,
        path,
        H,
        W
    ):

        if not os.path.exists(path):

            depth = torch.zeros(
                (1, H, W),
                dtype=torch.float32
            )

            mask = torch.zeros(
                (1, H, W),
                dtype=torch.float32
            )

            return depth, mask

        try:

            depth, _ = read_pfm(path)

            depth = cv2.resize(

                depth,
                (W, H),

                interpolation=cv2.INTER_NEAREST

            )

            depth = torch.from_numpy(
                depth
            ).float().unsqueeze(0)

            # ---------------------------------------------
            # Sanitize
            # ---------------------------------------------
            depth = torch.nan_to_num(

                depth,

                nan=0.0,
                posinf=0.0,
                neginf=0.0

            )

            # ---------------------------------------------
            # Valid Mask
            # ---------------------------------------------
            mask = (

                torch.isfinite(depth)
                &
                (depth > 1e-3)

            ).float()

            return depth, mask

        except Exception as e:

            print(
                f"[WARN] Depth load failed: {path}"
            )

            print(str(e))

            depth = torch.zeros(
                (1, H, W),
                dtype=torch.float32
            )

            mask = torch.zeros(
                (1, H, W),
                dtype=torch.float32
            )

            return depth, mask

    # =====================================================
    # Main
    # =====================================================
    def __getitem__(self, idx):

        scan, ref_view, src_views = (
            self.metas[idx]
        )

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

        # -------------------------------------------------
        # Iterate Views
        # -------------------------------------------------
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

            (
                K,
                E,
                d_min,
                d_int

            ) = load_cam(cam_path)

            # ---------------------------------------------
            # Scale Intrinsics
            # ---------------------------------------------
            K[:2] *= self.img_scale

            img = self.read_img(
                img_path
            )

            H, W = img.shape[:2]

            # ---------------------------------------------
            # Reference Depth Hypotheses
            # ---------------------------------------------
            if i == 0:

                ref_d_min = d_min

                ref_d_max = (
                    d_min +
                    d_int * 95
                )

                depth_values = torch.linspace(

                    ref_d_min,
                    ref_d_max,
                    96

                ).float()

            # ---------------------------------------------
            # Dense Depth
            # ---------------------------------------------
            depth, mask = self.load_depth(

                depth_path,
                H,
                W

            )

            # ---------------------------------------------
            # SAFE DEBUG
            # ---------------------------------------------
            if i == 0 and self.mode != "train":

                print(
                    "[DEPTH DEBUG]",
                    depth.min().item(),
                    depth.max().item()
                )

            # ---------------------------------------------
            # Sparse Prior
            # ---------------------------------------------
            sparsity = 0.05

            random_drop_mask = (

                torch.rand_like(depth)
                < sparsity

            ).float()

            sparse_valid_mask = (
                mask * random_drop_mask
            )

            sparse_depth = (
                depth * sparse_valid_mask
            )

            prior = sparse_depth

            prior = torch.nan_to_num(

                prior,

                nan=0.0,
                posinf=0.0,
                neginf=0.0

            )

            # ---------------------------------------------
            # Validation GT
            # ---------------------------------------------
            if i == 0:

                gt_depth = depth.clone()

                gt_mask = mask.clone()

            # ---------------------------------------------
            # Append
            # ---------------------------------------------
            imgs.append(

                torch.from_numpy(img)
                .permute(2, 0, 1)
                .float()

            )

            intrinsics.append(

                torch.from_numpy(K)
                .float()

            )

            extrinsics.append(

                torch.from_numpy(E)
                .float()

            )

            priors.append(prior)

        # =================================================
        # Stack
        # =================================================
        imgs = torch.stack(imgs)

        priors = torch.stack(priors)

        intrinsics = torch.stack(
            intrinsics
        )

        extrinsics = torch.stack(
            extrinsics
        )

        # =================================================
        # Final Sanitize
        # =================================================
        imgs = torch.nan_to_num(
            imgs
        )

        priors = torch.nan_to_num(
            priors
        )

        # =================================================
        # Outputs
        # =================================================
        outputs = {

            "imgs":
                imgs,

            "ref_img":
                imgs[0],

            "src_imgs":
                imgs[1:],

            "geo_priors":
                priors,

            "intrinsics":
                intrinsics,

            "extrinsics":
                extrinsics,

            "depth_values":
                depth_values
        }

        # =================================================
        # Validation Outputs
        # =================================================
        if self.mode != "train":

            confidence = (
                gt_mask * 0.8
            )

            outputs.update({

                "gt_depth":
                    gt_depth,

                "gt_mask":
                    gt_mask,

                "mask":
                    gt_mask,

                "confidence":
                    confidence

            })

        return outputs