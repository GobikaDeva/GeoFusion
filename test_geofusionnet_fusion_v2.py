# -*- coding: utf-8 -*-

"""
GeoFusionNet DTU Depth Fusion
Corrected production fusion implementation.

Major corrections:
1. Normals remain in WORLD coordinates after computation.
2. Normal orientation is made camera-facing consistently.
3. Source sampling is performed only for valid projections.
4. Source confidence/diagnostics use only valid observations.
5. Geometric consistency is evaluated once and reused for fusion.
6. Reprojection weighting is Gaussian rather than exp(-pixel_error).
7. Support count explicitly means SOURCE-VIEW support.
8. Image/depth/confidence resolution is aligned before fusion.
9. Intrinsics are scaled consistently with the actual prediction resolution.
10. Voxel merging is deterministic and order-independent.
11. SOR is optional.
12. ObsMask handling is validated.
13. Invalid/NaN/Inf values are aggressively filtered.
"""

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

from models.network import GeoFusionNet


# ============================================================================
# NUMERIC HELPERS
# ============================================================================

EPS = 1e-6


def safe_normalize(x, dim=-1):
    return F.normalize(x, dim=dim, eps=EPS)


def finite_mask_tensor(x):
    return torch.isfinite(x).all(dim=-1)


# ============================================================================
# IMAGE / CAMERA
# ============================================================================

def load_image(path, scale=1.0):
    img = cv2.imread(path, cv2.IMREAD_COLOR)

    if img is None:
        raise RuntimeError(f"Unable to read image: {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if scale != 1.0:
        img = cv2.resize(
            img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR,
        )

    img = img.astype(np.float32) / 255.0

    return torch.from_numpy(img).permute(2, 0, 1).contiguous()


def scale_K(K, sx, sy=None):
    if sy is None:
        sy = sx

    K = K.astype(np.float32).copy()

    K[0, 0] *= sx
    K[0, 2] *= sx

    K[1, 1] *= sy
    K[1, 2] *= sy

    return K


def load_camera(path):
    with open(path, "r") as f:
        lines = [x.strip() for x in f.readlines()]

    if len(lines) < 12:
        raise RuntimeError(
            f"Malformed DTU camera file: {path}"
        )

    try:
        E = np.array(
            [[float(x) for x in lines[i].split()]
             for i in range(1, 5)],
            dtype=np.float32,
        )

        K = np.array(
            [[float(x) for x in lines[i].split()]
             for i in range(7, 10)],
            dtype=np.float32,
        )

        depth_values = [float(x) for x in lines[11].split()]

    except Exception as exc:
        raise RuntimeError(
            f"Failed parsing camera file {path}: {exc}"
        )

    if E.shape != (4, 4):
        raise RuntimeError(f"Invalid extrinsic shape: {E.shape}")

    if K.shape != (3, 3):
        raise RuntimeError(f"Invalid intrinsic shape: {K.shape}")

    if len(depth_values) < 2:
        raise RuntimeError(
            f"Invalid depth information in {path}"
        )

    depth_min = depth_values[0]
    depth_interval = depth_values[1]

    if not np.isfinite(depth_min):
        raise RuntimeError(f"Invalid depth_min in {path}")

    if not np.isfinite(depth_interval) or depth_interval <= 0:
        raise RuntimeError(f"Invalid depth_interval in {path}")

    if not np.isfinite(E).all() or not np.isfinite(K).all():
        raise RuntimeError(
            f"NaN/Inf detected in camera file {path}"
        )

    return K, E, depth_min, depth_interval


# ============================================================================
# DTU IMAGE DISCOVERY
# ============================================================================

def find_images(scan_path):
    patterns = [
        "rect_*_3_r5000.png",
        "rect_*_*_r5000.png",
        "rect_*.png",
        "*.png",
    ]

    for pattern in patterns:
        files = sorted(
            glob.glob(os.path.join(scan_path, pattern))
        )

        if files:
            return files

    return []


def extract_view_id(path):
    """
    DTU:
        rect_001_3_r5000.png
        rect_002_3_r5000.png

    Returns:
        1
        2
    """

    name = os.path.basename(path)

    parts = name.split("_")

    for part in parts:
        digits = "".join(c for c in part if c.isdigit())

        if digits:
            value = int(digits)

            # DTU view IDs are normally 001..049.
            if 1 <= value <= 49:
                return value

    raise RuntimeError(
        f"Unable to determine DTU view id from {path}"
    )


# ============================================================================
# PAIR FILE
# ============================================================================

def load_pairs(pair_file):
    """
    DTU pair.txt:

    N
    ref
    num_src src score src score ...
    ref
    num_src src score ...
    """

    with open(pair_file, "r") as f:
        lines = [x.strip() for x in f if x.strip()]

    if not lines:
        raise RuntimeError(
            f"Empty pair file: {pair_file}"
        )

    num_views = int(lines[0])

    pairs = {}

    line_idx = 1

    for _ in range(num_views):

        if line_idx >= len(lines):
            raise RuntimeError(
                "Unexpected end of pair.txt"
            )

        ref = int(lines[line_idx])
        line_idx += 1

        if line_idx >= len(lines):
            raise RuntimeError(
                f"Missing source list for ref {ref}"
            )

        tokens = lines[line_idx].split()
        line_idx += 1

        n_src = int(tokens[0])

        if len(tokens) < 1 + 2 * n_src:
            raise RuntimeError(
                f"Malformed source list for ref {ref}"
            )

        src_ids = []

        for j in range(n_src):
            src_id = int(tokens[1 + 2 * j])
            src_ids.append(src_id)

        pairs[ref] = src_ids

    return pairs


# ============================================================================
# DEPTH NORMALS
# ============================================================================

@torch.no_grad()
def compute_depth_normals_world(depth, K_inv, E_inv):
    """
    Compute normals from a depth map.

    IMPORTANT:
    Returned normals are WORLD-SPACE normals.

    They must NOT be transformed again later.
    """

    H, W = depth.shape
    device = depth.device

    ys, xs = torch.meshgrid(
        torch.arange(
            H,
            device=device,
            dtype=torch.float32,
        ),
        torch.arange(
            W,
            device=device,
            dtype=torch.float32,
        ),
        indexing="ij",
    )

    pix = torch.stack(
        [
            xs.reshape(-1),
            ys.reshape(-1),
            torch.ones(
                H * W,
                device=device,
                dtype=torch.float32,
            ),
        ],
        dim=0,
    )

    rays = K_inv @ pix

    points = rays * depth.reshape(1, -1)

    points = points.reshape(3, H, W)

    # Central differences.
    dx = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]
    dy = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]

    normals_cam = torch.cross(
        dx.permute(1, 2, 0),
        dy.permute(1, 2, 0),
        dim=-1,
    )

    normals_cam = safe_normalize(
        normals_cam,
        dim=-1,
    )

    # Orient normals consistently toward the camera.
    center_points = points[:, 1:-1, 1:-1]

    view_to_camera = -center_points.permute(
        1, 2, 0
    )

    orientation = (
        normals_cam * view_to_camera
    ).sum(dim=-1)

    flip = orientation < 0

    normals_cam[flip] *= -1.0

    normal_map_cam = torch.zeros(
        (3, H, W),
        device=device,
        dtype=torch.float32,
    )

    normal_map_cam[
        :,
        1:-1,
        1:-1
    ] = normals_cam.permute(2, 0, 1)

    # Camera -> world.
    R_cw = E_inv[:3, :3]

    normals_world = (
        R_cw @ normal_map_cam.reshape(3, -1)
    )

    normals_world = safe_normalize(
        normals_world.t(),
        dim=1,
    )

    normals_world = normals_world.reshape(
        H, W, 3
    ).permute(2, 0, 1)

    return normals_world


# ============================================================================
# MAP ALIGNMENT
# ============================================================================

@torch.no_grad()
def resize_prediction_maps(
    depth,
    confidence,
    image,
):
    """
    Align RGB/confidence/depth to prediction resolution.

    RGB is resized to depth resolution.
    Confidence is resized with bilinear interpolation.
    """

    H, W = depth.shape

    if confidence.shape != (H, W):
        confidence = F.interpolate(
            confidence[None, None],
            size=(H, W),
            mode="bilinear",
            align_corners=True,
        )[0, 0]

    if image.shape[-2:] != (H, W):
        image = F.interpolate(
            image[None],
            size=(H, W),
            mode="bilinear",
            align_corners=True,
        )[0]

    return depth, confidence, image


# ============================================================================
# BILINEAR SAMPLING
# ============================================================================

@torch.no_grad()
def sample_features(
    volume,
    uv,
    height,
    width,
):
    """
    volume:
        [1,C,H,W]

    uv:
        [N,2] in pixel coordinates.
    """

    if uv.numel() == 0:
        return torch.empty(
            (0, volume.shape[1]),
            device=volume.device,
            dtype=volume.dtype,
        )

    x = uv[:, 0]
    y = uv[:, 1]

    x_norm = (
        2.0 * x / max(width - 1, 1)
        - 1.0
    )

    y_norm = (
        2.0 * y / max(height - 1, 1)
        - 1.0
    )

    grid = torch.stack(
        [x_norm, y_norm],
        dim=-1,
    ).view(1, -1, 1, 2)

    sampled = F.grid_sample(
        volume,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    return sampled[0, :, :, 0].t()


# ============================================================================
# OBS MASK
# ============================================================================

def apply_dtu_obsmask(
    points,
    colors,
    confidences,
    supports,
    reproj_errors,
    photos,
    normals,
    visibles,
    support_ratios,
    obs_mask,
    BB,
    Res,
):
    if len(points) == 0:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photos,
            normals,
            visibles,
            support_ratios,
        )

    BB = np.asarray(
        BB,
        dtype=np.float32,
    )

    Res = np.asarray(
        Res,
        dtype=np.float32,
    ).reshape(-1)

    if BB.shape != (2, 3):
        raise RuntimeError(
            f"Unexpected BB shape: {BB.shape}"
        )

    if Res.size == 1:
        Res = np.repeat(Res, 3)

    if Res.size != 3:
        raise RuntimeError(
            f"Unexpected Res shape: {Res.shape}"
        )

    xyz_min = BB[0]
    xyz_max = BB[1]

    inside = np.all(
        (points >= xyz_min)
        & (points < xyz_max),
        axis=1,
    )

    points = points[inside]
    colors = colors[inside]
    confidences = confidences[inside]
    supports = supports[inside]
    reproj_errors = reproj_errors[inside]
    photos = photos[inside]
    normals = normals[inside]
    visibles = visibles[inside]
    support_ratios = support_ratios[inside]

    if len(points) == 0:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photos,
            normals,
            visibles,
            support_ratios,
        )

    grid = np.floor(
        (points - xyz_min) / Res
    ).astype(np.int64)

    shape = np.asarray(
        obs_mask.shape,
        dtype=np.int64,
    )

    valid_grid = np.all(
        (grid >= 0)
        & (grid < shape),
        axis=1,
    )

    points = points[valid_grid]
    colors = colors[valid_grid]
    confidences = confidences[valid_grid]
    supports = supports[valid_grid]
    reproj_errors = reproj_errors[valid_grid]
    photos = photos[valid_grid]
    normals = normals[valid_grid]
    visibles = visibles[valid_grid]
    support_ratios = support_ratios[valid_grid]
    grid = grid[valid_grid]

    if len(points) == 0:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photos,
            normals,
            visibles,
            support_ratios,
        )

    inside_obs = obs_mask[
        grid[:, 0],
        grid[:, 1],
        grid[:, 2],
    ].astype(bool)

    return (
        points[inside_obs],
        colors[inside_obs],
        confidences[inside_obs],
        supports[inside_obs],
        reproj_errors[inside_obs],
        photos[inside_obs],
        normals[inside_obs],
        visibles[inside_obs],
        support_ratios[inside_obs],
    )


# ============================================================================
# DETERMINISTIC VOXEL MERGING
# ============================================================================

def voxel_merge(
    points,
    colors,
    confidences,
    supports,
    reproj_errors,
    photo_scores,
    normal_scores,
    visibility_scores,
    support_ratios,
    voxel_size,
):
    """
    Deterministic voxel grouping.

    This replaces the order-dependent KD-tree visited algorithm.
    """

    if len(points) == 0:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        )

    if voxel_size <= 0:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        )

    voxel_coords = np.floor(
        points / voxel_size
    ).astype(np.int64)

    unique_voxels, inverse = np.unique(
        voxel_coords,
        axis=0,
        return_inverse=True,
    )

    n_voxels = len(unique_voxels)

    out_points = np.zeros(
        (n_voxels, 3),
        dtype=np.float32,
    )

    out_colors = np.zeros(
        (n_voxels, 3),
        dtype=np.float32,
    )

    out_conf = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    out_support = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    out_reproj = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    out_photo = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    out_normal = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    out_visibility = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    out_ratio = np.zeros(
        n_voxels,
        dtype=np.float32,
    )

    for voxel_id in range(n_voxels):

        idx = np.where(
            inverse == voxel_id
        )[0]

        if len(idx) == 0:
            continue

        weights = np.maximum(
            confidences[idx],
            1e-6,
        )

        weights /= weights.sum()

        out_points[voxel_id] = np.sum(
            points[idx] * weights[:, None],
            axis=0,
        )

        out_colors[voxel_id] = np.sum(
            colors[idx] * weights[:, None],
            axis=0,
        )

        out_conf[voxel_id] = np.sum(
            confidences[idx] * weights
        )

        # Support is a count-like quantity.
        out_support[voxel_id] = np.max(
            supports[idx]
        )

        out_reproj[voxel_id] = np.sum(
            reproj_errors[idx] * weights
        )

        out_photo[voxel_id] = np.sum(
            photo_scores[idx] * weights
        )

        out_normal[voxel_id] = np.sum(
            normal_scores[idx] * weights
        )

        out_visibility[voxel_id] = np.sum(
            visibility_scores[idx] * weights
        )

        out_ratio[voxel_id] = np.sum(
            support_ratios[idx] * weights
        )

    return (
        out_points,
        out_colors,
        out_conf,
        out_support.astype(np.int32),
        out_reproj,
        out_photo,
        out_normal,
        out_visibility,
        out_ratio,
    )


# ============================================================================
# SOR
# ============================================================================

def remove_outliers_conditional(
    points,
    colors,
    confidences,
    supports,
    reproj_errors,
    photo_scores,
    normal_scores,
    visibility_scores,
    support_ratios,
    nb_neighbors=20,
    std_ratio=2.5,
):
    if len(points) < 3:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        )

    from scipy.spatial import cKDTree

    k = min(
        nb_neighbors + 1,
        len(points),
    )

    tree = cKDTree(points)

    distances, _ = tree.query(
        points,
        k=k,
    )

    if distances.ndim == 1:
        return (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        )

    local_radius = np.mean(
        distances[:, 1:],
        axis=1,
    )

    mean_radius = np.mean(
        local_radius
    )

    std_radius = np.std(
        local_radius
    )

    threshold = (
        mean_radius
        + std_ratio * std_radius
    )

    mask = local_radius <= threshold

    return (
        points[mask],
        colors[mask],
        confidences[mask],
        supports[mask],
        reproj_errors[mask],
        photo_scores[mask],
        normal_scores[mask],
        visibility_scores[mask],
        support_ratios[mask],
    )


# ============================================================================
# PLY
# ============================================================================

def save_ply(
    filename,
    points,
    colors,
    confidences,
    supports,
    reproj_errors,
    photo_scores,
    normal_scores,
    visibility_scores,
    support_ratios,
):
    if len(points) == 0:
        print(
            f"[WARNING] No points to save: {filename}"
        )
        return

    os.makedirs(
        os.path.dirname(filename),
        exist_ok=True,
    )

    colors_u8 = np.clip(
        colors * 255.0,
        0,
        255,
    ).astype(np.uint8)

    with open(filename, "w") as f:

        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(
            f"element vertex {len(points)}\n"
        )

        f.write(
            "property float x\n"
            "property float y\n"
            "property float z\n"
        )

        f.write(
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
        )

        f.write(
            "property float confidence\n"
            "property int support\n"
            "property float reprojection_error\n"
            "property float photo_score\n"
            "property float normal_score\n"
            "property float visibility_score\n"
            "property float support_ratio\n"
        )

        f.write("end_header\n")

        for i in range(len(points)):

            p = points[i]
            c = colors_u8[i]

            f.write(
                f"{p[0]:.6f} "
                f"{p[1]:.6f} "
                f"{p[2]:.6f} "
                f"{int(c[0])} "
                f"{int(c[1])} "
                f"{int(c[2])} "
                f"{float(confidences[i]):.6f} "
                f"{int(supports[i])} "
                f"{float(reproj_errors[i]):.6f} "
                f"{float(photo_scores[i]):.6f} "
                f"{float(normal_scores[i]):.6f} "
                f"{float(visibility_scores[i]):.6f} "
                f"{float(support_ratios[i]):.6f}\n"
            )

    print(
        f"[SUCCESS] Saved {len(points)} points -> {filename}"
    )


# ============================================================================
# MAIN FUSION
# ============================================================================

@torch.inference_mode()
def fuse_reference_view(
    ref,
    pairs,
    depth_maps,
    conf_maps,
    normal_maps_world,
    images,
    combined_volumes,
    cams_K,
    cams_E,
    cams_K_inv,
    cams_E_inv,
    args,
):
    device = depth_maps[ref].device

    depth = depth_maps[ref]
    conf = conf_maps[ref]

    H, W = depth.shape

    valid_ref = (
        torch.isfinite(depth)
        & (depth > args.min_depth)
        & torch.isfinite(conf)
        & (conf >= args.conf_thresh)
    )

    ys, xs = torch.where(valid_ref)

    if len(xs) == 0:
        return None, {}

    ref_depth = depth[ys, xs]

    pix = torch.stack(
        [
            xs.float(),
            ys.float(),
            torch.ones_like(ref_depth),
        ],
        dim=0,
    )

    pts_ref_cam = (
        cams_K_inv[ref] @ pix
    ) * ref_depth.unsqueeze(0)

    pts_ref_world_h = (
        cams_E_inv[ref]
        @ torch.cat(
            [
                pts_ref_cam,
                torch.ones(
                    (1, len(xs)),
                    device=device,
                ),
            ],
            dim=0,
        )
    )

    pts_ref_world = (
        pts_ref_world_h[:3].t()
    )

    ref_pixels = torch.stack(
        [
            xs.float(),
            ys.float(),
        ],
        dim=1,
    )

    ref_colors = (
        images[ref][:, ys, xs]
        .t()
    )

    ref_normals_world = (
        normal_maps_world[ref][
            :,
            ys,
            xs,
        ].t()
    )

    ref_normals_world = safe_normalize(
        ref_normals_world,
        dim=1,
    )

    n_points = len(xs)

    # Reference contribution.
    ref_weight = torch.clamp(
        conf[ys, xs],
        min=0.01,
        max=1.0,
    )

    sum_points = (
        pts_ref_world
        * ref_weight[:, None]
    )

    sum_colors = (
        ref_colors
        * ref_weight[:, None]
    )

    sum_weights = ref_weight.clone()

    support_count = torch.zeros(
        n_points,
        dtype=torch.long,
        device=device,
    )

    reproj_sum = torch.zeros(
        n_points,
        device=device,
    )

    photo_sum = torch.zeros(
        n_points,
        device=device,
    )

    normal_sum = torch.zeros(
        n_points,
        device=device,
    )

    visibility_sum = torch.zeros(
        n_points,
        device=device,
    )

    # Diagnostics.
    stage = {
        "initial": int(n_points),
        "depth": 0,
        "reprojection": 0,
        "depth_error": 0,
        "occlusion": 0,
        "normal": 0,
    }

    valid_source_observations = []

    for src in pairs.get(ref, []):

        if src not in depth_maps:
            continue

        src_depth = depth_maps[src]
        src_conf = conf_maps[src]
        src_volume = combined_volumes[src]

        # --------------------------------------------------------------
        # Project reference 3D points into source camera.
        # --------------------------------------------------------------

        pts_ref_h = torch.cat(
            [
                pts_ref_world.t(),
                torch.ones(
                    (1, n_points),
                    device=device,
                ),
            ],
            dim=0,
        )

        pts_src_cam = (
            cams_E[src]
            @ pts_ref_h
        )[:3]

        projected_z = pts_src_cam[2]

        positive_depth = (
            projected_z > args.min_depth
        )

        proj = (
            cams_K[src]
            @ pts_src_cam
        )

        proj_xy = (
            proj[:2]
            / proj[2:3].clamp(
                min=EPS
            )
        ).t()

        src_H, src_W = src_depth.shape

        in_bounds = (
            (proj_xy[:, 0] >= 0)
            & (proj_xy[:, 0] <= src_W - 1)
            & (proj_xy[:, 1] >= 0)
            & (proj_xy[:, 1] <= src_H - 1)
        )

        valid_projection = (
            positive_depth
            & in_bounds
        )

        stage["depth"] += int(
            valid_projection.sum().item()
        )

        if not valid_projection.any():
            continue

        valid_idx = torch.where(
            valid_projection
        )[0]

        uv_valid = proj_xy[valid_idx]

        # --------------------------------------------------------------
        # Bilinear source sampling.
        # --------------------------------------------------------------

        sampled = sample_features(
            src_volume,
            uv_valid,
            src_H,
            src_W,
        )

        sampled_depth = sampled[:, 0]
        sampled_conf = sampled[:, 1]
        sampled_normal_world = sampled[:, 2:5]
        sampled_rgb = sampled[:, 5:8]

        projected_depth_valid = (
            projected_z[valid_idx]
        )

        ref_color_valid = (
            ref_colors[valid_idx]
        )

        ref_normal_valid = (
            ref_normals_world[valid_idx]
        )

        positive_sampled_depth = (
            torch.isfinite(sampled_depth)
            & (
                sampled_depth
                > args.min_depth
            )
        )

        stage["reprojection"] += int(
            positive_sampled_depth.sum().item()
        )

        if not positive_sampled_depth.any():
            continue

        # --------------------------------------------------------------
        # Reproject source-estimated 3D point back to reference.
        # --------------------------------------------------------------

        src_valid_idx = torch.where(
            positive_sampled_depth
        )[0]

        uv2 = uv_valid[
            src_valid_idx
        ]

        sampled_depth2 = sampled_depth[
            src_valid_idx
        ]

        sampled_conf2 = sampled_conf[
            src_valid_idx
        ]

        sampled_normal_world2 = (
            sampled_normal_world[
                src_valid_idx
            ]
        )

        sampled_rgb2 = (
            sampled_rgb[
                src_valid_idx
            ]
        )

        projected_depth2 = (
            projected_depth_valid[
                src_valid_idx
            ]
        )

        ref_idx = valid_idx[
            src_valid_idx
        ]

        pix_src_h = torch.stack(
            [
                uv2[:, 0],
                uv2[:, 1],
                torch.ones(
                    len(uv2),
                    device=device,
                ),
            ],
            dim=0,
        )

        rays_src = (
            cams_K_inv[src]
            @ pix_src_h
        )

        pts_src_cam_reconstructed = (
            rays_src
            * sampled_depth2.unsqueeze(0)
        )

        pts_src_world = (
            cams_E_inv[src]
            @ torch.cat(
                [
                    pts_src_cam_reconstructed,
                    torch.ones(
                        (1, len(uv2)),
                        device=device,
                    ),
                ],
                dim=0,
            )
        )[:3]

        pts_ref_reconstructed = (
            cams_E[ref]
            @ torch.cat(
                [
                    pts_src_world,
                    torch.ones(
                        (1, len(uv2)),
                        device=device,
                    ),
                ],
                dim=0,
            )
        )[:3]

        ref_proj = (
            cams_K[ref]
            @ pts_ref_reconstructed
        )

        ref_proj_xy = (
            ref_proj[:2]
            / ref_proj[2:3].clamp(
                min=EPS
            )
        ).t()

        pixel_error = torch.linalg.norm(
            ref_proj_xy
            - ref_pixels[ref_idx],
            dim=1,
        )

        reproj_ok = (
            pixel_error
            <= args.max_reprojection_error
        )

        stage["depth_error"] += int(
            reproj_ok.sum().item()
        )

        if not reproj_ok.any():
            continue

        # --------------------------------------------------------------
        # Depth consistency.
        # --------------------------------------------------------------

        abs_depth_error = torch.abs(
            sampled_depth2
            - projected_depth2
        )

        rel_depth_error = (
            abs_depth_error
            / projected_depth2.clamp(
                min=EPS
            )
        )

        depth_ok = (
            (abs_depth_error
             <= args.max_abs_depth_error)
            &
            (rel_depth_error
             <= args.max_rel_depth_error)
        )

        # --------------------------------------------------------------
        # Occlusion.
        #
        # If the source depth is significantly closer than the
        # projected point, the point is hidden by a foreground surface.
        # --------------------------------------------------------------

        occlusion_threshold = torch.maximum(
            torch.full_like(
                projected_depth2,
                args.occlusion_abs,
            ),
            args.occlusion_rel
            * projected_depth2,
        )

        source_is_foreground = (
            projected_depth2
            - sampled_depth2
            > occlusion_threshold
        )

        not_occluded = (
            ~source_is_foreground
        )

        geometric_ok = (
            reproj_ok
            & depth_ok
            & not_occluded
        )

        stage["occlusion"] += int(
            geometric_ok.sum().item()
        )

        if not geometric_ok.any():
            continue

        # --------------------------------------------------------------
        # Normal consistency.
        #
        # sampled_normal_world is ALREADY WORLD SPACE.
        # Do NOT apply E_inv again.
        # --------------------------------------------------------------

        src_normal = safe_normalize(
            sampled_normal_world2,
            dim=1,
        )

        ref_normal = safe_normalize(
            ref_normals_world[ref_idx],
            dim=1,
        )

        normal_cos = (
            src_normal
            * ref_normal
        ).sum(dim=1)

        normal_ok = (
            normal_cos
            >= args.min_normal_cosine
        )

        final_ok = (
            geometric_ok
            & normal_ok
        )

        stage["normal"] += int(
            final_ok.sum().item()
        )

        if not final_ok.any():
            continue

        # --------------------------------------------------------------
        # Keep only final valid observations.
        # --------------------------------------------------------------

        keep = torch.where(
            final_ok
        )[0]

        original_idx = ref_idx[keep]

        pts_src = (
            pts_src_world[:, keep].t()
        )

        colors_src = (
            sampled_rgb2[keep]
        )

        conf_src = torch.clamp(
            sampled_conf2[keep],
            min=0.01,
            max=1.0,
        )

        normal_score = torch.clamp(
            normal_cos[keep],
            min=0.0,
            max=1.0,
        )

        pixel_err = (
            pixel_error[keep]
        )

        photo_error = torch.abs(
            ref_color_valid[
                src_valid_idx[keep]
            ]
            - colors_src
        ).mean(dim=1)

        photo_score = torch.exp(
            -photo_error
            / max(args.photo_sigma, EPS)
        )

        # --------------------------------------------------------------
        # View-angle visibility.
        # --------------------------------------------------------------

        camera_center = (
            cams_E_inv[src][:3, 3]
        )

        point_world = (
            pts_ref_world[original_idx]
        )

        view_dir = safe_normalize(
            point_world
            - camera_center,
            dim=1,
        )

        # Camera-facing normal.
        facing = torch.clamp(
            (
                -view_dir
                * src_normal[keep]
            ).sum(dim=1),
            min=0.1,
            max=1.0,
        )

        # --------------------------------------------------------------
        # Reprojection soft weight.
        # --------------------------------------------------------------

        reproj_weight = torch.exp(
            -0.5
            * (
                pixel_err
                / max(
                    args.reproj_sigma,
                    EPS,
                )
            ) ** 2
        )

        fusion_weight = (
            conf_src
            * photo_score
            * normal_score
            * facing
            * reproj_weight
        )

        fusion_weight = torch.clamp(
            fusion_weight,
            min=args.min_fusion_weight,
        )

        # --------------------------------------------------------------
        # Accumulate.
        # --------------------------------------------------------------

        sum_points[original_idx] += (
            pts_src
            * fusion_weight[:, None]
        )

        sum_colors[original_idx] += (
            colors_src
            * fusion_weight[:, None]
        )

        sum_weights[original_idx] += (
            fusion_weight
        )

        support_count[original_idx] += 1

        reproj_sum[original_idx] += (
            pixel_err
        )

        photo_sum[original_idx] += (
            photo_score
        )

        normal_sum[original_idx] += (
            normal_score
        )

        visibility_sum[original_idx] += (
            facing
        )

        valid_source_observations.append(
            {
                "pixel_error":
                    pixel_err.detach().cpu().numpy(),

                "relative_depth_error":
                    rel_depth_error[
                        keep
                    ].detach().cpu().numpy(),

                "confidence":
                    conf_src.detach().cpu().numpy(),

                "photo_score":
                    photo_score.detach().cpu().numpy(),

                "normal_score":
                    normal_score.detach().cpu().numpy(),
            }
        )

    # ========================================================================
    # FINAL REFERENCE-POINT ACCEPTANCE
    # ========================================================================

    accepted = (
        (support_count >= args.min_support)
        &
        (sum_weights > EPS)
    )

    if not accepted.any():
        return None, stage

    points = (
        sum_points[accepted]
        / sum_weights[accepted, None]
    )

    colors = (
        sum_colors[accepted]
        / sum_weights[accepted, None]
    )

    supports = (
        support_count[accepted]
    )

    confidence = (
        conf[ys, xs][accepted]
    )

    reproj = (
        reproj_sum[accepted]
        / supports.float().clamp(min=1)
    )

    photo = (
        photo_sum[accepted]
        / supports.float().clamp(min=1)
    )

    normal = (
        normal_sum[accepted]
        / supports.float().clamp(min=1)
    )

    visibility = (
        visibility_sum[accepted]
        / supports.float().clamp(min=1)
    )

    visibility = torch.clamp(
        visibility,
        0.0,
        1.0,
    )

    support_ratio = (
        supports.float()
        / max(
            len(pairs.get(ref, [])),
            1,
        )
    )

    # Final confidence.
    refined_confidence = (
        confidence.clamp(min=1e-4) ** 0.35
        * photo.clamp(min=1e-4) ** 0.20
        * normal.clamp(min=1e-4) ** 0.20
        * visibility.clamp(min=1e-4) ** 0.10
        * support_ratio.clamp(min=1e-4) ** 0.15
    )

    refined_confidence = torch.clamp(
        refined_confidence,
        0.0,
        1.0,
    )

    return (
        points.cpu().numpy(),
        colors.cpu().numpy(),
        refined_confidence.cpu().numpy(),
        supports.cpu().numpy(),
        reproj.cpu().numpy(),
        photo.cpu().numpy(),
        normal.cpu().numpy(),
        visibility.cpu().numpy(),
        support_ratio.cpu().numpy(),
    ), stage


# ============================================================================
# STATISTICS
# ============================================================================

def safe_stats(values):
    if values is None or len(values) == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }

    values = np.concatenate(
        values
    ).astype(np.float64)

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p10": 0.0,
            "p90": 0.0,
        }

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
    }


# ============================================================================
# TEST
# ============================================================================

def test(args):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[SYSTEM] Device: {device}"
    )

    # ------------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------------

    model = GeoFusionNet().to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint,
    )

    missing, unexpected = (
        model.load_state_dict(
            state_dict,
            strict=False,
        )
    )

    if missing:
        raise RuntimeError(
            "Checkpoint is missing keys:\n"
            + "\n".join(missing)
        )

    if unexpected:
        print(
            "[WARNING] Unexpected keys:"
        )
        for key in unexpected:
            print("   ", key)

    model.eval()

    # ------------------------------------------------------------------------
    # DTU
    # ------------------------------------------------------------------------

    scans = read_scan_list(
        args.list_file
    )

    pair_file = os.path.join(
        args.data_path,
        "Cameras",
        "pair.txt",
    )

    pairs = load_pairs(
        pair_file
    )

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = {}

    # ========================================================================
    # SCANS
    # ========================================================================

    for scan in scans:

        print()
        print("=" * 80)
        print(
            f"PROCESSING {scan}"
        )
        print("=" * 80)

        folder = (
            scan
            if scan.endswith("_train")
            else scan + "_train"
        )

        img_dir = os.path.join(
            args.data_path,
            "Rectified",
            folder,
        )

        cam_dir = os.path.join(
            args.data_path,
            "Cameras",
        )

        img_files = find_images(
            img_dir
        )

        if not img_files:
            print(
                f"[WARNING] No images found: "
                f"{img_dir}"
            )
            continue

        img_map = {}

        for path in img_files:
            try:
                vid = extract_view_id(
                    path
                )
                img_map[vid] = path
            except Exception as exc:
                print(
                    f"[WARNING] {exc}"
                )

        # --------------------------------------------------------------------
        # Cache predictions.
        # --------------------------------------------------------------------

        depth_maps = {}
        conf_maps = {}
        normal_maps_world = {}
        images = {}
        combined_volumes = {}

        cams_K = {}
        cams_E = {}
        cams_K_inv = {}
        cams_E_inv = {}

        for ref in tqdm(
            pairs.keys(),
            desc="Predicting reference views",
        ):

            source_ids = [
                ref
            ] + pairs[ref][
                : max(
                    args.n_views - 1,
                    0,
                )
            ]

            ims = []
            Ks = []
            Es = []
            used_ids = []

            depth_min = None
            depth_interval = None

            for vid in source_ids:

                cam_file = os.path.join(
                    cam_dir,
                    f"{vid:08d}_cam.txt",
                )

                if not os.path.exists(
                    cam_file
                ):
                    continue

                if vid not in img_map:
                    continue

                K, E, dmin, dint = (
                    load_camera(
                        cam_file
                    )
                )

                img = load_image(
                    img_map[vid],
                    args.img_scale,
                )

                ims.append(img)
                Ks.append(K)
                Es.append(E)
                used_ids.append(vid)

                depth_min = dmin
                depth_interval = dint

            if len(ims) < args.n_views:
                print(
                    f"[WARNING] Ref {ref}: "
                    f"only {len(ims)} views available"
                )
                continue

            # IMPORTANT:
            # Preserve the exact order expected by the model.
            imgs = torch.stack(
                ims
            ).unsqueeze(0).to(device)

            K_tensor = torch.from_numpy(
                np.stack(Ks)
            ).float()

            E_tensor = torch.from_numpy(
                np.stack(Es)
            ).float()

            # Geo priors: zero fallback, as in original pipeline.
            priors = torch.zeros(
                (
                    len(ims),
                    1,
                    imgs.shape[-2],
                    imgs.shape[-1],
                ),
                dtype=torch.float32,
            )

            depth_values = (
                depth_min
                + torch.arange(
                    args.num_depth,
                    dtype=torch.float32,
                )
                * depth_interval
            ).unsqueeze(0)

            batch = {
                "imgs":
                    imgs,

                "geo_priors":
                    priors.unsqueeze(0).to(device),

                "intrinsics":
                    K_tensor.unsqueeze(0).to(device),

                "extrinsics":
                    E_tensor.unsqueeze(0).to(device),

                "depth_values":
                    depth_values.to(device),
            }

            with torch.inference_mode():
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda")
                ):
                    out = model(batch)

            raw_depth = out["depth"]

            depth = raw_depth.squeeze()

            depth = torch.nan_to_num(
                depth,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).float()

            confidence = out[
                "confidence"
            ][0, 0]

            confidence = torch.nan_to_num(
                confidence,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).float()

            image = ims[0].to(
                device
            )

            # ----------------------------------------------------------------
            # Align output maps.
            # ----------------------------------------------------------------

            depth, confidence, image = (
                resize_prediction_maps(
                    depth,
                    confidence,
                    image,
                )
            )

            pred_H, pred_W = (
                depth.shape
            )

            input_H, input_W = (
                image.shape[-2:],
                image.shape[-1],
            )

            # Image has now been aligned to depth.
            assert (
                pred_H == image.shape[-2]
                and pred_W == image.shape[-1]
            )

            # ----------------------------------------------------------------
            # CRITICAL:
            # K must correspond to prediction resolution.
            #
            # K_tensor was originally based on the scaled RGB image.
            # If prediction resolution changed, scale K accordingly.
            # ----------------------------------------------------------------

            original_H, original_W = (
                ims[0].shape[-2],
                ims[0].shape[-1],
            )

            sx = (
                pred_W
                / float(original_W)
            )

            sy = (
                pred_H
                / float(original_H)
            )

            K_ref_np = scale_K(
                Ks[0],
                sx,
                sy,
            )

            K_ref = torch.from_numpy(
                K_ref_np
            ).float().to(device)

            E_ref = (
                E_tensor[0]
                .to(device)
            )

            K_ref_inv = torch.linalg.inv(
                K_ref
            )

            E_ref_inv = torch.linalg.inv(
                E_ref
            )

            # ----------------------------------------------------------------
            # Store.
            # ----------------------------------------------------------------

            depth_maps[ref] = depth
            conf_maps[ref] = confidence
            images[ref] = image

            cams_K[ref] = K_ref
            cams_E[ref] = E_ref
            cams_K_inv[ref] = K_ref_inv
            cams_E_inv[ref] = E_ref_inv

            normal_world = (
                compute_depth_normals_world(
                    depth,
                    K_ref_inv,
                    E_ref_inv,
                )
            )

            normal_maps_world[ref] = (
                normal_world
            )

            combined_volumes[ref] = (
                torch.cat(
                    [
                        depth[None, None],
                        confidence[None, None],
                        normal_world[None],
                        image[None],
                    ],
                    dim=1,
                )
            )

        # ====================================================================
        # FUSION
        # ====================================================================

        fused = [
            []
            for _ in range(9)
        ]

        total_stage = {
            "initial": 0,
            "depth": 0,
            "reprojection": 0,
            "depth_error": 0,
            "occlusion": 0,
            "normal": 0,
        }

        for ref in tqdm(
            depth_maps.keys(),
            desc="Geometric fusion",
        ):

            result, stage = (
                fuse_reference_view(
                    ref,
                    pairs,
                    depth_maps,
                    conf_maps,
                    normal_maps_world,
                    images,
                    combined_volumes,
                    cams_K,
                    cams_E,
                    cams_K_inv,
                    cams_E_inv,
                    args,
                )
            )

            for key in total_stage:
                total_stage[key] += (
                    stage.get(key, 0)
                )

            if result is None:
                continue

            for i, value in enumerate(
                result
            ):
                fused[i].append(
                    value
                )

        if not fused[0]:
            print(
                f"[WARNING] No fused points "
                f"for {scan}"
            )
            continue

        (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        ) = [
            np.concatenate(x)
            for x in fused
        ]

        raw_count = len(points)

        # ====================================================================
        # OBSMASK
        # ====================================================================

        scan_digits = "".join(
            c for c in scan
            if c.isdigit()
        )

        if not scan_digits:
            raise RuntimeError(
                f"Unable to extract scan id from {scan}"
            )

        scan_id = int(
            scan_digits
        )

        mask_path = os.path.join(
            args.obsmask_dir,
            f"ObsMask{scan_id}_10.mat",
        )

        if os.path.exists(
            mask_path
        ):

            mat = sio.loadmat(
                mask_path
            )

            if "ObsMask" not in mat:
                raise RuntimeError(
                    f"ObsMask missing in {mask_path}"
                )

            if "BB" not in mat:
                raise RuntimeError(
                    f"BB missing in {mask_path}"
                )

            if "Res" not in mat:
                raise RuntimeError(
                    f"Res missing in {mask_path}"
                )

            (
                points,
                colors,
                confidences,
                supports,
                reproj_errors,
                photo_scores,
                normal_scores,
                visibility_scores,
                support_ratios,
            ) = apply_dtu_obsmask(
                points,
                colors,
                confidences,
                supports,
                reproj_errors,
                photo_scores,
                normal_scores,
                visibility_scores,
                support_ratios,
                mat["ObsMask"],
                mat["BB"],
                mat["Res"],
            )

        after_obsmask = len(
            points
        )

        # ====================================================================
        # VOXEL
        # ====================================================================

        (
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        ) = voxel_merge(
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
            args.voxel,
        )

        after_voxel = len(
            points
        )

        # ====================================================================
        # SOR
        # ====================================================================

        if not args.disable_sor:

            (
                points,
                colors,
                confidences,
                supports,
                reproj_errors,
                photo_scores,
                normal_scores,
                visibility_scores,
                support_ratios,
            ) = remove_outliers_conditional(
                points,
                colors,
                confidences,
                supports,
                reproj_errors,
                photo_scores,
                normal_scores,
                visibility_scores,
                support_ratios,
                args.sor_neighbors,
                args.sor_std,
            )

        final_count = len(
            points
        )

        # ====================================================================
        # SAVE
        # ====================================================================

        output_ply = (
            out_dir
            / f"{scan}.ply"
        )

        save_ply(
            str(output_ply),
            points,
            colors,
            confidences,
            supports,
            reproj_errors,
            photo_scores,
            normal_scores,
            visibility_scores,
            support_ratios,
        )

        # ====================================================================
        # DIAGNOSTICS
        # ====================================================================

        def retention(a, b):
            if b <= 0:
                return 0.0
            return 100.0 * a / b

        rejected_depth = (
            total_stage["initial"]
            - total_stage["depth"]
        )

        rejected_reprojection = (
            total_stage["depth"]
            - total_stage["reprojection"]
        )

        rejected_depth_error = (
            total_stage["reprojection"]
            - total_stage["depth_error"]
        )

        rejected_occlusion = (
            total_stage["depth_error"]
            - total_stage["occlusion"]
        )

        rejected_normal = (
            total_stage["occlusion"]
            - total_stage["normal"]
        )

        rejection_dict = {
            "depth":
                rejected_depth,

            "reprojection":
                rejected_reprojection,

            "depth_error":
                rejected_depth_error,

            "occlusion":
                rejected_occlusion,

            "normal":
                rejected_normal,
        }

        dominant = max(
            rejection_dict,
            key=rejection_dict.get,
        )

        summary[scan] = {
            **total_stage,

            "rejected_depth":
                rejected_depth,

            "rejected_reprojection":
                rejected_reprojection,

            "rejected_depth_error":
                rejected_depth_error,

            "rejected_occlusion":
                rejected_occlusion,

            "rejected_normal":
                rejected_normal,

            "dominant_rejection":
                dominant,

            "raw_fused_points":
                raw_count,

            "after_obsmask":
                after_obsmask,

            "after_voxel":
                after_voxel,

            "final_points":
                final_count,

            "depth_retention_pct":
                retention(
                    total_stage["depth"],
                    total_stage["initial"],
                ),

            "reprojection_retention_pct":
                retention(
                    total_stage["reprojection"],
                    total_stage["depth"],
                ),

            "depth_error_retention_pct":
                retention(
                    total_stage["depth_error"],
                    total_stage["reprojection"],
                ),

            "occlusion_retention_pct":
                retention(
                    total_stage["occlusion"],
                    total_stage["depth_error"],
                ),

            "normal_retention_pct":
                retention(
                    total_stage["normal"],
                    total_stage["occlusion"],
                ),

            "overall_retention_pct":
                retention(
                    total_stage["normal"],
                    total_stage["initial"],
                ),
        }

        print()
        print("=" * 80)
        print(
            f"FUSION DIAGNOSTICS: {scan}"
        )
        print("=" * 80)

        print(
            f"Initial candidates       : "
            f"{total_stage['initial']:,}"
        )

        print(
            f"After positive depth     : "
            f"{total_stage['depth']:,}"
        )

        print(
            f"After reprojection       : "
            f"{total_stage['reprojection']:,}"
        )

        print(
            f"After depth consistency  : "
            f"{total_stage['depth_error']:,}"
        )

        print(
            f"After occlusion          : "
            f"{total_stage['occlusion']:,}"
        )

        print(
            f"After normal consistency : "
            f"{total_stage['normal']:,}"
        )

        print(
            f"Dominant rejection       : "
            f"{dominant.upper()}"
        )

        print(
            f"Raw fused points         : "
            f"{raw_count:,}"
        )

        print(
            f"After ObsMask            : "
            f"{after_obsmask:,}"
        )

        print(
            f"After voxel merge        : "
            f"{after_voxel:,}"
        )

        print(
            f"Final points             : "
            f"{final_count:,}"
        )

        print("=" * 80)

    # ========================================================================
    # JSON
    # ========================================================================

    json_path = (
        out_dir
        / "fusion_diagnostics.json"
    )

    with open(
        json_path,
        "w",
    ) as f:
        json.dump(
            summary,
            f,
            indent=4,
        )

    print(
        f"[SUCCESS] "
        f"Diagnostics: {json_path}"
    )


# ============================================================================
# UTILS
# ============================================================================

def read_scan_list(path):
    with open(path) as f:
        return [
            x.strip()
            for x in f
            if x.strip()
        ]


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Corrected GeoFusionNet DTU "
            "depth-map fusion engine"
        )
    )

    parser.add_argument(
        "--data_path",
        required=True,
    )

    parser.add_argument(
        "--list_file",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--out_dir",
        required=True,
    )

    parser.add_argument(
        "--obsmask_dir",
        type=str,
        default=(
            "/home/gobika/Research_Gobika/"
            "dtu_groundtruth/ObsMask"
        ),
    )

    parser.add_argument(
        "--img_scale",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--n_views",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--num_depth",
        type=int,
        default=64,
        help=(
            "MUST match the value used by "
            "the trained GeoFusionNet model."
        ),
    )

    parser.add_argument(
        "--voxel",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--min_support",
        type=int,
        default=2,
        help=(
            "Minimum NUMBER OF SOURCE VIEWS "
            "geometrically supporting a point."
        ),
    )

    parser.add_argument(
        "--conf_thresh",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--photo_sigma",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--reproj_sigma",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max_reprojection_error",
        type=float,
        default=1.5,
    )

    parser.add_argument(
        "--max_rel_depth_error",
        type=float,
        default=0.02,
    )

    parser.add_argument(
        "--max_abs_depth_error",
        type=float,
        default=0.02,
    )

    parser.add_argument(
        "--occlusion_abs",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--occlusion_rel",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--min_normal_cosine",
        type=float,
        default=0.866,
    )

    parser.add_argument(
        "--min_depth",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--min_fusion_weight",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--sor_std",
        type=float,
        default=2.5,
    )

    parser.add_argument(
        "--sor_neighbors",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--disable_sor",
        action="store_true",
    )

    args = parser.parse_args()

    test(args)