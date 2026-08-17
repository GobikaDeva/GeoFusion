"""
fusion_depth_refinement.py

Commit 2
========
Multi-view depth refinement utilities for GeoFusionNet.

Implements:
1. Bilinear depth interpolation
2. Multi-view consistent depth averaging
3. Backprojection with refined depth
4. Synchronized refined depth tracking

Designed to be called from test_geofusionnet_fusion.py
"""

import numpy as np


# =========================================================
# BILINEAR DEPTH SAMPLING
# =========================================================
def bilinear_sample_depth(depth_map, x, y):
    h, w = depth_map.shape

    if x < 0 or x >= w - 1 or y < 0 or y >= h - 1:
        return 0.0

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1

    dx = x - x0
    dy = y - y0

    d00 = depth_map[y0, x0]
    d10 = depth_map[y0, x1]
    d01 = depth_map[y1, x0]
    d11 = depth_map[y1, x1]

    return (
        (1.0 - dx) * (1.0 - dy) * d00 +
        dx * (1.0 - dy) * d10 +
        (1.0 - dx) * dy * d01 +
        dx * dy * d11
    )


# =========================================================
# PROJECT WORLD POINTS INTO CAMERA
# =========================================================
def project(points, K, E):
    pts_h = np.hstack([
        points,
        np.ones((len(points), 1), dtype=np.float32)
    ])

    cam = (E @ pts_h.T)[:3]

    proj = K @ cam
    proj[:2] /= np.maximum(proj[2:3], 1e-8)

    return proj[:2].T, cam[2]


# =========================================================
# BACKPROJECT PIXEL TO WORLD
# =========================================================
def backproject_pixel(x, y, depth, K, E):

    pixel = np.array([x, y, 1.0], dtype=np.float32)

    ray = np.linalg.inv(K) @ pixel

    xyz = ray * depth

    xyz_h = np.append(xyz, 1.0)

    world = np.linalg.inv(E) @ xyz_h

    return world[:3]


# =========================================================
# MULTI-VIEW DEPTH AVERAGING
# =========================================================
def average_consistent_depths(
        point,
        ref_pixel,
        ref_depth,
        pair_list,
        ref_id,
        depth_maps,
        cameras,
        depth_thresh=2.0):

    depths = [float(ref_depth)]

    for src in pair_list.get(ref_id, []):

        if src not in depth_maps:
            continue

        K_src, E_src = cameras[src]

        xy, _ = project(
            point.reshape(1, 3),
            K_src,
            E_src
        )

        u, v = xy[0]

        sampled_depth = bilinear_sample_depth(
            depth_maps[src],
            u,
            v
        )

        if sampled_depth <= 0:
            continue

        if abs(sampled_depth - ref_depth) < depth_thresh:
            depths.append(float(sampled_depth))

    return np.mean(depths, dtype=np.float32)


# =========================================================
# MULTI-VIEW POINT REFINEMENT
# =========================================================
def refine_points_multiview(
        points,
        ref_pixels,
        ref_depths,
        K_ref,
        E_ref,
        ref_id,
        pair_list,
        depth_maps,
        cameras,
        depth_thresh=2.0):

    refined_points = np.zeros_like(points)
    refined_depths = np.zeros_like(ref_depths)

    for i in range(len(points)):

        x, y = ref_pixels[i]

        refined_depth = average_consistent_depths(
            points[i],
            ref_pixels[i],
            ref_depths[i],
            pair_list,
            ref_id,
            depth_maps,
            cameras,
            depth_thresh
        )

        refined_depths[i] = refined_depth

        refined_points[i] = backproject_pixel(
            x,
            y,
            refined_depth,
            K_ref,
            E_ref
        )

    return refined_points, refined_depths