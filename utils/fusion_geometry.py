"""
fusion_geometry.py

Commit 1
========
Modular geometric fusion utilities for GeoFusionNet.

This commit performs NO network changes.

Improvements:
-------------
1. Modular geometric consistency computation.
2. Modular visibility computation.
3. Unified confidence + geometric support scoring.

Used by:
    test_geofusionnet_fusion.py

No retraining required.
"""

import numpy as np


# ------------------------------------------------------------
# Projection
# ------------------------------------------------------------

def project(points, K, E):
    pts_h = np.hstack([points, np.ones((len(points), 1), dtype=np.float32)])

    cam = (E @ pts_h.T)[:3]

    proj = K @ cam

    proj[:2] /= np.maximum(proj[2:3], 1e-8)

    return proj[:2].T, proj[2]


# ------------------------------------------------------------
# Geometric consistency
# ------------------------------------------------------------

def check_consistency(points,
                      src_depth,
                      K_src,
                      E_src,
                      depth_threshold=2.0):

    xy, z = project(points, K_src, E_src)

    h, w = src_depth.shape

    x = np.round(xy[:, 0]).astype(np.int32)
    y = np.round(xy[:, 1]).astype(np.int32)

    valid = (
        (x >= 0) &
        (x < w) &
        (y >= 0) &
        (y < h)
    )

    sampled_depth = np.zeros_like(z)

    sampled_depth[valid] = src_depth[y[valid], x[valid]]

    consistent = (
        np.abs(sampled_depth - z) < depth_threshold
    )

    return consistent & valid


# ------------------------------------------------------------
# Visibility
# ------------------------------------------------------------

def check_visibility(points,
                     src_depth,
                     K_src,
                     E_src,
                     tolerance=1.0):

    xy, z = project(points, K_src, E_src)

    h, w = src_depth.shape

    x = np.round(xy[:, 0]).astype(np.int32)
    y = np.round(xy[:, 1]).astype(np.int32)

    valid = (
        (x >= 0) &
        (x < w) &
        (y >= 0) &
        (y < h)
    )

    sampled_depth = np.zeros_like(z)

    sampled_depth[valid] = src_depth[y[valid], x[valid]]

    visible = z <= sampled_depth + tolerance

    return visible & valid


# ------------------------------------------------------------
# Multi-view geometric support
# ------------------------------------------------------------

def compute_geometric_support(points,
                              ref_id,
                              pair_list,
                              depth_maps,
                              cameras):

    support = np.zeros(len(points), dtype=np.float32)

    for src in pair_list[ref_id]:

        if src not in depth_maps:
            continue

        K_src, E_src = cameras[src]

        consistent = check_consistency(
            points,
            depth_maps[src],
            K_src,
            E_src
        )

        support += consistent.astype(np.float32)

    return support


# ------------------------------------------------------------
# Visibility voting
# ------------------------------------------------------------

def compute_visibility_score(points,
                             ref_id,
                             pair_list,
                             depth_maps,
                             cameras,
                             tolerance=1.0):

    visible = np.zeros(len(points), dtype=bool)

    for src in pair_list[ref_id]:

        if src not in depth_maps:
            continue

        K_src, E_src = cameras[src]

        vis = check_visibility(
            points,
            depth_maps[src],
            K_src,
            E_src,
            tolerance=tolerance
        )

        visible |= vis

    return visible


# ------------------------------------------------------------
# Confidence fusion
# ------------------------------------------------------------

def geometry_confidence_score(confidence,
                              support,
                              photo_weight=0.6):

    conf = confidence.astype(np.float32)

    conf = (conf - conf.min()) / (conf.max() - conf.min() + 1e-6)

    support = support.astype(np.float32)

    if support.max() > 0:
        support = support / support.max()

    score = (
        photo_weight * conf +
        (1.0 - photo_weight) * support
    )

    return score