import os
import numpy as np
import open3d as o3d
import scipy.io as sio
from tqdm import tqdm

OUTPUT_DIR = "/home/gobika/Research_Gobika/GeoFusion_Evaluation/epoch_8_run/outputs"
DATASET_DIR = "/home/gobika/Research_Gobika/dtu_groundtruth"

print("Starting standalone DTU Bounding Box & ObsMask background filter...")

ply_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.ply') and f.startswith('scan')]

if not ply_files:
    print(f"Error: No PLY files found in the output directory: {OUTPUT_DIR}")
    exit(1)

for file_name in tqdm(ply_files, desc="Cleaning scans"):
    try:
        scan_id = int(''.join(filter(str.isdigit, file_name)))
    except ValueError:
        continue
        
    file_path = os.path.join(OUTPUT_DIR, file_name)
    mask_path = os.path.join(DATASET_DIR, f"ObsMask/ObsMask{scan_id}_10.mat")
    
    if not os.path.exists(mask_path):
        continue

    pcd = o3d.io.read_point_cloud(file_path)
    pts_raw = np.asarray(pcd.points)
    colors_raw = np.asarray(pcd.colors)

    if len(pts_raw) == 0:
        continue

    mat_contents = sio.loadmat(mask_path)
    ObsMask = mat_contents['ObsMask']
    BB = mat_contents['BB'].astype(np.float32)
    Res = mat_contents['Res']

    in_bb_mask = ((pts_raw >= BB[:1]) & (pts_raw < BB[1:])).all(axis=-1)
    pts_filtered = pts_raw[in_bb_mask]
    colors_filtered = colors_raw[in_bb_mask]

    if len(pts_filtered) == 0:
        continue

    grid_coords = np.around((pts_filtered - BB[:1]) / Res).astype(np.int32)
    
    valid_grid_idx = (
        (grid_coords[:, 0] >= 0) & (grid_coords[:, 0] < ObsMask.shape[0]) &
        (grid_coords[:, 1] >= 0) & (grid_coords[:, 1] < ObsMask.shape[1]) &
        (grid_coords[:, 2] >= 0) & (grid_coords[:, 2] < ObsMask.shape[2])
    )
    
    pts_filtered = pts_filtered[valid_grid_idx]
    colors_filtered = colors_filtered[valid_grid_idx]
    grid_coords = grid_coords[valid_grid_idx]

    inside_object_volume = ObsMask[grid_coords[:, 0], grid_coords[:, 1], grid_coords[:, 2]].astype(np.bool_)
    
    final_pts = pts_filtered[inside_object_volume]
    final_colors = colors_filtered[inside_object_volume]

    clean_pcd = o3d.geometry.PointCloud()
    clean_pcd.points = o3d.utility.Vector3dVector(final_pts)
    clean_pcd.colors = o3d.utility.Vector3dVector(final_colors)
    
    o3d.io.write_point_cloud(file_path, clean_pcd, write_ascii=True)

print("\nAll point clouds processed! Background table noise has been completely stripped.")