import argparse
import numpy as np
import cv2
import open3d as o3d
import os

def read_camera_parameters(filename):
    with open(filename) as f:
        lines = [line.rstrip() for line in f.readlines()]
    extrinsics = np.fromstring(' '.join(lines[1:5]), dtype=np.float32, sep=' ').reshape((4, 4))
    intrinsics = np.fromstring(' '.join(lines[7:10]), dtype=np.float32, sep=' ').reshape((3, 3))
    return intrinsics, extrinsics

def project_camera_to_world(depth, intrinsics, extrinsics):
    height, width = depth.shape
    x, y = np.meshgrid(np.arange(0, width), np.arange(0, height))
    x, y, depth = x.flatten(), y.flatten(), depth.flatten()
    
    valid = depth > 0
    x, y, depth = x[valid], y[valid], depth[valid]
    
    xyz_cam = np.vstack([x * depth, y * depth, depth])
    xyz_cam = np.linalg.inv(intrinsics) @ xyz_cam
    xyz_cam = np.vstack([xyz_cam, np.ones_like(depth)])
    
    xyz_world = np.linalg.inv(extrinsics) @ xyz_cam
    return xyz_world[:3, :].T

def generate_clean_pointcloud(scan_folder, out_path, prob_threshold=0.8):
    print(f"Processing Output Maps in: {scan_folder}")
    
    # Update these paths based on where your network saves its output images/depths
    img_folder = os.path.join(scan_folder, 'images')
    depth_folder = os.path.join(scan_folder, 'depths')
    conf_folder = os.path.join(scan_folder, 'confidences')
    cam_folder = os.path.join(scan_folder, 'cams')
    
    all_points =
    all_colors =
    
    # Assuming DTU format with 49 views
    for ref_view in range(49):
        img_path = os.path.join(img_folder, f'{ref_view:08d}.jpg')
        if not os.path.exists(img_path): continue
            
        ref_depth = cv2.imread(os.path.join(depth_folder, f'{ref_view:08d}.pfm'), -1)
        ref_conf = cv2.imread(os.path.join(conf_folder, f'{ref_view:08d}.pfm'), -1)
        ref_img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        ref_intr, ref_extr = read_camera_parameters(os.path.join(cam_folder, f'{ref_view:08d}_cam.txt'))
        
        # 1. Strict Photometric Filter
        photo_mask = ref_conf > prob_threshold
        
        # 2. Strict Geometric Bounding Filter
        valid_depth_mask = (ref_depth >= 425.0) & (ref_depth <= 935.0)
        final_mask = photo_mask & valid_depth_mask
        
        clean_depth = ref_depth * final_mask
        points_3d = project_camera_to_world(clean_depth, ref_intr, ref_extr)
        
        valid_y, valid_x = np.where(final_mask)
        colors = ref_img[valid_y, valid_x, :]
        
        all_points.append(points_3d)
        all_colors.append(colors)
        
    print("Aggregating multi-view points...")
    all_points = np.vstack(all_points)
    all_colors = np.vstack(all_colors)
    
    # 3. Statistical Outlier Removal (Removes the floating noise seen in MeshLab)
    print("Applying Statistical Outlier Removal (SOR) to clear fuzzy blobs...")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors / 255.0)
    
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    clean_pcd = pcd.select_by_index(ind)
    
    o3d.io.write_point_cloud(out_path, clean_pcd)
    print(f"Clean Point Cloud successfully saved to: {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan_folder', type=str, required=True, help="Folder containing your network's predicted.pfm files")
    parser.add_argument('--out', type=str, required=True, help="Output path for the clean.ply file")
    args = parser.parse_args()
    
    generate_clean_pointcloud(args.scan_folder, args.out)