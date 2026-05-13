import numpy as np
import open3d as o3d
from scipy.spatial import KDTree

def evaluate_dtu(pred_ply_path, gt_pc_path, mask_path):
    # 1. Load Point Clouds
    pred_pc = o3d.io.read_point_cloud(pred_ply_path)
    gt_pc = o3d.io.read_point_cloud(gt_pc_path)
    
    # 2. Metric Scaling (CRITICAL FIX)
    # If your model outputs meters, multiply by 1000 to get millimeters
    # points = np.asarray(pred_pc.points) * 1000 
    # pred_pc.points = o3d.utility.Vector3dVector(points)

    # 3. Apply Official Masks 
    # This removes background/table noise that inflates error
    pred_pc = filter_by_mask(pred_pc, mask_path)
    gt_pc = filter_by_mask(gt_pc, mask_path)

    # 4. Calculate Accuracy (Pred -> GT)
    # Distance from each predicted point to the nearest GT point
    gt_tree = KDTree(np.asarray(gt_pc.points))
    dist_acc, _ = gt_tree.query(np.asarray(pred_pc.points))
    accuracy = np.mean(dist_acc)

    # 5. Calculate Completeness (GT -> Pred)
    # Distance from each GT point to the nearest predicted point
    pred_tree = KDTree(np.asarray(pred_pc.points))
    dist_comp, _ = pred_tree.query(np.asarray(gt_pc.points))
    completeness = np.mean(dist_comp)

    # 6. Overall Error 
    overall = (accuracy + completeness) / 2
    
    return accuracy, completeness, overall