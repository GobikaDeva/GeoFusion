import numpy as np
import open3d as o3d

def calculate_mvs_metrics(pred_path, gt_path):
    # 1. Load the clouds
    pred_pc = o3d.io.read_point_cloud(pred_path)
    gt_pc = o3d.io.read_point_cloud(gt_path)

    # 2. Accuracy (Acc.): Mean distance from Predicted points to GT surface
    # Represents how "correct" the reconstructed points are.
    dists_to_gt = pred_pc.compute_point_cloud_distance(gt_pc)
    accuracy = np.mean(dists_to_gt)

    # 3. Completeness (Comp.): Mean distance from GT points to Predicted surface
    # Represents how much of the actual scene was successfully reconstructed.
    dists_to_pred = gt_pc.compute_point_cloud_distance(pred_pc)
    completeness = np.mean(dists_to_pred)

    # 4. Overall: The mean of Accuracy and Completeness
    overall = (accuracy + completeness) / 2.0

    print(f"{'Method':<20} | {'Acc.':<7} | {'Comp.':<7} | {'Overall':<7}")
    print("-" * 50)
    print(f"{'GeoFusionNet (Ours)':<20} | {accuracy:.3f} | {completeness:.3f} | {overall:.3f}")

    return accuracy, completeness, overall

# Execute evaluation
# Replace these paths with your actual file locations
calculate_mvs_metrics(
    pred_path="C:/Research/Work/GeoFusion/reconstruction_scan3_train.ply", 
    gt_path="C:/Research/Work/GeoFusion/dataset/Points/Points/stl/stl005_total.ply"
)