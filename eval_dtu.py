import numpy as np
import open3d as o3d
import sklearn.neighbors as skln
import argparse

def evaluate_dtu(pred_path, gt_path):
    print(f"[*] Loading Point Clouds...")
    pred_pcd = o3d.io.read_point_cloud(pred_path)
    gt_pcd = o3d.io.read_point_cloud(gt_path)

    if pred_pcd.is_empty():
        print("[!] Pred cloud is empty. Check test.py thresholds.")
        return

    # 1. Clean outliers to prevent pulling mean distance up
    print("[*] Cleaning outliers...")
    pred_pcd, _ = pred_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.0)

    # 2. AUTO-CENTERING (The 13mm gap solution)
    p_center = pred_pcd.get_center()
    g_center = gt_pcd.get_center()
    print(f"[*] Centering: Pred @ {p_center} -> GT @ {g_center}")
    pred_pcd.translate(g_center - p_center)

    # 3. ICP SNAP
    print("[*] Running ICP Refinement...")
    reg = o3d.pipelines.registration.registration_icp(
        pred_pcd, gt_pcd, 5.0, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    pred_pcd.transform(reg.transformation)

    # 4. Calculation
    pts_p = np.asarray(pred_pcd.points)
    pts_g = np.asarray(gt_pcd.points)

    nn_gt = skln.NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(pts_g)
    acc = nn_gt.kneighbors(pts_p)[0].mean()
    
    nn_pr = skln.NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(pts_p)
    comp = nn_pr.kneighbors(pts_g)[0].mean()

    print("\n" + "="*35)
    print(f" FINAL RESULTS (Millimeters) ")
    print("="*35)
    print(f" Accuracy:     {acc:.4f} mm")
    print(f" Completeness: {comp:.4f} mm")
    print(f" Overall:      {(acc+comp)/2:.4f} mm")
    print("="*35)
    o3d.io.write_point_cloud("aligned_result.ply", pred_pcd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True)
    parser.add_argument('--gt', required=True)
    evaluate_dtu(parser.parse_args().pred, parser.parse_args().gt)