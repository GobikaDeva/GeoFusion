import open3d as o3d
import argparse

def clean(input_path, output_path):
    print(f"[*] Cleaning {input_path}...")
    pcd = o3d.io.read_point_cloud(input_path)
    
    # nb_neighbors: Number of neighbors to analyze for each point
    # std_ratio: Standard deviation multiplier (lower = more aggressive cleaning)
    pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=40, std_ratio=0.8)
    
    o3d.io.write_point_cloud(output_path, pcd_clean)
    print(f"[SUCCESS] Cleaned cloud saved to {output_path} ({len(pcd_clean.points)} points remaining)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default="reconstruction_scan3_CLEANED.ply")
    args = parser.parse_args()
    clean(args.input, args.output)