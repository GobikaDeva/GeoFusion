import open3d as o3d
import sys

ply_file = sys.argv[1]

pcd = o3d.io.read_point_cloud(ply_file)

print("Loaded:", ply_file)
print("Points:", len(pcd.points))

o3d.visualization.draw_geometries([pcd])