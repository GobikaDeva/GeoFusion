import os
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["OPEN3D_CPU_RENDERING"] = "true"
import numpy as np
import sys

from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use('Agg')   # ? headless-safe backend
import matplotlib.pyplot as plt

ply_file = sys.argv[1]

print("Loading:", ply_file)

# -----------------------------
# Read PLY
# -----------------------------
def read_ply(path):
    points = []

    with open(path, "r") as f:
        lines = f.readlines()

    header_end = 0
    for i, l in enumerate(lines):
        if l.strip() == "end_header":
            header_end = i + 1
            break

    for l in lines[header_end:]:
        parts = l.strip().split()
        if len(parts) >= 3:
            points.append([float(parts[0]), float(parts[1]), float(parts[2])])

    return np.array(points)

pts = read_ply(ply_file)

print("Points:", len(pts))

# -----------------------------
# SAMPLE (IMPORTANT for speed)
# -----------------------------
if len(pts) > 200000:
    idx = np.random.choice(len(pts), 200000, replace=False)
    pts = pts[idx]

# -----------------------------
# PLOT
# -----------------------------
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
           s=0.1, c='gray')

ax.set_axis_off()

out_img = ply_file.replace(".ply", "_render.png")

plt.savefig(out_img, dpi=300, bbox_inches='tight')

print("Saved:", out_img)