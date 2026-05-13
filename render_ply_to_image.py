import numpy as np
import sys
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt


# -----------------------------
# PLY READER (simple ASCII)
# -----------------------------
def read_ply_xyz(path):
    points = []

    with open(path, "r") as f:
        lines = f.readlines()

    # find end of header
    header_end = 0
    for i, line in enumerate(lines):
        if line.strip() == "end_header":
            header_end = i + 1
            break

    for line in lines[header_end:]:
        vals = line.strip().split()
        if len(vals) >= 3:
            points.append([float(vals[0]), float(vals[1]), float(vals[2])])

    return np.array(points, dtype=np.float32)


# -----------------------------
# INPUT
# -----------------------------
ply_file = sys.argv[1]
print("Loading:", ply_file)

pts = read_ply_xyz(ply_file)
print("Total points:", len(pts))

if len(pts) == 0:
    raise ValueError("Empty point cloud")

# -----------------------------
# SUBSAMPLE (VERY IMPORTANT)
# -----------------------------
MAX_POINTS = 200000

if len(pts) > MAX_POINTS:
    idx = np.random.choice(len(pts), MAX_POINTS, replace=False)
    pts = pts[idx]

# -----------------------------
# NORMALIZE (important for stable view)
# -----------------------------
center = np.mean(pts, axis=0)
pts = pts - center

scale = np.max(np.linalg.norm(pts, axis=1))
pts = pts / scale

# -----------------------------
# 3D PLOT (fixed view)
# -----------------------------
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    pts[:, 0],
    pts[:, 1],
    pts[:, 2],
    s=0.05,
    c='black',
    alpha=0.8
)

# FIXED CAMERA VIEW (important for paper consistency)
ax.view_init(elev=15, azim=45)

ax.set_axis_off()

# equal aspect (important)
ax.set_box_aspect([1, 1, 1])

out_img = ply_file.replace(".ply", "_render.png")

plt.savefig(out_img, dpi=300, bbox_inches='tight', pad_inches=0)

print("Saved:", out_img)