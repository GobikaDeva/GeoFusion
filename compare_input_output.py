import matplotlib.pyplot as plt
import cv2
import sys

input_img = sys.argv[1]   # DTU image
render_img = sys.argv[2]  # your rendered ply image

# -----------------------------
# LOAD IMAGES
# -----------------------------
img1 = cv2.imread(input_img)
img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)

img2 = cv2.imread(render_img)
img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

# -----------------------------
# PLOT SIDE BY SIDE
# -----------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

ax[0].imshow(img1)
ax[0].set_title("Input Image (DTU)")
ax[0].axis("off")

ax[1].imshow(img2)
ax[1].set_title("GeoFusion Reconstruction")
ax[1].axis("off")

plt.tight_layout()

out_file = "comparison.png"
plt.savefig(out_file, dpi=300)

print("Saved:", out_file)