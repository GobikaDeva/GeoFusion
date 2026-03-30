import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from PIL import Image
import re
import glob

# -------------------------------
# PFM Loader
# -------------------------------
def read_pfm(path):
    with open(path, 'rb') as file:
        header = file.readline().decode('latin-1').rstrip()
        color = True if header == 'PF' else False

        dim_line = file.readline().decode('latin-1').strip()
        dims = re.findall(r'\d+', dim_line)
        if len(dims)!= 2:
            raise ValueError(f"Malformed PFM header in {path}")

        width, height = map(int, dims)

        scale = float(file.readline().decode('latin-1').strip())
        endian = '<' if scale < 0 else '>'

        data = np.fromfile(file, endian + 'f')
        shape = (height, width, 3) if color else (height, width)

        return np.flipud(np.reshape(data, shape)), abs(scale)

# -------------------------------
# Camera Loader
# -------------------------------
def load_cam(file, interval_scale=1.06):
    with open(file) as f:
        words = f.read().split()

    extrinsic = np.array(words[1:17], dtype=np.float32).reshape((4, 4))
    intrinsic = np.array(words[18:27], dtype=np.float32).reshape((3, 3))

    # Correctly extracts the float values using their specific indices
    depth_min = float(words.__getitem__(27))
    depth_interval = float(words.__getitem__(28)) * interval_scale

    return intrinsic, extrinsic, depth_min, depth_interval

# -------------------------------
# DTU Dataset
# -------------------------------
class DTUDataset(Dataset):
    def __init__(self, root_dir, list_file, mode='train',
                 n_views=3, img_scale=0.25, data_scale='mid'):

        self.root_dir = root_dir
        self.n_views = n_views
        self.img_scale = img_scale
        self.data_scale = data_scale

        if not os.path.exists(list_file):
            raise FileNotFoundError(f"List file missing: {list_file}")

        with open(list_file, 'r') as f:
            scans = [line.strip() for line in f.readlines() if line.strip()]

        self.metas = []
        pair_file = os.path.join(self.root_dir, 'Cameras', 'pair.txt')
        
        if not os.path.exists(pair_file):
            raise FileNotFoundError(f"Missing pair.txt at {pair_file}. View selection requires this file!")

        # Parse DTU pair.txt format
        with open(pair_file) as f:
            num_viewpoint = int(f.readline())
            pair_data = []
            for _ in range(num_viewpoint):
                ref_view = int(f.readline().rstrip())
                # The source views and their scores are alternating in the file
                src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]
                pair_data.append((ref_view, src_views))

        # Build meta list using only the BEST overlapping source views
        for scan in scans:
            for ref_view, src_views in pair_data:
                # Pick top N-1 source views that have the highest overlap scores
                selected_src_views = src_views[:self.n_views - 1]
                self.metas.append((scan, ref_view, selected_src_views))

        print(f" {mode} initialized with {len(self.metas)} samples.")

    def __len__(self):
        return len(self.metas)

    # -------------------------------
    # Image Loader
    # -------------------------------
    def read_img(self, filename):
        if not os.path.exists(filename):
            alt = filename.replace('_3_r5000.png', '_max.png')
            filename = alt if os.path.exists(alt) else filename

        if not os.path.exists(filename):
            folder = os.path.dirname(filename)
            fallback = glob.glob(os.path.join(folder, "*.png"))
            if fallback:
                filename = fallback
            else:
                raise FileNotFoundError(f"Image not found: {filename}")

        img = Image.open(filename)
        
        # Ensure consistent 3-channel RGB
        if img.mode!= "RGB":
            img = img.convert("RGB")
            
        w, h = img.size

        img = img.resize(
            (int(w * self.img_scale), int(h * self.img_scale)),
            Image.BILINEAR
        )

        return np.array(img, dtype=np.float32) / 255.0

    # -------------------------------
    # Depth Prior
    # -------------------------------
    def generate_simulated_prior(self, depth_path, height, width):
        if os.path.exists(depth_path):
            try:
                depth_gt, _ = read_pfm(depth_path)
                
                # Depth is geometry. Linear interpolation creates fake geometry
                # by blending foreground and background. Must use NEAREST.
                depth_small = cv2.resize(depth_gt, (width, height),
                                         interpolation=cv2.INTER_NEAREST)
                                         
                return torch.from_numpy(depth_small).float().unsqueeze(0)
            except:
                pass

        return torch.zeros((1, height, width), dtype=torch.float32)

    # -------------------------------
    # Main Loader
    # -------------------------------
    def __getitem__(self, idx):
        scan_folder, ref_view, src_views = self.metas[idx]

        # Handle naming mismatch
        rect_root = os.path.join(self.root_dir, 'Rectified', scan_folder)
        if not os.path.exists(rect_root):
            short_name = scan_folder.replace('_train', '')
            if os.path.exists(os.path.join(self.root_dir, 'Rectified', short_name)):
                scan_folder = short_name

        view_ids = [ref_view] + src_views

        imgs = []
        intrinsics = []
        extrinsics = []
        geo_priors = []
        depth_values = None

        scale_factor = 1.0 / 200.0 if self.data_scale == 'mid' else 1.0

        for i, vid in enumerate(view_ids):

            img_filename = os.path.join(
                self.root_dir, 'Rectified', scan_folder,
                f'rect_{vid+1:03d}_3_r5000.png'
            )

            cam_filename = os.path.join(
                self.root_dir, 'Cameras',
                f'{vid:08d}_cam.txt'
            )

            depth_filename = os.path.join(
                self.root_dir, 'Depths', scan_folder,
                f'depth_map_{vid:04d}.pfm'
            )

            intrinsic, extrinsic, d_min, d_int = load_cam(cam_filename)

            # ---- scale ----
            extrinsic[:3, 3] *= scale_factor
            d_min *= scale_factor
            d_int *= scale_factor

            # ---- resize intrinsics ----
            intrinsic[0:2, :] *= self.img_scale

            img = self.read_img(img_filename)
            H, W = img.shape[:2]

            if i == 0:
                depth_values = (
                    torch.arange(0, 192, dtype=torch.float32) * d_int + d_min
                )

            imgs.append(torch.from_numpy(img).permute(2, 0, 1))
            intrinsics.append(torch.from_numpy(intrinsic).float())
            extrinsics.append(torch.from_numpy(extrinsic).float())

            prior = self.generate_simulated_prior(
                depth_filename, H, W
            ) * scale_factor

            geo_priors.append(prior)

        return {
            "imgs": torch.stack(imgs),
            "intrinsics": torch.stack(intrinsics),
            "extrinsics": torch.stack(extrinsics),
            "geo_priors": torch.stack(geo_priors),
            "depth_values": depth_values
        }