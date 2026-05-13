# -*- coding: utf-8 -*-
import os, glob, torch, cv2, numpy as np
from tqdm import tqdm
from models.network import GeoFusionNet

# -------------------------
# Utils
# -------------------------

def read_scan_list(list_file):
    with open(list_file) as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def find_images(scan_path):
    patterns = ["rect_*_3_r5000.png", "rect_*_3_*.png", "*.png"]
    for pattern in patterns:
        files = sorted(glob.glob(os.path.join(scan_path, pattern)))
        if len(files) > 0: return files
    return []

def load_image(path, scale):
    img = cv2.imread(path)
    if img is None: return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)

def load_camera(cam_file):
    if not os.path.exists(cam_file): return None, None
    try:
        with open(cam_file, "r") as f:
            lines = f.readlines()
        def get_vals(line):
            return [float(v) for v in line.strip().split() if v.replace('.','',1).replace('-','',1).isdigit()]
        ext = []
        for i in range(1, 5):
            ext.append(get_vals(lines[i])[:4])
        ext = np.array(ext, dtype=np.float32)
        intrin = []
        for i in range(7, 10):
            intrin.append(get_vals(lines[i])[:3])
        intrin = np.array(intrin, dtype=np.float32)
        return intrin, ext
    except Exception:
        return None, None

def load_pairs(pair_file):
    pairs = {}
    with open(pair_file) as f:
        lines = f.readlines()
        num_view = int(lines[0].strip())
        for i in range(num_view):
            ref_view = int(lines[2*i+1].strip())
            src_info = lines[2*i+2].strip().split()
            pairs[ref_view] = [int(src_info[j]) for j in range(1, 2*int(src_info[0]), 2)]
    return pairs

def depth_to_world(depth, K, E):
    depth = np.nan_to_num(depth)
    if np.mean(depth) < 10.0:
        depth *= 1000.0
    h, w = depth.shape
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    xs, ys, zs = xs.reshape(-1), ys.reshape(-1), depth.reshape(-1)
    mask = zs > 1.0
    if not np.any(mask): return np.zeros((0, 3)), mask
    xs, ys, zs = xs[mask], ys[mask], zs[mask]
    pts = np.stack([xs, ys, np.ones_like(xs)], axis=0)
    pts = np.linalg.inv(K) @ pts * zs
    R, t = E[:3, :3], E[:3, 3].reshape(3, 1)
    pts_world = R.T @ (pts - t)
    return pts_world.T, mask

# -------------------------
# Main
# -------------------------

def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    
    model = GeoFusionNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    scan_list = read_scan_list(args.list_file)
    pair_file = os.path.join(args.data_path, "Cameras", "pair.txt")
    pairs = load_pairs(pair_file)

    for scan in scan_list:
        folder = scan if scan.endswith("_train") else f"{scan}_train"
        scan_path = os.path.join(args.data_path, "Rectified", folder)
        if not os.path.exists(scan_path):
            scan_path = os.path.join(args.data_path, "Rectified", scan.replace("_train",""))

        print(f"\n[INFO] Processing {scan}")
        img_files = find_images(scan_path)
        if not img_files: continue

        cam_path = os.path.join(args.data_path, "Cameras", "train")
        all_pts, all_cols = [], [] # <--- VARIABLE INITIALIZED AS all_cols

        with torch.no_grad():
            for ref_view in tqdm(pairs, desc=f"Scanning"):
                if ref_view >= len(img_files): continue
                
                view_ids = [ref_view] + pairs[ref_view][:args.n_views - 1]
                imgs, Ks, Es = [], [], []
                
                for idx in view_ids:
                    img = load_image(img_files[idx], args.img_scale)
                    cam_file = os.path.join(cam_path, f"{idx:08d}_cam.txt")
                    K, E = load_camera(cam_file)
                    if img is None or K is None: continue
                    imgs.append(img); Ks.append(torch.from_numpy(K).float()); Es.append(torch.from_numpy(E).float())

                if len(imgs) < args.n_views: continue

                imgs_tensor = torch.stack(imgs).unsqueeze(0).to(device)
                geo_priors = torch.mean(imgs_tensor, dim=2, keepdim=True) # 1-channel fix

                batch = {
                    "imgs": imgs_tensor,
                    "geo_priors": geo_priors,
                    "intrinsics": torch.stack(Ks).unsqueeze(0).to(device),
                    "extrinsics": torch.stack(Es).unsqueeze(0).to(device),
                    "depth_values": torch.linspace(425, 935, 192).unsqueeze(0).to(device)
                }

                with torch.amp.autocast("cuda"):
                    out = model(batch)

                depth = out["depth"].squeeze().cpu().numpy()
                pts, mask = depth_to_world(depth, Ks[0].numpy(), Es[0].numpy())
                
                if pts.shape[0] > 0:
                    h_d, w_d = depth.shape
                    ref_img = cv2.resize(imgs[0].permute(1, 2, 0).numpy(), (w_d, h_d))
                    all_pts.append(pts)
                    all_cols.append(ref_img.reshape(-1, 3)[mask]) # <--- FIXED VARIABLE NAME

        if not all_pts:
            print(f"[CRITICAL] Empty point cloud for {scan}.")
            continue

        f_pts = np.concatenate(all_pts, 0)
        f_cols = np.concatenate(all_cols, 0)
        
        ply_name = f"fused_{scan.replace('_train', '')}.ply"
        with open(ply_name, "w") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(f_pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for p, c in zip(f_pts, f_cols):
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0]*255)} {int(c[1]*255)} {int(c[2]*255)}\n")
        print(f"[SUCCESS] Saved {ply_name}. Points: {len(f_pts)}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--list_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--img_scale", type=float, default=0.5)
    parser.add_argument("--n_views", type=int, default=3)
    test(parser.parse_args())