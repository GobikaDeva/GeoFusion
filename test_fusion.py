import os
import torch
import numpy as np
import cv2
import argparse
import torch.nn.functional as F
from models.network import GeoFusionNet

def load_cam(file, interval_scale=1.06):
    with open(file) as f:
        words = f.read().split()
    extrinsic = np.array(words[1:17], dtype=np.float32).reshape(4, 4)
    intrinsic = np.array(words[18:27], dtype=np.float32).reshape(3, 3)
    return intrinsic, extrinsic, float(words[27]), float(words[28]) * interval_scale

def save_ply(points, colors, filename):
    if len(points) == 0: 
        print("[ERROR] No points survived filtering. Try lowering --conf_thresh.")
        return
    points, colors = np.array(points), np.array(colors)
    with open(filename, 'w') as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    print(f"\n[SUCCESS] Saved {len(points)} points to {filename}")

def check_consistency(ref_v, src_v, ref_depth, src_depth, dist_thresh=1.0, ncc_thresh=0.8):
    h, w = ref_depth.shape
    y, x = np.where(ref_depth > 0)
    z = ref_depth[y, x]

    # Re-project Ref to Src
    pts_cam = np.linalg.inv(ref_v['intr']) @ (np.vstack((x, y, np.ones_like(x))) * z)
    pts_world = np.linalg.inv(ref_v['extr']) @ np.vstack((pts_cam, np.ones((1, pts_cam.shape[1]))))
    pts_src_cam = src_v['extr'] @ pts_world
    pts_src_pix = src_v['intr'] @ pts_src_cam[:3]
    
    sx = pts_src_pix[0] / (pts_src_pix[2] + 1e-7)
    sy = pts_src_pix[1] / (pts_src_pix[2] + 1e-7)

    # Valid projection mask (with patch border for NCC)
    mask = (sx >= 2) & (sx < w-2) & (sy >= 2) & (sy < h-2)
    curr_x, curr_y = sx[mask].astype(np.int32), sy[mask].astype(np.int32)
    
    # 1. Geometric Check
    dist_diff = np.abs(pts_src_cam[2, mask] - src_depth[curr_y, curr_x])
    geo_valid = dist_diff < dist_thresh

    # 2. Photometric Check (NCC)
    ref_g = cv2.cvtColor(ref_v['img'], cv2.COLOR_RGB2GRAY).astype(np.float32)
    src_g = cv2.cvtColor(src_v['img'], cv2.COLOR_RGB2GRAY).astype(np.float32)
    
    final_indices = []
    valid_indices_in_yx = np.where(mask)[0]
    
    for i, idx in enumerate(valid_indices_in_yx):
        if geo_valid[i]:
            # 5x5 Patch correlation
            r_p = ref_g[y[idx]-2:y[idx]+3, x[idx]-2:x[idx]+3]
            s_p = src_g[curr_y[i]-2:curr_y[i]+3, curr_x[i]-2:curr_x[i]+3]
            r_p = (r_p - np.mean(r_p)) / (np.std(r_p) + 1e-5)
            s_p = (s_p - np.mean(s_p)) / (np.std(s_p) + 1e-5)
            if np.mean(r_p * s_p) > ncc_thresh:
                final_indices.append(idx)
    return final_indices

def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GeoFusionNet().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt, strict=False)
    model.eval()

    with open(os.path.join(args.data_path, 'Cameras', 'pair.txt')) as f:
        num_viewpoint = int(f.readline())
        pair_data = [(int(f.readline().strip()), [int(x) for x in f.readline().split()[1::2]]) for _ in range(num_viewpoint)]

    all_depths, all_info = {}, {}

    print("--- Phase 1: Inference ---")
    with torch.no_grad():
        for ref_view, src_views in pair_data:
            v_ids = [ref_view] + src_views[:args.n_views - 1]
            imgs, intrs, extrs = [], [], []
            
            for vid in v_ids:
                cam_path = os.path.join(args.data_path, 'Cameras', f'{vid:08d}_cam.txt')
                # Flexible path checking for different DTU versions
                img_path = None
                for suffix in ['_3_r5000.png', '_max.png', '.png']:
                    p = os.path.join(args.data_path, 'Rectified', args.scan, f'rect_{vid+1:03d}{suffix}')
                    if os.path.exists(p):
                        img_path = p
                        break
                
                if img_path is None: continue

                intr, extr, d_min, d_int = load_cam(cam_path)
                raw_img = cv2.imread(img_path)
                img = cv2.resize(cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB), None, fx=args.img_scale, fy=args.img_scale)
                intr[0:2, :] *= args.img_scale
                
                imgs.append(torch.from_numpy(img.astype(np.float32)/255.0).permute(2,0,1))
                intrs.append(torch.from_numpy(intr)); extrs.append(torch.from_numpy(extr))
                if vid == ref_view: all_info[vid] = {'intr': intr, 'extr': extr, 'img': img, 'd_min': d_min, 'd_int': d_int}

            if len(imgs) < args.n_views: continue

            batch = {
                "imgs": torch.stack(imgs).unsqueeze(0).to(device),
                "intrinsics": torch.stack(intrs).unsqueeze(0).to(device),
                "extrinsics": torch.stack(extrs).unsqueeze(0).to(device),
                "geo_priors": torch.zeros((1, args.n_views, 1, img.shape[0], img.shape[1])).to(device),
                "depth_values": (torch.arange(0, 192, device=device).float() * d_int + d_min).unsqueeze(0)
            }
            out = model(batch)
            all_depths[ref_view] = F.interpolate(out["depth"][:, 0:1], size=img.shape[:2], mode='nearest').squeeze().cpu().numpy()
            all_info[ref_view]['conf'] = F.interpolate(out["confidence"][:, 0:1], size=img.shape[:2], mode='bilinear').squeeze().cpu().numpy()
            print(f"Processed View {ref_view}", end="\r")

    print("\n--- Phase 2: Multi-View Fusion ---")
    p_final, c_final = [], []
    for ref_view, src_views in pair_data:
        if ref_view not in all_depths: continue
        ref_d, ref_v = all_depths[ref_view], all_info[ref_view]
        consistent_map = np.zeros(ref_d.shape)
        
        for svid in src_views[:3]: # Check top 3 neighbors
            if svid not in all_depths: continue
            valid_idx = check_consistency(ref_v, all_info[svid], ref_d, all_depths[svid])
            if valid_idx:
                y_v, x_v = np.unravel_index(valid_idx, ref_d.shape)
                consistent_map[y_v, x_v] += 1

        mask = (ref_v['conf'] > args.conf_thresh) & (consistent_map >= 2)
        y, x = np.where(mask); z = ref_d[mask]
        
        if len(z) > 0:
            pts_cam = np.linalg.inv(ref_v['intr']) @ (np.vstack((x, y, np.ones_like(x))) * z)
            pts_world = (np.linalg.inv(ref_v['extr']) @ np.vstack((pts_cam, np.ones((1, len(z))))))[:3].T
            p_final.extend(pts_world.tolist()); c_final.extend(ref_v['img'][y, x].tolist())

    save_ply(p_final, c_final, f"fused_{args.scan}.ply")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--scan', type=str, default='scan1')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--conf_thresh', type=float, default=0.5)
    parser.add_argument('--img_scale', type=float, default=1.0)
    parser.add_argument('--n_views', type=int, default=5)
    test(parser.parse_args())