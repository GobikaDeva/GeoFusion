import os
import torch
import numpy as np
import cv2
import argparse
import torch.nn.functional as F
from models.network import GeoFusionNet

# 1. DEFINE LOAD_CAM FIRST
def load_cam(file, interval_scale=1.06):
    if not os.path.exists(file):
        raise FileNotFoundError(f"Camera file missing: {file}")
    with open(file) as f:
        words = f.read().split()
    extrinsic = np.array(words[1:17], dtype=np.float32).reshape(4, 4)
    intrinsic = np.array(words[18:27], dtype=np.float32).reshape(3, 3)
    depth_min = float(words[27])
    depth_interval = float(words[28]) * interval_scale
    return intrinsic, extrinsic, depth_min, depth_interval

# 2. DEFINE SAVE_PLY
def save_ply(points, colors, filename):
    if len(points) == 0:
        print("\n[EMPTY] No points reconstructed! Try lowering --conf_thresh.")
        return
    with open(filename, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    print(f"\n[SUCCESS] Saved {len(points)} points to {filename}")

# 3. DEFINE CONSISTENCY CHECK
def check_geometric_consistency(ref_depth, ref_intr, ref_extr, src_depth, src_intr, src_extr, thres_dist=0.003):
    h, w = ref_depth.shape
    y, x = np.where(ref_depth > 0)
    z = ref_depth[y, x]
    pts_homo = np.vstack((x, y, np.ones_like(x))) * z
    pts_cam = np.linalg.inv(ref_intr) @ pts_homo
    pts_world = np.linalg.inv(ref_extr) @ np.vstack((pts_cam, np.ones((1, pts_cam.shape[1]))))
    pts_src_cam = src_extr @ pts_world
    pts_src_pix = src_intr @ pts_src_cam[:3]
    src_x = (pts_src_pix[0] / (pts_src_pix[2] + 1e-7))
    src_y = (pts_src_pix[1] / (pts_src_pix[2] + 1e-7))
    mask = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
    curr_src_x = src_x[mask].astype(np.int32)
    curr_src_y = src_y[mask].astype(np.int32)
    src_z_actual = src_depth[curr_src_y, curr_src_x]
    src_z_reproj = pts_src_cam[2, mask]
    dist_diff = np.abs(src_z_reproj - src_z_actual)
    consistent_mask = np.zeros(len(x), dtype=bool)
    consistent_mask[mask] = dist_diff < thres_dist
    return consistent_mask

# 4. MAIN TEST FUNCTION
def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GeoFusionNet().to(device)
    
    print(f"[LOAD] Loading weights from {args.checkpoint}...")
    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        ckpt = ckpt['model_state_dict']
    model.load_state_dict(ckpt, strict=False)
    model.eval()

    pair_file = os.path.join(args.data_path, 'Cameras', 'pair.txt')
    with open(pair_file) as f:
        num_viewpoint = int(f.readline())
        pair_data = []
        for _ in range(num_viewpoint):
            line = f.readline().rstrip()
            if not line: break
            ref_view = int(line)
            src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]
            pair_data.append((ref_view, src_views))

    all_points, all_colors = [], []

    with torch.no_grad():
        for ref_view, src_views in pair_data:
            view_ids = [ref_view] + src_views[:args.n_views - 1]
            depth_maps, views_data = [], []
            cluster_imgs, cluster_intr, cluster_extr = [], [], []
            
            for v_idx, vid in enumerate(view_ids):
                img_path = os.path.join(args.data_path, 'Rectified', args.scan, f'rect_{vid+1:03d}_3_r5000.png')
                if not os.path.exists(img_path):
                    img_path = img_path.replace('_3_r5000.png', '_max.png')
                if not os.path.exists(img_path): continue

                cam_file = os.path.join(args.data_path, 'Cameras', f'{vid:08d}_cam.txt')
                intr, extr, d_min, d_int = load_cam(cam_file) # Successfully calls load_cam
                
                extr[:3, 3] /= 1000.0
                d_min /= 1000.0; d_int /= 1000.0

                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w = img.shape[:2]
                new_h, new_w = int(h * args.img_scale), int(w * args.img_scale)
                
                img_resized = cv2.resize(img, (new_w, new_h)).astype(np.float32) / 255.0
                img_t = torch.from_numpy(img_resized).permute(2, 0, 1)
                scaled_intr = intr.copy(); scaled_intr[0:2, :] *= args.img_scale

                cluster_imgs.append(img_t)
                cluster_intr.append(torch.from_numpy(scaled_intr).float())
                cluster_extr.append(torch.from_numpy(extr).float())
                views_data.append({'intr': scaled_intr, 'extr': extr, 'img': img, 'd_min': d_min, 'd_int': d_int})

            if len(cluster_imgs) < args.n_views: continue

            for v_idx in range(len(cluster_imgs)):
                indices = [(v_idx + i) % len(cluster_imgs) for i in range(args.n_views)]
                batch_imgs = torch.stack([cluster_imgs[i] for i in indices]).unsqueeze(0).to(device)
                batch_intr = torch.stack([cluster_intr[i] for i in indices]).unsqueeze(0).to(device)
                batch_extr = torch.stack([cluster_extr[i] for i in indices]).unsqueeze(0).to(device)
                
                d_min_v = views_data[v_idx]['d_min']
                d_int_v = views_data[v_idx]['d_int']
                depth_vals = torch.arange(0, 192, device=device).float() * d_int_v + d_min_v

                batch = {
                    "imgs": batch_imgs,
                    "intrinsics": batch_intr,
                    "extrinsics": batch_extr,
                    "geo_priors": torch.zeros((1, args.n_views, 1, new_h, new_w)).to(device),
                    "depth_values": depth_vals.unsqueeze(0)
                }

                out = model(batch)
                depth_map = F.interpolate(out["depth"].unsqueeze(1), size=(new_h, new_w), mode='nearest').squeeze().cpu().numpy()
                conf_map = F.interpolate(out["confidence"].unsqueeze(1), size=(new_h, new_w), mode='bilinear').squeeze().cpu().numpy()
                
                depth_maps.append(depth_map)
                views_data[v_idx]['conf'] = conf_map

            ref_depth, ref_info = depth_maps[0], views_data[0]
            conf_mask = ref_info['conf'] >= args.conf_thresh 
            
            agreement_count = np.zeros(ref_depth.shape)
            for i in range(1, len(depth_maps)):
                consistent = check_geometric_consistency(
                    ref_depth, ref_info['intr'], ref_info['extr'],
                    depth_maps[i], views_data[i]['intr'], views_data[i]['extr']
                )
                agreement_count += consistent.reshape(ref_depth.shape)

            final_mask = conf_mask
            if args.use_fusion:
                final_mask = conf_mask & (agreement_count >= 1)

            y, x = np.where(final_mask)
            z = ref_depth[final_mask]
            
            if len(z) == 0:
                print(f"Ref View {ref_view}: 0 points. Max Conf: {np.max(ref_info['conf']):.4f}")
                continue

            pts_homo = np.vstack((x, y, np.ones_like(x))) * z
            pts_world = (np.linalg.inv(ref_info['extr']) @ np.vstack((np.linalg.inv(ref_info['intr']) @ pts_homo, np.ones((1, len(z))))))[:3].T
            bbox_mask = (np.abs(pts_world[:, 0]) < 1.5) & (np.abs(pts_world[:, 1]) < 1.5) & (np.abs(pts_world[:, 2]) < 1.5)
            
            color_img = cv2.resize(ref_info['img'], (new_w, new_h))
            all_points.extend(pts_world[bbox_mask].tolist())
            all_colors.extend(color_img[final_mask][bbox_mask].tolist())
            print(f"Ref View {ref_view}: {len(pts_world[bbox_mask])} points.")

    save_ply(all_points, all_colors, f"reconstruction_{args.scan}.ply")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--scan', type=str, default='scan3_train')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--conf_thresh', type=float, default=0.1)
    parser.add_argument('--img_scale', type=float, default=0.5)
    parser.add_argument('--n_views', type=int, default=3)
    parser.add_argument('--use_fusion', action='store_true')
    args = parser.parse_args()
    test(args)