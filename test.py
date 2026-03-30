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
    # depth_min, depth_interval
    return intrinsic, extrinsic, float(words[27]), float(words[28]) * interval_scale

def save_ply(points, colors, filename):
    if len(points) == 0: 
        print("[ERROR] No points to save.")
        return
    points = np.array(points)
    colors = np.array(colors)
    with open(filename, 'w') as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    print(f"\n[SUCCESS] Saved {len(points)} points to {filename}")

def check_geometric_consistency(ref_depth, ref_intr, ref_extr, src_depth, src_intr, src_extr, thres_dist=1.0):
    h, w = ref_depth.shape
    y, x = np.where(ref_depth > 0)
    z = ref_depth[y, x]
    
    # Reference to World
    pts_cam = np.linalg.inv(ref_intr) @ (np.vstack((x, y, np.ones_like(x))) * z)
    pts_world = np.linalg.inv(ref_extr) @ np.vstack((pts_cam, np.ones((1, pts_cam.shape[1]))))
    
    # World to Source
    pts_src_cam = src_extr @ pts_world
    pts_src_pix = src_intr @ pts_src_cam[:3]
    src_x = pts_src_pix[0] / (pts_src_pix[2] + 1e-7)
    src_y = pts_src_pix[1] / (pts_src_pix[2] + 1e-7)
    
    # Mask valid projections
    mask = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
    curr_x, curr_y = src_x[mask].astype(np.int32), src_y[mask].astype(np.int32)
    
    # Compare projected depth with source depth map
    dist_diff = np.abs(pts_src_cam[2, mask] - src_depth[curr_y, curr_x])
    
    consistent_mask = np.zeros(len(x), dtype=bool)
    consistent_mask[mask] = dist_diff < thres_dist
    
    full_mask = np.zeros_like(ref_depth, dtype=bool)
    full_mask[y, x] = consistent_mask
    return full_mask

def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GeoFusionNet().to(device)
    
    # Load Weights
    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Load Pair File
    pair_file = os.path.join(args.data_path, 'Cameras', 'pair.txt')
    with open(pair_file) as f:
        num_viewpoint = int(f.readline())
        pair_data = []
        for _ in range(num_viewpoint):
            ref_view = int(f.readline().strip())
            src_views = [int(x) for x in f.readline().split()[1::2]]
            pair_data.append((ref_view, src_views))

    all_points, all_colors = [], []
    
    with torch.no_grad():
        for ref_view, src_views in pair_data:
            print(f"Processing View {ref_view}...", end="\r")
            view_ids = [ref_view] + src_views[:args.n_views - 1]
            depth_maps, views_data, imgs_t, intrs_t, extrs_t = [], [], [], [], []
            
            for vid in view_ids:
                cam_path = os.path.join(args.data_path, 'Cameras', f'{vid:08d}_cam.txt')
                # Path logic for DTU-style datasets
                img_path = os.path.join(args.data_path, 'Rectified', args.scan, f'rect_{vid+1:03d}_3_r5000.png')
                if not os.path.exists(img_path): 
                    img_path = os.path.join(args.data_path, 'Rectified', args.scan, f'rect_{vid+1:03d}_max.png')
                
                if not os.path.exists(img_path): continue

                intr, extr, d_min, d_int = load_cam(cam_path)
                img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
                
                h, w = int(img.shape[0]*args.img_scale), int(img.shape[1]*args.img_scale)
                img_p = cv2.resize(img, (w, h))
                intr[0:2, :] *= args.img_scale
                
                imgs_t.append(torch.from_numpy(img_p.astype(np.float32)/255.0).permute(2,0,1))
                intrs_t.append(torch.from_numpy(intr))
                extrs_t.append(torch.from_numpy(extr))
                views_data.append({'intr': intr, 'extr': extr, 'img': img_p, 'd_min': d_min, 'd_int': d_int})

            if len(imgs_t) < args.n_views: continue

            # Inference
            batch = {
                "imgs": torch.stack(imgs_t).unsqueeze(0).to(device),
                "intrinsics": torch.stack(intrs_t).unsqueeze(0).to(device),
                "extrinsics": torch.stack(extrs_t).unsqueeze(0).to(device),
                "geo_priors": torch.zeros((1, args.n_views, 1, h, w)).to(device),
                "depth_values": (torch.arange(0, 192, device=device).float() * views_data[0]['d_int'] + views_data[0]['d_min']).unsqueeze(0)
            }
            
            out = model(batch)
            
            # Since GeoFusionNet outputs multiple views, we process the reference (index 0)
            ref_depth = F.interpolate(out["depth"][:, 0:1], size=(h, w), mode='nearest').squeeze().cpu().numpy()
            ref_conf = F.interpolate(out["confidence"][:, 0:1], size=(h, w), mode='bilinear', align_corners=True).squeeze().cpu().numpy()
            
            depth_maps.append(ref_depth)
            views_data[0]['conf'] = ref_conf

            # Geometric Consistency (using next 2 views for agreement)
            # You would ideally need depth maps for all views to do this properly. 
            # For brevity, this script assumes a single pass per reference.
            
            mask = (views_data[0]['conf'] >= args.conf_thresh)
            
            y, x = np.where(mask)
            z = ref_depth[mask]
            
            if len(z) == 0: continue
            
            # Back-project to 3D
            pts_cam = np.linalg.inv(views_data[0]['intr']) @ (np.vstack((x, y, np.ones_like(x))) * z)
            pts_world = (np.linalg.inv(views_data[0]['extr']) @ np.vstack((pts_cam, np.ones((1, len(z))))))[:3].T
            
            # Optional: R_fix to align with standard PLY viewers if needed
            # R_fix = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
            # pts_world = pts_world @ R_fix
            
            # Bounding box filter (DTU typically fits in 1000-1200 range)
            bbox = (np.abs(pts_world[:, 0]) < 1500.0) & (np.abs(pts_world[:, 1]) < 1500.0) & (np.abs(pts_world[:, 2]) < 1500.0)
            
            # Correctly sample color using [y, x]
            colors = views_data[0]['img'][y, x]
            
            all_points.extend(pts_world[bbox].tolist())
            all_colors.extend(colors[bbox].tolist())

    save_ply(all_points, all_colors, f"reconstruction_{args.scan}.ply")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True, help="Path to DTU dataset")
    parser.add_argument('--scan', type=str, default='scan3')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--conf_thresh', type=float, default=0.35) 
    parser.add_argument('--img_scale', type=float, default=1.0) 
    parser.add_argument('--n_views', type=int, default=3)
    test(parser.parse_args())