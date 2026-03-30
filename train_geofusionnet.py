import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter # Added for analysis
import argparse
import time
from torch.cuda.amp import GradScaler 
import torch.nn.functional as F 

# Core Modules
from datasets.dtu import DTUDataset
from models.network import GeoFusionNet
from models.losses import MVSLoss 

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Training GeoFusionNet on: {device}")
    
    # Initialize TensorBoard Logging
    writer = SummaryWriter(log_dir=os.path.join("logs", f"run_{int(time.time())}"))

    # -------------------------------
    # 1. Model + Optimizer + Scheduler
    # -------------------------------
    model = GeoFusionNet().to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999)
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.step_size,
        gamma=0.5
    )

    criterion = MVSLoss().to(device)
    scaler = GradScaler() 
    start_epoch = 0

    # -------------------------------
    # 2. Resume Logic
    # -------------------------------
    if args.resume and os.path.exists(args.resume):
        print(f"[*] Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
        else:
            model.load_state_dict(checkpoint)
    else:
        print("[*] Starting fresh training from Epoch 0")

    # -------------------------------
    # 3. Dataset (img_scale now from args)
    # -------------------------------
    print(f"[*] Loading DTU dataset: {args.data_path} | Scale: {args.img_scale}")
    train_dataset = DTUDataset(
        args.data_path,
        args.train_list,
        'train',
        n_views=args.n_views,
        img_scale=args.img_scale 
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True 
    )

    num_batches = len(train_loader)
    print(f"[INFO] Dataset size: {len(train_dataset)} | Batches per Epoch: {num_batches}")

    # -------------------------------
    # 4. Main Training Loop
    # -------------------------------
    for epoch in range(start_epoch, args.epochs):
        print(f"\n========== EPOCH {epoch+1}/{args.epochs} ==========")
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                outputs = model(batch)
                depth = outputs.get("depth", outputs.get("depth_est"))
                
                target_depth = batch.get('depth_gt', batch.get('geo_priors'))
                if target_depth is None:
                    raise ValueError("No valid depth target found.")
                
                if target_depth.dim() == 4:
                    target_depth = target_depth.squeeze(1) 

                mask = (target_depth > 0.0).float()

                # Align for MVSLoss
                if 'depth_est' not in outputs: outputs['depth_est'] = depth
                if 'depth_values' not in outputs: outputs['depth_values'] = batch['depth_values']
                
                loss = criterion(outputs, target_depth, mask)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) 
            
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            
            # Log step loss to TensorBoard
            global_step = epoch * num_batches + batch_idx
            writer.add_scalar("Loss/train_step", loss.item(), global_step)

            if batch_idx % 20 == 0:
                print(f"Batch {batch_idx}/{num_batches} | Loss: {loss.item():.6f} | "
                      f"D_Range: {depth.min():.1f}-{depth.max():.1f}")

        avg_loss = epoch_loss / num_batches
        writer.add_scalar("Loss/Epoch_Avg", avg_loss, epoch)
        print(f"\n[SUMMARY] Epoch {epoch+1} | Avg Loss: {avg_loss:.6f} | Time: {time.time()-start_time:.1f}s")
        
        os.makedirs("checkpoints", exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': avg_loss
        }, f"checkpoints/geofusion_epoch_{epoch+1}.pth")
        
        torch.save(model.state_dict(), "checkpoints/geofusion_latest.pth")

        scheduler.step()
        torch.cuda.empty_cache() 

    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GeoFusionNet Training")
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--train_list', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=2) 
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--step_size', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--n_views', type=int, default=3)
    # --- ADDED THIS LINE ---
    parser.add_argument('--img_scale', type=float, default=0.5, help="Scale of input images")
    # -----------------------
    parser.add_argument('--resume', type=str, default=None)
    train(parser.parse_args())