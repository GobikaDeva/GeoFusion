# -*- coding: utf-8 -*-
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import time

from datasets.dtu import DTUDataset
from models.network import GeoFusionNet
from models.losses import MVSLoss


def train(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Training on: {device}")

    model = GeoFusionNet().to(device)

    # ? Loss
    criterion = MVSLoss(
        depth_weight=0.5,
        photo_weight=1.0,
        smooth_weight=0.1,
        conf_power=1.5
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.step_size, gamma=0.5
    )

    # ? FIX 1: New AMP API
    scaler = torch.amp.GradScaler(device="cuda")

    start_epoch = 0

    # ===============================
    # Resume
    # ===============================
    if args.resume and os.path.exists(args.resume):
        print(f"[INFO] Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)

        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        start_epoch = ckpt['epoch'] + 1

    # ===============================
    # Dataset
    # ===============================
    dataset = DTUDataset(
        args.data_path,
        args.train_list,
        'train',
        n_views=args.n_views,
        img_scale=args.img_scale
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    if args.val_list:
        val_dataset = DTUDataset(
            args.data_path,
            args.val_list,
            'val',
            n_views=args.n_views,
            img_scale=args.img_scale
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

    # ===============================
    # Training Loop
    # ===============================
    for epoch in range(start_epoch, args.epochs):

        print(f"\n========== EPOCH {epoch} ==========")

        model.train()
        train_loss = 0.0
        valid_batches = 0
        start_time = time.time()

        optimizer.zero_grad()

        for batch_idx, batch in enumerate(loader):

            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # ===============================
            # Forward (NEW AMP)
            # ===============================
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):

                outputs = model(batch)

                # ?? FIX 2: Detect bad outputs early
                if not isinstance(outputs, dict):
                    print(f"[WARN] Invalid outputs at batch {batch_idx}")
                    continue

                # Detect NaNs in outputs
                bad_output = False
                for k, v in outputs.items():
                    if torch.is_tensor(v) and (torch.isnan(v).any() or torch.isinf(v).any()):
                        print(f"[WARN] NaN in output[{k}] at batch {batch_idx}")
                        bad_output = True
                        break

                if bad_output:
                    continue

                prior_depth = batch["geo_priors"][:, 0]
                mask = batch["mask"]

                # Confidence
                confidence = batch.get("confidence", mask.float() * 0.7)

                loss_dict = criterion(
                    outputs=outputs,
                    target_depth=prior_depth,
                    mask=mask,
                    confidence=confidence
                )

                loss = loss_dict["total_loss"] / args.accum_steps

            # ===============================
            # NaN Guard (CRITICAL)
            # ===============================
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[WARN] NaN loss at batch {batch_idx}, resetting scaler")

                scaler.update()  # ?? reset scaler state
                optimizer.zero_grad(set_to_none=True)
                continue

            # ===============================
            # Backward
            # ===============================
            scaler.scale(loss).backward()

            if (batch_idx + 1) % args.accum_steps == 0:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item() * args.accum_steps
            valid_batches += 1

            # ===============================
            # Logging
            # ===============================
            if batch_idx % 100 == 0:

                msg = f"Batch {batch_idx} | Loss: {loss.item()*args.accum_steps:.4f}"

                if "mean_conf" in loss_dict:
                    msg += f" | Conf: {loss_dict['mean_conf']:.3f}"

                if "depth_loss" in loss_dict:
                    msg += f" | Depth: {loss_dict['depth_loss']:.4f}"

                print(msg)

        avg_train_loss = train_loss / max(valid_batches, 1)

        print(f"Epoch {epoch} TRAIN SUMMARY | Avg Loss: {avg_train_loss:.4f} | Time: {time.time()-start_time:.1f}s")

        # ===============================
        # Validation
        # ===============================
        if args.val_list:

            model.eval()
            val_loss = 0.0
            valid_val_batches = 0

            print("--- Running Validation ---")

            with torch.no_grad():

                for batch in val_loader:

                    batch = {
                        k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }

                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):

                        outputs = model(batch)

                        prior_depth = batch["geo_priors"][:, 0]
                        mask = batch["mask"]

                        confidence = batch.get("confidence", mask.float() * 0.7)

                        loss_dict = criterion(
                            outputs=outputs,
                            target_depth=prior_depth,
                            mask=mask,
                            confidence=confidence
                        )

                        v_loss = loss_dict["total_loss"]

                    if not torch.isnan(v_loss) and not torch.isinf(v_loss):
                        val_loss += v_loss.item()
                        valid_val_batches += 1

            avg_val_loss = val_loss / max(valid_val_batches, 1)
            print(f"Epoch {epoch} VAL SUMMARY | Avg Loss: {avg_val_loss:.4f}")

        # ===============================
        # Save
        # ===============================
        os.makedirs("checkpoints", exist_ok=True)

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict()
        }, f"checkpoints/geofusion_epoch_{epoch}.pth")

        scheduler.step()
        torch.cuda.empty_cache()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--data_path', required=True)
    parser.add_argument('--train_list', required=True)
    parser.add_argument('--val_list', type=str, default=None)

    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--accum_steps', type=int, default=4)

    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--step_size', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=15)

    parser.add_argument('--n_views', type=int, default=3)
    parser.add_argument('--img_scale', type=float, default=0.25)

    parser.add_argument('--resume', type=str, default=None)

    args = parser.parse_args()

    train(args)