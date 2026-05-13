# -*- coding: utf-8 -*-

import os
import time
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets.dtu import DTUDataset
from models.network import GeoFusionNet
from models.losses import MVSLoss


# ==========================================================
# Utils
# ==========================================================
def move_to_device(batch, device):
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def safe_mean(total, count):
    return total / max(count, 1)


# ==========================================================
# Train
# ==========================================================
def train(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Training on: {device}")

    # ------------------------------------------------------
    # Model
    # ------------------------------------------------------
    model = GeoFusionNet().to(device)

    # ------------------------------------------------------
    # Updated Loss
    # GT supervision + prior auxiliary
    # ------------------------------------------------------
    criterion = MVSLoss(
        depth_weight=1.0,
        #prior_weight=0.30,
        reproj_weight=0.0,
        smooth_weight=0.01,
        entropy_weight=0.002,
        conf_power=1.5
    ).to(device)

    # ------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.step_size,
        gamma=0.5
    )

    scaler = torch.amp.GradScaler(device="cuda")

    start_epoch = 0
    best_val = 1e9

    # ======================================================
    # Resume
    # ======================================================
    if args.resume and os.path.exists(args.resume):

        print(f"[INFO] Resuming from {args.resume}")

        ckpt = torch.load(args.resume, map_location=device)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("best_val", 1e9)

    # ======================================================
    # Dataset
    # ======================================================
    train_dataset = DTUDataset(
        args.data_path,
        args.train_list,
        mode="train",
        n_views=args.n_views,
        img_scale=args.img_scale
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True
    )

    print(f"[INFO] train samples: {len(train_dataset)}")

    val_loader = None

    if args.val_list:

        val_dataset = DTUDataset(
            args.data_path,
            args.val_list,
            mode="val",
            n_views=args.n_views,
            img_scale=args.img_scale
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        print(f"[INFO] val samples: {len(val_dataset)}")

    # ======================================================
    # Epoch Loop
    # ======================================================
    for epoch in range(start_epoch, args.epochs):

        print(f"\n========== EPOCH {epoch} ==========")

        model.train()

        train_total = 0.0
        train_batches = 0

        t0 = time.time()

        optimizer.zero_grad(set_to_none=True)

        # ==================================================
        # TRAIN LOOP
        # ==================================================
        for batch_idx, batch in enumerate(train_loader):

            batch = move_to_device(batch, device)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):

                outputs = model(batch)

                if not isinstance(outputs, dict):
                    continue

                # ------------------------------------------
                # MAIN GT depth
                # ------------------------------------------
                gt_depth = batch["gt_depth"]

                # ------------------------------------------
                # Auxiliary prior
                # ------------------------------------------
                prior_depth = batch["geo_priors"][:, 0]

                mask = batch["mask"]

                confidence = batch.get(
                    "confidence",
                    mask.float() * 0.7
                )

                loss_dict = criterion(
                    outputs=outputs,
                    target_depth=gt_depth,
                    prior_depth=prior_depth,
                    mask=mask,
                    confidence=confidence,
                    ref_img=batch["ref_img"],
                    src_imgs=batch["src_imgs"]
                )

                loss = loss_dict["total_loss"] / args.accum_steps

            # --------------------------------------------------
            # Safety
            # --------------------------------------------------
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[WARN] Invalid loss at batch {batch_idx}")
                optimizer.zero_grad(set_to_none=True)
                continue

            # --------------------------------------------------
            # Backward
            # --------------------------------------------------
            scaler.scale(loss).backward()

            if (batch_idx + 1) % args.accum_steps == 0:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

            train_total += loss.item() * args.accum_steps
            train_batches += 1

            # --------------------------------------------------
            # Logging
            # --------------------------------------------------
            if batch_idx % 100 == 0:

                msg = f"Batch {batch_idx} | Loss: {loss.item()*args.accum_steps:.4f}"

                if "mean_conf" in loss_dict:
                    msg += f" | Conf: {loss_dict['mean_conf']:.3f}"

                if "gt_depth_loss" in loss_dict:
                    msg += f" | GT: {loss_dict['gt_depth_loss']:.4f}"

                if "prior_loss" in loss_dict:
                    msg += f" | Prior: {loss_dict['prior_loss']:.4f}"

                if "reproj_loss" in loss_dict:
                    msg += f" | Reproj: {loss_dict['reproj_loss']:.4f}"

                print(msg)

        avg_train = safe_mean(train_total, train_batches)

        print(
            f"Epoch {epoch} TRAIN SUMMARY | "
            f"Avg Loss: {avg_train:.4f} | "
            f"Time: {time.time()-t0:.1f}s"
        )

        # ==================================================
        # VALIDATION
        # ==================================================
        avg_val = None

        if val_loader is not None:

            model.eval()

            val_total = 0.0
            val_batches = 0

            print("--- Running Validation ---")

            with torch.no_grad():

                for batch in val_loader:

                    batch = move_to_device(batch, device)

                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16
                    ):

                        outputs = model(batch)

                        gt_depth = batch["gt_depth"]
                        prior_depth = batch["geo_priors"][:, 0]
                        mask = batch["mask"]

                        confidence = batch.get(
                            "confidence",
                            mask.float() * 0.7
                        )

                        loss_dict = criterion(
                            outputs=outputs,
                            target_depth=gt_depth,
                            prior_depth=prior_depth,
                            mask=mask,
                            confidence=confidence,
                            ref_img=batch["ref_img"],
                            src_imgs=batch["src_imgs"]
                        )

                        v_loss = loss_dict["total_loss"]

                    if not torch.isnan(v_loss) and not torch.isinf(v_loss):
                        val_total += v_loss.item()
                        val_batches += 1

            avg_val = safe_mean(val_total, val_batches)

            print(
                f"Epoch {epoch} VAL SUMMARY | "
                f"Avg Loss: {avg_val:.4f}"
            )

        # ==================================================
        # SAVE
        # ==================================================
        os.makedirs("checkpoints", exist_ok=True)

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val": best_val
        }

        torch.save(
            state,
            f"checkpoints/geofusion_epoch_{epoch}.pth"
        )

        torch.save(
            state,
            "checkpoints/latest.pth"
        )

        if avg_val is not None and avg_val < best_val:

            best_val = avg_val
            state["best_val"] = best_val

            torch.save(
                state,
                "checkpoints/best_model.pth"
            )

            print(f"[INFO] New best model saved ({best_val:.4f})")

        scheduler.step()

        torch.cuda.empty_cache()


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", required=True)
    parser.add_argument("--train_list", required=True)
    parser.add_argument("--val_list", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--accum_steps", type=int, default=4)

    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)

    parser.add_argument("--n_views", type=int, default=5)
    parser.add_argument("--img_scale", type=float, default=0.5)

    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    train(args)