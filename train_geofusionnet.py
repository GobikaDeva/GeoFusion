# -*- coding: utf-8 -*-

"""
GeoFusionNet Training Script
============================

FULLY STABLE + VALIDATION FIXED VERSION

FINAL FIXES
-----------
1. Stable AMP/BF16 training
2. Fixed scaler.unscale_ crash
3. Stable gradient accumulation
4. Final accumulation-step handling
5. Stable confidence learning
6. Safer gradient clipping
7. Entropy stabilization
8. Loss clamping
9. TF32 acceleration
10. OOM-safe execution
11. FULL validation repair
12. EMA-safe updates
13. Validation zero-error fix
14. GT/mask auto repair
15. Validation diagnostics
"""

import os
import gc
import time
import argparse

import torch
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader

from datasets.dtu import DTUDataset
from models.network import GeoFusionNet
from models.losses import MVSLoss


# ==========================================================
# Utils
# ==========================================================
def move_to_device(batch, device):

    out = {}

    for k, v in batch.items():

        if torch.is_tensor(v):

            out[k] = v.to(
                device,
                non_blocking=True
            )

        else:
            out[k] = v

    return out


def safe_mean(total, count):

    return total / max(count, 1)


# ==========================================================
# Build Mask
# ==========================================================
def build_mask(depth):

    if depth is None:
        return None

    if depth.dim() == 3:
        depth = depth.unsqueeze(1)

    mask = (
        torch.isfinite(depth)
        &
        (depth > 1e-6)
    ).float()

    mask = torch.nan_to_num(
        mask,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return mask


# ==========================================================
# Validation Mask Repair
# ==========================================================
def repair_validation_mask(
    pred_depth,
    gt_depth,
    mask=None
):

    valid = (
        torch.isfinite(pred_depth)
        &
        torch.isfinite(gt_depth)
    )

    valid = (
        valid
        &
        (pred_depth > 1e-6)
        &
        (gt_depth > 1e-6)
    )

    valid = (
        valid
        &
        (pred_depth < 1000.0)
        &
        (gt_depth < 1000.0)
    )

    if mask is not None:

        if mask.dim() == 3:
            mask = mask.unsqueeze(1)

        mask = (
            mask > 0.5
        )

        valid = valid & mask

    return valid


# ==========================================================
# Safe Forward
# ==========================================================
def safe_forward(model, batch):

    try:

        outputs = model(batch)

        if outputs is None:
            return None

        if not isinstance(outputs, dict):
            return None

        return outputs

    except RuntimeError as e:

        if "out of memory" in str(e):

            print("\n[WARN] CUDA OOM during forward")

            torch.cuda.empty_cache()
            gc.collect()

            return None

        raise e


# ==========================================================
# Gradient Finite Check
# ==========================================================
def gradients_are_finite(model):

    for p in model.parameters():

        if p.grad is not None:

            if not torch.all(torch.isfinite(p.grad)):

                return False

    return True


# ==========================================================
# EMA MODEL
# ==========================================================
class EMA:

    def __init__(self, model, decay=0.999):

        self.decay = decay
        self.shadow = {}

        for name, param in model.named_parameters():

            if param.requires_grad:

                self.shadow[name] = (
                    param.data.clone()
                )

    @torch.no_grad()
    def update(self, model):

        for name, param in model.named_parameters():

            if param.requires_grad:

                new_average = (
                    self.decay *
                    self.shadow[name]
                    +
                    (1.0 - self.decay) *
                    param.data
                )

                self.shadow[name] = (
                    new_average.clone()
                )

    @torch.no_grad()
    def apply_shadow(self, model):

        for name, param in model.named_parameters():

            if param.requires_grad:

                param.data.copy_(
                    self.shadow[name]
                )


# ==========================================================
# Train
# ==========================================================
def train(args):
    


    # ------------------------------------------------------
    # Fix 10: Missing deterministic seed
    # ------------------------------------------------------
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"\n[INFO] Training on: {device}")

    if torch.cuda.is_available():

        torch.backends.cudnn.benchmark = True

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.autograd.set_detect_anomaly(False)

    # ------------------------------------------------------
    # Model
    # ------------------------------------------------------
    model = GeoFusionNet().to(device)

    # ------------------------------------------------------
    # EMA
    # ------------------------------------------------------
    ema = EMA(model)

    # ------------------------------------------------------
    # Loss
    # ------------------------------------------------------
    criterion = MVSLoss(
    reproj_weight=0.15,
    smooth_weight=0.05,
    entropy_weight=0.002,
    depth_weight=0.10,
    variance_weight=0.01,
    confidence_weight=0.02,
    geometric_weight=0.05
	).to(device)
    # ------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    # ------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------
    warmup_epochs = 5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=args.epochs - warmup_epochs,
    eta_min=1e-6
     )

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,start_factor=0.05,end_factor=1.0,total_iters=warmup_epochs)
    # ------------------------------------------------------
    # AMP
    # ------------------------------------------------------
    scaler = torch.amp.GradScaler(
        enabled=torch.cuda.is_available()
    )

    start_epoch = 0
    best_val = 1e9

    # ======================================================
    # Resume
    # ======================================================

    start_epoch = 0
    best_val = 1e9

    if args.resume is not None and args.resume != "" and os.path.isfile(args.resume):

    	print(f"[INFO] Resuming from: {args.resume}")

    	ckpt = torch.load(
        args.resume,
        map_location=device
    )

    	model.load_state_dict(
        ckpt["model_state_dict"],
        strict=False
    )

    	optimizer.load_state_dict(
        ckpt["optimizer_state_dict"]
    )

    	if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(
            ckpt["scheduler_state_dict"]
        )

    # Restore EMA
    	if "ema_state_dict" in ckpt:

        	ema.shadow = {
            k: v.to(device)
            for k, v in ckpt["ema_state_dict"].items()
        }

        	print("[INFO] EMA state restored.")

    	start_epoch = ckpt.get(
        "epoch",
        0
    ) + 1

    	best_val = ckpt.get(
        "best_val",
        1e9
    )

    else:

    	print("[INFO] No checkpoint found.")
    	print("[INFO] Starting training from scratch.")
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
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
        drop_last=True
    )

    print(
        f"[INFO] train samples: "
        f"{len(train_dataset)}"
    )

    # ======================================================
    # Validation Dataset
    # ======================================================
    val_loader = None

    if args.val_list is not None:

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
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=False
        )

        print(
            f"[INFO] val samples: "
            f"{len(val_dataset)}"
        )

    # ======================================================
    # Epoch Loop
    # ======================================================
    for epoch in range(
        start_epoch,
        args.epochs
    ):

        print(
            f"\n========== EPOCH {epoch} =========="
        )
        # Dynamic weight scheduling
        criterion.reproj_weight = max(0.10, 0.15 - epoch * 0.001)
        criterion.geometric_weight = min(0.05, 0.01 + epoch * 0.001)
        criterion.confidence_weight = min(0.02, 0.005 + epoch * 0.0005)

        model.train()

        train_total = 0.0
        train_batches = 0

        t0 = time.time()

        optimizer.zero_grad(
            set_to_none=True
        )

        # ==================================================
        # TRAIN LOOP
        # ==================================================
        for batch_idx, batch in enumerate(train_loader):

            try:

                batch = move_to_device(
                    batch,
                    device
                )

                # --------------------------------------------------
                # Fix 2: BF16 autocast crashes on CPU
                # --------------------------------------------------
                autocast_enabled = (device.type == "cuda")

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=autocast_enabled
                ):

                    outputs = safe_forward(
                        model,
                        batch
                    )

                    if outputs is None:
                        continue

                    if "confidence" in outputs:

                        outputs["confidence"] = torch.clamp(
                            outputs["confidence"],
                            min=0.05,
                            max=0.95
                        )

                    conf_mean = torch.tensor(
                        0.0,
                        device=device
                    )

                    if "confidence" in outputs:

                        conf_mean = outputs[
                            "confidence"
                        ].mean()

                    # --------------------------------------------------
                    # Fix 3: geo_priors may not exist setup
                    # --------------------------------------------------
                    if "mask" in batch:
                        mask = batch["mask"]
                    else:
                        if "geo_priors" in batch:
                            mask = build_mask(batch["geo_priors"][:, 0])
                        elif "gt_depth" in batch:
                            mask = build_mask(batch["gt_depth"])
                        else:
                            raise RuntimeError("Cannot build training mask")

                    confidence = batch.get(
                        "confidence",
                        mask.float() * 0.7
                    )

                    loss_dict = criterion(
                        outputs=outputs,
                        mask=mask,
                        confidence=confidence,
                        ref_img=outputs.get(
                            "ref_img"
                        ),
                        src_imgs=outputs.get(
                            "src_imgs"
                        )
                    )

                    loss = (
                        loss_dict["total_loss"]
                        / args.accum_steps
                    )

                    loss = torch.clamp(
                        loss,
                        min=0.0,
                        max=10.0
                    )

                if not torch.isfinite(loss):

                    print(
                        f"[WARN] Invalid loss "
                        f"@ batch {batch_idx}"
                    )

                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    continue

                scaler.scale(loss).backward()

                should_step = (
                    ((batch_idx + 1) % args.accum_steps == 0)
                    or
                    ((batch_idx + 1) == len(train_loader))
                )

                if should_step:

                    step_skipped = False

                    try:

                        scaler.unscale_(optimizer)

                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=0.5
                        )

                        if not torch.isfinite(grad_norm):

                            print(
                                f"[WARN] Invalid gradients "
                                f"@ batch {batch_idx}"
                            )

                            optimizer.zero_grad(
                                set_to_none=True
                            )

                            step_skipped = True

                        elif not gradients_are_finite(model):

                            print(
                                f"[WARN] NaN gradients "
                                f"@ batch {batch_idx}"
                            )

                            optimizer.zero_grad(
                                set_to_none=True
                            )

                            step_skipped = True

                        if not step_skipped:

                            scaler.step(optimizer)

                            ema.update(model)

                        scaler.update()

                        optimizer.zero_grad(
                            set_to_none=True
                        )

                    except RuntimeError as e:

                        print(
                            f"[WARN] Grad step failed: "
                            f"{str(e)}"
                        )

                        optimizer.zero_grad(
                            set_to_none=True
                        )

                        scaler.update()

                        if torch.cuda.is_available():

                            torch.cuda.empty_cache()

                        continue

                train_total += (
                    loss.item()
                    * args.accum_steps
                )

                train_batches += 1

                if batch_idx % 20 == 0:

                    current_lr = optimizer.param_groups[0]["lr"]

                    msg = (
                        f"Batch {batch_idx} | "
                        f"Loss: "
                        f"{loss.item()*args.accum_steps:.4f} | "
                        f"LR: {current_lr:.6f}"
                    )

                    if "reproj_loss" in loss_dict:

                        msg += (
                            f" | Reproj: "
                            f"{loss_dict['reproj_loss'].item():.4f}"
                        )

                    if "smooth_loss" in loss_dict:

                        msg += (
                            f" | Smooth: "
                            f"{loss_dict['smooth_loss'].item():.4f}"
                        )

                    if "entropy_loss" in loss_dict:

                        msg += (
                            f" | Entropy: "
                            f"{loss_dict['entropy_loss'].item():.4f}"
                        )

                    msg += (
                        f" | Conf: "
                        f"{conf_mean.item():.4f}"
                    )

                    print(msg)

                del outputs
                del loss_dict
                del loss

                if torch.cuda.is_available():

                    if batch_idx % 10 == 0:

                        torch.cuda.empty_cache()

            except RuntimeError as e:

                if "out of memory" in str(e):

                    print(
                        f"\n[WARN] OOM "
                        f"@ batch {batch_idx}"
                    )

                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    torch.cuda.empty_cache()
                    gc.collect()

                    continue

                raise e

        # ==================================================
        # Train Summary
        # ==================================================
        avg_train = safe_mean(
            train_total,
            train_batches
        )

        print(
            f"\nEpoch {epoch} TRAIN SUMMARY | "
            f"Avg Loss: {avg_train:.4f} | "
            f"Time: {time.time()-t0:.1f}s"
        )

        # ==================================================
        # VALIDATION
        # ==================================================
        avg_val = None

        if val_loader is not None:

            print("\n--- Running Validation ---")

            # --------------------------------------------------
            # Fix 1: EMA weights applied for validation
            # --------------------------------------------------
            ema_backup = {
                k: v.clone()
                for k, v in model.state_dict().items()
            }
            ema.apply_shadow(model)

            model.eval()

            val_error = 0.0
            val_batches = 0

            with torch.no_grad():

                for batch_idx, batch in enumerate(val_loader):

                    try:

                        batch = move_to_device(
                            batch,
                            device
                        )

                        # ----------------------------------------------
                        # Fix 2: Validation device/autocast crash fix
                        # ----------------------------------------------
                        autocast_enabled = (device.type == "cuda")

                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=autocast_enabled
                        ):

                            outputs = safe_forward(
                                model,
                                batch
                            )

                        if outputs is None:

                            print(
                                f"[VAL] outputs None "
                                f"@ batch {batch_idx}"
                            )

                            continue

                        # --------------------------------------
                        # Depth Prediction
                        # --------------------------------------
                        pred_depth = outputs.get(
                            "depth",
                            None
                        )

                        # ----------------------------------------------
                        # Fix 7: pred_depth.min() can crash on empty tensor
                        # ----------------------------------------------
                        if pred_depth is not None:
                            if pred_depth.numel() > 0:
                                print(
                                    "[DEPTH RAW]",
                                    "min=", pred_depth.min().item(),
                                    "max=", pred_depth.max().item(),
                                    "mean=", pred_depth.mean().item()
                                )
                            else:
                                print("[DEPTH RAW] Empty tensor received")

                        if pred_depth is None:

                            print(
                                f"[VAL] Missing pred depth "
                                f"@ batch {batch_idx}"
                            )

                            continue

                        # --------------------------------------
                        # GT Depth Search
                        # --------------------------------------
                        gt_depth = None

                        possible_gt_keys = [
                            "gt_depth",
                            "depth",
                            "depth_gt",
                            "depths",
                            "depth_map"
                        ]

                        for key in possible_gt_keys:

                            if key in batch:

                                gt_depth = batch[key]
                                print(
                                    f"[VAL] Using GT key: {key}"
                                )

                                break

                        if gt_depth is None:

                            print(
                                f"[VAL] Missing GT depth "
                                f"@ batch {batch_idx}"
                            )

                            print(
                                f"[VAL] Batch keys: "
                                f"{list(batch.keys())}"
                            )

                            continue

                        pred_depth = pred_depth.float()
                        gt_depth = gt_depth.float()

                        pred_depth = torch.nan_to_num(
                            pred_depth,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0
                        )

                        gt_depth = torch.nan_to_num(
                            gt_depth,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0
                        )

                        # --------------------------------------
                        # Shape Fix
                        # --------------------------------------
                        if pred_depth.dim() == 3:
                            pred_depth = pred_depth.unsqueeze(1)

                        if gt_depth.dim() == 3:
                            gt_depth = gt_depth.unsqueeze(1)

                        # --------------------------------------
                        # Resize GT
                        # --------------------------------------
                        if pred_depth.shape[-2:] != gt_depth.shape[-2:]:

                            gt_depth = F.interpolate(
                                gt_depth,
                                size=pred_depth.shape[-2:],
                                mode="nearest"
                            )

                        # --------------------------------------
                        # Mask
                        # --------------------------------------
                        mask = None

                        if "mask" in batch:

                            mask = batch["mask"].float()

                            if mask.dim() == 3:
                                mask = mask.unsqueeze(1)

                            if mask.shape[-2:] != pred_depth.shape[-2:]:

                                mask = F.interpolate(
                                    mask,
                                    size=pred_depth.shape[-2:],
                                    mode="nearest"
                                )

                        else:

                            mask = build_mask(gt_depth)

                        print("\n========== VAL DEBUG ==========")
                        print("Batch:", batch_idx)
                        print("GT depth shape:", gt_depth.shape)
                        print("Pred depth shape:", pred_depth.shape)

                        print("GT min:", gt_depth.min().item())
                        print("GT max:", gt_depth.max().item())

                        print("Pred min:", pred_depth.min().item())
                        print("Pred max:", pred_depth.max().item())            
                        print(
                            "GT > 1e-3:",
                            (gt_depth > 1e-3).sum().item()
                        )

                        print(
                            "Pred > 1e-3:",
                            (pred_depth > 1e-3).sum().item()
                        )

                        print(
                            "Finite GT:",
                            torch.isfinite(gt_depth).sum().item()
                        )
                        print(
                            "Finite Pred:",
                            torch.isfinite(pred_depth).sum().item()
                        )

                        if mask is not None:

                            print("Mask shape:", mask.shape)

                            print(
                                "Mask sum:",
                                mask.sum().item()
                            )

                            print(
                                "Mask > 0:",
                                (mask > 0).sum().item()
                            )

                        # --------------------------------------
                        # Repair Validation Mask
                        # --------------------------------------
                        valid = repair_validation_mask(
                            pred_depth,
                            gt_depth,
                            mask
                        )

                        valid_count = valid.sum().item()

                        total_pixels = valid.numel()

                        print(
                            f"[VAL DEBUG] Batch {batch_idx} | "
                            f"Valid: {valid_count}/{total_pixels}"
                        )

                        if valid_count < 100:

                            print(
                                f"[WARN] Skipping VAL batch "
                                f"{batch_idx} "
                                f"(valid={valid_count})"
                            )

                            continue

                        pred_valid = pred_depth[valid]
                        gt_valid = gt_depth[valid]

                        print(
                            f"[VAL STATS] "
                            f"PredMean={pred_valid.mean():.2f} "
                            f"PredStd={pred_valid.std():.2f} "
                            f"GTMean={gt_valid.mean():.2f} "
                            f"GTStd={gt_valid.std():.2f}"
                        )

                        # --------------------------------------
                        # Clamp
                        # --------------------------------------
                        pred_valid = torch.clamp(
                            pred_valid,
                            min=1e-3
                        )

                        gt_valid = torch.clamp(
                            gt_valid,
                            min=1e-3
                        )

                        print(
                            f"[VAL STATS] "
                            f"PredMean={pred_valid.mean():.2f} "
                            f"PredStd={pred_valid.std():.2f} "
                            f"GTMean={gt_valid.mean():.2f} "
                            f"GTStd={gt_valid.std():.2f}"
                        )

                        # --------------------------------------
                        # Metrics
                        # --------------------------------------
                        abs_err = torch.mean(
                            torch.abs(pred_valid - gt_valid)
                        )

                        rmse = torch.sqrt(
                            torch.mean(
                                (pred_valid - gt_valid) ** 2
                            )
                        )

                        ratio = torch.max(
                            pred_valid / gt_valid,
                            gt_valid / pred_valid
                        )

                        delta1 = (ratio < 1.25).float().mean()
                        delta2 = (ratio < 1.25 ** 2).float().mean()
                        delta3 = (ratio < 1.25 ** 3).float().mean()

                        if not torch.isfinite(abs_err):
                            continue

                        # ----------------------------------------------
                        # Fix 6: Delta metrics computed but never logged
                        # ----------------------------------------------
                        print(
                            f"[VAL] Batch {batch_idx} | "
                            f"Abs={abs_err.item():.4f} "
                            f"RMSE={rmse.item():.4f} "
                            f"D1={delta1.item():.4f} "
                            f"D2={delta2.item():.4f} "
                            f"D3={delta3.item():.4f}"
                        )

                        val_error += abs_err.item()
                        val_batches += 1

                        # ----------------------------------------------
                        # Fix 9: Validation memory leak
                        # ----------------------------------------------
                        del outputs
                        del pred_depth
                        del gt_depth

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    except RuntimeError as e:

                        if "out of memory" in str(e):

                            print(
                                f"\n[WARN] VAL OOM "
                                f"@ batch {batch_idx}"
                            )

                            torch.cuda.empty_cache()
                            gc.collect()

                            continue

                        raise e

            # --------------------------------------------------
            # Fix 1: Restore backup model states after evaluation
            # --------------------------------------------------
            model.load_state_dict(ema_backup)

            # --------------------------------------------------
            # Fix 4: Validation summary zero batches handling
            # --------------------------------------------------
            if val_batches == 0:
                avg_val = None
                print("[WARN] Validation produced zero valid batches")
            else:
                avg_val = val_error / val_batches
                print(
                    f"\nEpoch {epoch} VAL SUMMARY | "
                    f"Avg Abs Error: {avg_val:.4f}"
                )

        # ==================================================
        # Save
        # ==================================================
        os.makedirs(
            "checkpoints",
            exist_ok=True
        )

        # --------------------------------------------------
        # Fix 5: Checkpoint best-model logic bug
        # --------------------------------------------------
        state = {

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "best_val":
                best_val if (best_val is not None and best_val < 1e9) else None,
            
	    "ema_state_dict": ema.shadow,
        }

        torch.save(
            state,
            f"checkpoints/geofusion_epoch_{epoch}.pth"
        )

        torch.save(
            state,
            "checkpoints/latest.pth"
        )

        if avg_val is not None and \
           (best_val is None or avg_val < best_val):

            best_val = avg_val

            state["best_val"] = best_val

            torch.save(
                state,
                "checkpoints/best_model.pth"
            )

            print(
                f"[INFO] New best model "
                f"saved ({best_val:.4f})"
            )

        # --------------------------------------------------
        # Fix 8: Scheduler steps only on successful epoch
        # --------------------------------------------------
        if train_batches > 0:
            if epoch < warmup_epochs:
                warmup_scheduler.step()
            else:
                scheduler.step()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        gc.collect()

    print("\n[INFO] Training Complete")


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
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--step_size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--n_views", type=int, default=5)
    parser.add_argument("--img_scale", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    # Pass args directly into the train function
    train(args)
