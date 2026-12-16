"""Stage 1: Train and evaluate 2D U-Net for pancreas segmentation."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import SegmentationConfig, default_num_workers
from src.data.datasets import PancreasSegDataset
from src.models.unet import UNet2D
from src.utils.metrics import compute_segmentation_metrics


class DiceBCELoss(nn.Module):
    """Combined Binary Cross-Entropy and soft Dice loss for imbalanced organ masks."""

    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (union + 1e-6)).mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def evaluate_segmentation(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> Dict[str, float]:
    """Evaluate loss, Dice, and IoU on validation or test loader."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_masks = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += float(loss.item()) * images.size(0)
            all_logits.append(logits.cpu().numpy())
            all_masks.append(masks.cpu().numpy())

    if not all_logits:
        return {"loss": 0.0, "dice": 0.0, "iou": 0.0}

    logits_np = np.concatenate(all_logits, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)
    metrics = compute_segmentation_metrics(logits_np, masks_np, from_logits=True)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def _save_seg_curves(history: List[dict], out_path: Path) -> None:
    """Save U-Net training loss and validation Dice/IoU curves."""
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_title("U-Net Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_dice"] for h in history], label="Val Dice")
    axes[1].plot(epochs, [h["val_iou"] for h in history], label="Val IoU")
    axes[1].set_title("U-Net Validation Overlap")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def train_unet(
    manifest_csv: Path,
    checkpoint_dir: Path,
    cfg: SegmentationConfig,
    device_pref: str = "auto",
    max_train_slices: int = 0,
    max_val_slices: int = 0,
) -> Path:
    """Train U-Net with AdamW + optional CUDA AMP and save best checkpoint by validation Dice."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_pref)
    use_amp = cfg.use_amp and device.type == "cuda"
    pin_mem = device.type == "cuda"

    train_ds = PancreasSegDataset(manifest_csv, split="train", augment=True)
    val_ds = PancreasSegDataset(manifest_csv, split="val", augment=False)
    test_ds = PancreasSegDataset(manifest_csv, split="test", augment=False)
    if len(train_ds) == 0:
        raise ValueError(f"No 'train' samples found in {manifest_csv}")

    if max_train_slices > 0 and len(train_ds.df) > max_train_slices:
        # Stratified uniform sample across patients so all training patients stay represented.
        step = max(1, len(train_ds.df) // max_train_slices)
        train_ds.df = train_ds.df.iloc[::step].iloc[:max_train_slices].reset_index(drop=True)
    if max_val_slices > 0 and len(val_ds.df) > max_val_slices:
        step = max(1, len(val_ds.df) // max_val_slices)
        val_ds.df = val_ds.df.iloc[::step].iloc[:max_val_slices].reset_index(drop=True)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_mem
    )

    model = UNet2D(in_channels=cfg.in_channels, num_classes=1, base_channels=cfg.base_channels).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    best_dice = -1.0
    best_ckpt = checkpoint_dir / "unet_best.pt"
    history: List[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"U-Net Epoch {epoch}/{cfg.epochs}", leave=False):
            images = images.to(device, non_blocking=pin_mem)
            masks = masks.to(device, non_blocking=pin_mem)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.amp.autocast("cuda", enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(images)
                loss = criterion(logits, masks)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += float(loss.item()) * images.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))
        val_metrics = evaluate_segmentation(model, val_loader, criterion, device) if len(val_ds) > 0 else {"loss": train_loss, "dice": 0.0, "iou": 0.0}
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})

        print(
            f"[Epoch {epoch:02d}] train_loss={train_loss:.4f} | "
            f"val_dice={val_metrics['dice']:.4f} | val_iou={val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_dice": best_dice,
                    "val_iou": val_metrics["iou"],
                    "base_channels": cfg.base_channels,
                },
                best_ckpt,
            )

    test_metrics: Dict[str, float] = {}
    if len(test_ds) > 0 and best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = evaluate_segmentation(model, test_loader, criterion, device)
        print(f"[Test] dice={test_metrics['dice']:.4f} | iou={test_metrics['iou']:.4f}")

    with open(checkpoint_dir / "unet_results.json", "w") as f:
        json.dump({"history": history, "test": test_metrics}, f, indent=2)
    _save_seg_curves(history, checkpoint_dir / "unet_training_curves.png")

    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 U-Net pancreas segmentation.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-train-slices", type=int, default=0, help="Optional cap on train slices (0=all)")
    parser.add_argument("--max-val-slices", type=int, default=0, help="Optional cap on val slices (0=all)")
    args = parser.parse_args()

    cfg = SegmentationConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_channels=args.base_channels,
        num_workers=args.num_workers,
    )
    train_unet(
        args.manifest,
        args.ckpt_dir,
        cfg,
        device_pref=args.device,
        max_train_slices=args.max_train_slices,
        max_val_slices=args.max_val_slices,
    )


if __name__ == "__main__":
    main()
