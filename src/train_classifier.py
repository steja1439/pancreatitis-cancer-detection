"""Stage 2: Train ResNet50+CBAM or baseline classifiers with Focal Loss and AdamW."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CLASS_NAMES, CLASS_TO_IDX, ClassificationConfig, default_num_workers
from src.data.datasets import PancreasClassificationDataset
from src.losses.focal_loss import FocalLoss, compute_class_alpha
from src.models.classifier import build_classifier
from src.utils.metrics import compute_classification_metrics


@torch.no_grad()
def predict_classifier(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference and return (y_true, y_probs)."""
    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        ys.append(labels.numpy())
        probs.append(p)

    return np.concatenate(ys, axis=0), np.concatenate(probs, axis=0)


def _save_cls_curves(history: List[dict], tag: str, out_path: Path) -> None:
    """Save training loss and validation accuracy/F1 curves."""
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].set_title(f"{tag} Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["val_acc"] for h in history], label="Val Accuracy")
    axes[1].plot(epochs, [h["val_f1"] for h in history], label="Val Macro-F1")
    axes[1].set_title(f"{tag} Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def train_classifier(
    manifest_csv: Path,
    checkpoint_dir: Path,
    cfg: ClassificationConfig,
    run_name: str = "",
    device_pref: str = "auto",
) -> Tuple[Path, Dict[str, object]]:
    """Train a Stage 2 classifier and evaluate on the held-out test split."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tag = run_name or f"{cfg.backbone}_{'focal' if cfg.use_focal_loss else 'ce'}"

    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_pref)
    use_amp = cfg.use_amp and device.type == "cuda"
    pin_mem = device.type == "cuda"

    train_ds = PancreasClassificationDataset(manifest_csv, split="train", augment=True)
    val_ds = PancreasClassificationDataset(manifest_csv, split="val", augment=False)
    test_ds = PancreasClassificationDataset(manifest_csv, split="test", augment=False)
    if len(train_ds) == 0:
        raise ValueError(f"No 'train' samples found in {manifest_csv}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_mem
    )

    model = build_classifier(
        backbone=cfg.backbone,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)

    train_labels = np.array(
        [
            CLASS_TO_IDX[str(v).strip().lower()] if isinstance(v, str) else int(v)
            for v in train_ds.df["label"]
        ]
    )
    if cfg.use_focal_loss:
        alpha = compute_class_alpha(train_labels, num_classes=cfg.num_classes).to(device)
        criterion: nn.Module = FocalLoss(alpha=alpha, gamma=cfg.focal_gamma)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    best_f1 = -1.0
    best_ckpt = checkpoint_dir / f"{tag}_best.pt"
    history: List[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in tqdm(train_loader, desc=f"[{tag}] Epoch {epoch}/{cfg.epochs}", leave=False):
            images = images.to(device, non_blocking=pin_mem)
            labels = labels.to(device, non_blocking=pin_mem)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.amp.autocast("cuda", enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                logits = model(images)
                loss = criterion(logits, labels)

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

        if len(val_ds) > 0:
            val_true, val_probs = predict_classifier(model, val_loader, device)
            val_metrics = compute_classification_metrics(val_true, val_probs, CLASS_NAMES)
            val_f1 = float(val_metrics["f1_macro"])
            val_acc = float(val_metrics["accuracy"])
        else:
            val_f1 = 0.0
            val_acc = 0.0
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc, "val_f1": val_f1})

        print(f"[{tag} Ep {epoch:02d}] loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_f1 >= best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": cfg.backbone,
                    "use_focal_loss": cfg.use_focal_loss,
                    "num_classes": cfg.num_classes,
                    "model_state_dict": model.state_dict(),
                    "val_f1": best_f1,
                },
                best_ckpt,
            )

    test_metrics: Dict[str, object] = {}
    if len(test_ds) > 0 and best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_true, test_probs = predict_classifier(model, test_loader, device)
        test_metrics = compute_classification_metrics(test_true, test_probs, CLASS_NAMES)
        print(
            f"[{tag} Test] acc={test_metrics['accuracy']:.4f} | "
            f"f1={test_metrics['f1_macro']:.4f} | auc={test_metrics['roc_auc_ovr']}"
        )

    with open(checkpoint_dir / f"{tag}_results.json", "w") as f:
        json.dump({"history": history, "test": test_metrics}, f, indent=2)
    _save_cls_curves(history, tag, checkpoint_dir / f"{tag}_training_curves.png")

    return best_ckpt, test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 pancreatic disease classifier.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50_cbam",
        choices=["resnet50_cbam", "resnet50", "densenet121", "vgg16"],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--no-focal", action="store_true", help="Use CrossEntropy instead of Focal Loss")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = ClassificationConfig(
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        focal_gamma=args.gamma,
        use_focal_loss=not args.no_focal,
        num_workers=args.num_workers,
    )
    train_classifier(args.manifest, args.ckpt_dir, cfg, device_pref=args.device)


if __name__ == "__main__":
    main()
