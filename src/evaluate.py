"""Evaluate trained Stage 2 classifier with source-bias and stage-specific breakdowns."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize
import torch
from torch.utils.data import DataLoader

from src.config import CLASS_NAMES, default_num_workers
from src.data.datasets import PancreasClassificationDataset
from src.models.classifier import build_classifier
from src.train_classifier import predict_classifier
from src.utils.metrics import compute_classification_metrics, compute_subgroup_breakdown


def save_confusion_matrix_plot(cm: np.ndarray, class_names: tuple, out_path: Path) -> None:
    """Save a labeled confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="Ground Truth",
        title="Pancreatic Disease Confusion Matrix",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_curves_plot(
    y_true: np.ndarray, y_probs: np.ndarray, class_names: tuple, out_path: Path
) -> None:
    """Save one-vs-rest ROC curves for all classes present in y_true."""
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    if y_bin.ndim == 1:
        y_bin = y_bin[:, None]

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    plotted = False
    for i, name in enumerate(class_names):
        if i >= y_bin.shape[1] or y_bin[:, i].sum() == 0 or y_bin[:, i].sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
        plotted = True

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.05],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="One-vs-Rest ROC Curves",
    )
    if plotted:
        ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def evaluate_checkpoint(
    manifest_csv: Path,
    checkpoint_path: Path,
    out_dir: Path,
    split: str = "test",
    batch_size: int = 32,
    num_workers: int = default_num_workers(),
) -> dict:
    """Run full evaluation including source-bias and stage-specific metrics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    backbone = ckpt.get("backbone", "resnet50_cbam")
    num_classes = ckpt.get("num_classes", len(CLASS_NAMES))

    model = build_classifier(backbone=backbone, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    ds = PancreasClassificationDataset(manifest_csv, split=split, augment=False)
    if len(ds) == 0:
        raise ValueError(f"No samples found for split='{split}' in {manifest_csv}")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    y_true, y_probs = predict_classifier(model, loader, device)
    metrics = compute_classification_metrics(y_true, y_probs, CLASS_NAMES)
    metrics["source_bias_breakdown"] = compute_subgroup_breakdown(
        ds.df, y_true, y_probs, group_col="source", class_names=CLASS_NAMES
    )
    metrics["stage_specific_breakdown"] = compute_subgroup_breakdown(
        ds.df, y_true, y_probs, group_col="stage", class_names=CLASS_NAMES
    )

    stem = Path(checkpoint_path).stem
    report_path = out_dir / f"{stem}_{split}_eval.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2)

    cm = np.asarray(metrics["confusion_matrix"])
    save_confusion_matrix_plot(cm, CLASS_NAMES, out_dir / f"{stem}_{split}_cm.png")
    save_roc_curves_plot(y_true, y_probs, CLASS_NAMES, out_dir / f"{stem}_{split}_roc.png")
    print(f"Saved evaluation report -> {report_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 classifier.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    args = parser.parse_args()

    evaluate_checkpoint(
        args.manifest,
        args.checkpoint,
        args.out_dir,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
