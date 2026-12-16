"""Run baseline comparisons (VGG16, DenseNet121, ResNet50) and ablation experiments."""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import ClassificationConfig, default_num_workers
from src.train_classifier import train_classifier


EXPERIMENTS: List[Tuple[str, str, bool]] = [
    ("vgg16_ce", "vgg16", False),
    ("densenet121_ce", "densenet121", False),
    ("resnet50_ce", "resnet50", False),
    ("resnet50_focal", "resnet50", True),
    ("resnet50_cbam_ce", "resnet50_cbam", False),
    ("resnet50_cbam_focal", "resnet50_cbam", True),
]


def run_ablation_suite(
    roi_manifest_csv: Path,
    out_dir: Path,
    epochs: int = 25,
    batch_size: int = 32,
    full_slice_manifest_csv: Path = None,
    pretrained: bool = True,
    num_workers: int = default_num_workers(),
) -> Path:
    """Train and compare baselines + CBAM/Focal/Segmentation ablations into one CSV table."""
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "ablation_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []

    runs = [(name, backbone, focal, roi_manifest_csv, "unet_roi") for name, backbone, focal in EXPERIMENTS]
    if full_slice_manifest_csv is not None:
        runs.append(("resnet50_cbam_focal_fullslice", "resnet50_cbam", True, full_slice_manifest_csv, "full_slice"))

    for run_name, backbone, use_focal, manifest, input_mode in runs:
        cfg = ClassificationConfig(
            backbone=backbone,
            pretrained=pretrained,
            epochs=epochs,
            batch_size=batch_size,
            use_focal_loss=use_focal,
            num_workers=num_workers,
        )
        _, metrics = train_classifier(manifest, ckpt_dir, cfg, run_name=run_name)
        rows.append(
            {
                "experiment": run_name,
                "input_mode": input_mode,
                "backbone": backbone,
                "loss": "focal" if use_focal else "cross_entropy",
                "accuracy": metrics.get("accuracy"),
                "precision_macro": metrics.get("precision_macro"),
                "sensitivity_macro": metrics.get("sensitivity_macro"),
                "specificity_macro": metrics.get("specificity_macro"),
                "f1_macro": metrics.get("f1_macro"),
                "roc_auc_ovr": metrics.get("roc_auc_ovr"),
            }
        )

    summary_path = out_dir / "ablation_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"Saved baseline & ablation comparison table -> {summary_path}")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline and ablation experiments.")
    parser.add_argument("--roi-manifest", type=Path, required=True)
    parser.add_argument("--full-slice-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    run_ablation_suite(
        roi_manifest_csv=args.roi_manifest,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        full_slice_manifest_csv=args.full_slice_manifest,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
