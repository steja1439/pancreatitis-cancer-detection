"""Unified VS Code runner for the Hybrid U-Net + ResNet50-CBAM Pancreatic Cancer Detection pipeline."""

import argparse
from pathlib import Path
from typing import Optional

from src.ablation import run_ablation_suite
from src.config import (
    ClassificationConfig,
    PreprocessConfig,
    ProjectPaths,
    SegmentationConfig,
)
from src.data.build_cls_manifest import (
    create_demo_manifest_from_normal,
    merge_classification_manifests,
)
from src.data.extract_pancreas_archive import extract_task002_pancreas
from src.data.preprocess import preprocess_segmentation_dataset
from src.evaluate import evaluate_checkpoint
from src.explainability.gradcam_shap import generate_explanations
from src.train_classifier import train_classifier
from src.train_segmentation import train_unet
from src.utils.roi_crop import export_unet_roi_crops


def run_full_pipeline(
    archive_path: Optional[Path],
    project_root: Path,
    max_cases: Optional[int] = None,
    seg_epochs: int = 10,
    cls_epochs: int = 10,
    ablation_epochs: int = 5,
    seg_batch_size: int = 8,
    cls_batch_size: int = 16,
    base_channels: int = 16,
    max_train_slices: int = 0,
    max_val_slices: int = 0,
    skip_existing: bool = True,
    run_ablation: bool = True,
    no_pretrained: bool = False,
    cls_manifest_override: Optional[Path] = None,
) -> None:
    """Execute Stage 1 (Extract -> Preprocess -> U-Net -> ROI Crop) and Stage 2 (Train -> Eval -> XAI -> Ablation)."""
    paths = ProjectPaths(root=project_root)
    paths.ensure_dirs()

    task_dir = paths.raw_dir / "Task002_Pancreas"
    ct_dir = task_dir / "CT"
    gt_dir = task_dir / "GroundTruth"

    # 1. Extract Task002_Pancreas if CT/GroundTruth are not yet present
    existing_cts = list(ct_dir.glob("*.nii*")) if ct_dir.exists() else []
    existing_gts = list(gt_dir.glob("*.pkl")) if gt_dir.exists() else []
    if not (skip_existing and existing_cts and existing_gts):
        if archive_path is None:
            raise FileNotFoundError("CT/GroundTruth missing and --archive not provided.")
        extract_task002_pancreas(
            archive_path=archive_path,
            output_dir=paths.raw_dir,
            max_cases=max_cases,
        )
    else:
        print(f"[1/7] Using existing extracted Task002_Pancreas ({len(existing_cts)} CTs, {len(existing_gts)} masks)")

    # 2. Preprocess 3D CT + .pkl masks into 2D slices with patient-level train/val/test split
    seg_manifest = paths.processed_seg_dir / "seg_manifest.csv"
    if not (skip_existing and seg_manifest.exists()):
        print("[2/7] Preprocessing CT volumes into 2D slices...")
        prep_cfg = PreprocessConfig()
        seg_manifest = preprocess_segmentation_dataset(
            ct_dir=ct_dir,
            mask_dir=gt_dir,
            out_dir=paths.processed_seg_dir,
            cfg=prep_cfg,
            max_cases=max_cases,
        )
    else:
        print(f"[2/7] Using existing segmentation manifest: {seg_manifest}")

    # 3. Stage 1: Train & Evaluate U-Net Segmentation
    unet_ckpt = paths.checkpoints_dir / "unet_best.pt"
    if not (skip_existing and unet_ckpt.exists()):
        print("[3/7] Training Stage 1 U-Net...")
        seg_cfg = SegmentationConfig(
            base_channels=base_channels,
            epochs=seg_epochs,
            batch_size=seg_batch_size,
        )
        unet_ckpt = train_unet(
            seg_manifest,
            paths.checkpoints_dir,
            seg_cfg,
            max_train_slices=max_train_slices,
            max_val_slices=max_val_slices,
        )
    else:
        print(f"[3/7] Using existing U-Net checkpoint: {unet_ckpt}")

    # 4. Crop Pancreas ROIs (+ full-slice manifest for ablation)
    normal_roi_manifest = paths.processed_cls_dir / "cls_manifest_normal.csv"
    normal_full_manifest = paths.processed_cls_dir / "cls_manifest_normal_fullslice.csv"
    if not (skip_existing and normal_roi_manifest.exists() and normal_full_manifest.exists()):
        print("[4/7] Cropping pancreas ROIs using trained U-Net...")
        normal_roi_manifest = export_unet_roi_crops(
            seg_manifest_csv=seg_manifest,
            checkpoint_path=unet_ckpt,
            out_dir=paths.processed_cls_dir,
            label_name="normal",
            source_name="Task002_Pancreas",
            base_channels=base_channels,
            use_gt_fallback=True,
            export_full_slice=True,
        )
    else:
        print(f"[4/7] Using existing cropped normal ROI manifest: {normal_roi_manifest}")

    # 5. Resolve Stage 2 3-class manifest (user-provided, combined with web submissions, or demo)
    combined_csv = paths.processed_cls_dir / "cls_manifest_combined.csv"
    if cls_manifest_override is not None and Path(cls_manifest_override).exists():
        cls_manifest = Path(cls_manifest_override)
        print(f"[5/7] Using provided 3-class manifest: {cls_manifest}")
    elif combined_csv.exists():
        cls_manifest = combined_csv
        print(f"[5/7] Using combined 3-class manifest (including user submissions): {cls_manifest}")
    else:
        pan_csv = paths.processed_cls_dir / "cls_manifest_pancreatitis.csv"
        can_csv = paths.processed_cls_dir / "cls_manifest_cancer.csv"
        if pan_csv.exists() and can_csv.exists():
            cls_manifest = merge_classification_manifests(
                [normal_roi_manifest, pan_csv, can_csv],
                paths.processed_cls_dir / "cls_manifest.csv",
            )
            print(f"[5/7] Merged real 3-class manifest: {cls_manifest}")
        else:
            cls_manifest = paths.processed_cls_dir / "demo_cls_manifest.csv"
            if not (skip_existing and cls_manifest.exists()):
                print(
                    "[5/7] External pancreatitis/cancer manifests not found; "
                    "building 3-class demo manifest from real Task002_Pancreas ROIs..."
                )
                cls_manifest = create_demo_manifest_from_normal(
                    normal_roi_manifest, paths.processed_cls_dir, max_per_class=90
                )
            else:
                print(f"[5/7] Using existing 3-class demo manifest: {cls_manifest}")

    # 6. Stage 2: Train ResNet50 + CBAM with Focal Loss & AdamW, then Evaluate + Explain
    cls_ckpt = paths.checkpoints_dir / "resnet50_cbam_focal_best.pt"
    if not (skip_existing and cls_ckpt.exists()):
        print("[6/7] Training Stage 2 ResNet50 + CBAM (Focal Loss + AdamW)...")
        cls_cfg = ClassificationConfig(
            backbone="resnet50_cbam",
            pretrained=not no_pretrained,
            epochs=cls_epochs,
            batch_size=cls_batch_size,
            use_focal_loss=True,
        )
        cls_ckpt, _ = train_classifier(cls_manifest, paths.checkpoints_dir, cls_cfg)
    else:
        print(f"[6/7] Using existing classifier checkpoint: {cls_ckpt}")

    print("[7/7] Running held-out test evaluation & Grad-CAM++/SHAP explanations...")
    evaluate_checkpoint(cls_manifest, cls_ckpt, paths.outputs_dir, split="test", batch_size=cls_batch_size)
    generate_explanations(
        cls_manifest,
        cls_ckpt,
        paths.outputs_dir / "explanations",
        split="test",
        num_samples=6,
    )

    if run_ablation:
        print("[Ablation] Comparing VGG16, DenseNet121, ResNet50, ResNet50+CBAM (CE vs Focal + Full-Slice vs ROI)...")
        # Build a matching 3-class full-slice manifest if demo manifest is active
        full_slice_cls_manifest = None
        if cls_manifest.name == "demo_cls_manifest.csv" and normal_full_manifest.exists():
            full_slice_cls_manifest = create_demo_manifest_from_normal(
                normal_full_manifest,
                paths.processed_cls_dir / "fullslice_demo",
                max_per_class=90,
            )
        run_ablation_suite(
            roi_manifest_csv=cls_manifest,
            out_dir=paths.outputs_dir,
            epochs=ablation_epochs,
            batch_size=cls_batch_size,
            full_slice_manifest_csv=full_slice_cls_manifest,
            pretrained=not no_pretrained,
        )

    print("\nPipeline complete! Artifacts saved under:")
    print(f"  Checkpoints : {paths.checkpoints_dir}")
    print(f"  Outputs     : {paths.outputs_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pancreatic Cancer Detection pipeline locally in VS Code.")
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(r"C:\Users\steja\Downloads\archive (1).zip"),
        help="Path to archive (1).zip",
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--max-cases", type=int, default=None, help="Limit CT volumes for faster CPU runs")
    parser.add_argument("--seg-epochs", type=int, default=10)
    parser.add_argument("--cls-epochs", type=int, default=10)
    parser.add_argument("--ablation-epochs", type=int, default=5)
    parser.add_argument("--seg-batch-size", type=int, default=8)
    parser.add_argument("--cls-batch-size", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--max-train-slices", type=int, default=0)
    parser.add_argument("--max-val-slices", type=int, default=0)
    parser.add_argument("--cls-manifest", type=Path, default=None, help="Optional pre-built 3-class manifest CSV")
    parser.add_argument("--force", action="store_true", help="Re-run even if checkpoints/manifests exist")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    run_full_pipeline(
        archive_path=args.archive,
        project_root=args.project_root,
        max_cases=args.max_cases,
        seg_epochs=args.seg_epochs,
        cls_epochs=args.cls_epochs,
        ablation_epochs=args.ablation_epochs,
        seg_batch_size=args.seg_batch_size,
        cls_batch_size=args.cls_batch_size,
        base_channels=args.base_channels,
        max_train_slices=args.max_train_slices,
        max_val_slices=args.max_val_slices,
        skip_existing=not args.force,
        run_ablation=not args.skip_ablation,
        no_pretrained=args.no_pretrained,
        cls_manifest_override=args.cls_manifest,
    )


if __name__ == "__main__":
    main()
