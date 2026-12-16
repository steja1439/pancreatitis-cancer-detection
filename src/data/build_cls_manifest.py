"""Combine class-specific ROI manifests, ingest class folders, or build demo/smoke data."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASS_NAMES, PreprocessConfig
from src.data.preprocess import assign_patient_splits


def merge_classification_manifests(manifest_paths: List[Path], out_csv: Path, seed: int = 42) -> Path:
    """Merge per-class CSV manifests and enforce patient-level splits without leakage."""
    frames = [pd.read_csv(p) for p in manifest_paths]
    merged = pd.concat(frames, ignore_index=True)

    cfg = PreprocessConfig(seed=seed)
    if "split" not in merged.columns or merged["split"].isna().any():
        merged = assign_patient_splits(merged, cfg.train_ratio, cfg.val_ratio, seed=seed)
    else:
        # Ensure patients appearing in multiple classes/sources stay in one split.
        patient_split = merged.groupby("patient_id")["split"].first().to_dict()
        merged["split"] = merged["patient_id"].map(patient_split)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"Merged {len(merged)} ROI rows across classes:\n{merged['label'].value_counts()}")
    return out_csv


def ingest_class_directories(
    class_dirs: Dict[str, Optional[Path]],
    out_csv: Path,
    source_map: Optional[Dict[str, str]] = None,
    seed: int = 42,
) -> Path:
    """Scan folders of 2D ROI images (.png/.jpg/.npy/.npz) per class into a patient-split manifest."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".npy", ".npz"}
    rows: List[dict] = []

    for cls_name, folder in class_dirs.items():
        if folder is None:
            continue
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"Class directory for '{cls_name}' not found: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        src_name = (source_map or {}).get(cls_name, f"local_{cls_name}")
        for fpath in files:
            # Infer patient ID from parent subfolder if nested, otherwise filename stem prefix.
            if fpath.parent != folder:
                pid = f"{cls_name}_{fpath.parent.name}"
            else:
                pid = f"{cls_name}_{fpath.stem.split('_z')[0].split('_s')[0]}"
            rows.append(
                {
                    "patient_id": pid,
                    "image_path": str(fpath),
                    "label": cls_name,
                    "source": src_name,
                    "stage": "unknown",
                }
            )

    if not rows:
        raise ValueError("No image files found in the provided class directories.")

    cfg = PreprocessConfig(seed=seed)
    df = assign_patient_splits(pd.DataFrame(rows), cfg.train_ratio, cfg.val_ratio, seed=seed)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Ingested {len(df)} images across classes:\n{df['label'].value_counts()}")
    return out_csv


def create_demo_manifest_from_normal(
    normal_manifest_csv: Path,
    out_dir: Path,
    max_per_class: int = 90,
    seed: int = 42,
) -> Path:
    """Build a 3-class demo manifest using real Task002_Pancreas ROIs + synthetic lesion counterparts.

    NOTE: archive (1).zip only contains Task002_Pancreas segmentation data (no cancer/pancreatitis labels).
    This helper keeps the real U-Net cropped normal ROIs and synthesizes labeled pancreatitis/cancer
    counterparts solely so Stage 2 training, evaluation, XAI, and ablation can be verified end-to-end
    before external PANORAMA / hospital datasets are supplied.
    """
    out_dir = Path(out_dir)
    df_norm = pd.read_csv(normal_manifest_csv)
    if len(df_norm) == 0:
        raise ValueError(f"Normal manifest is empty: {normal_manifest_csv}")

    rng = np.random.default_rng(seed)
    patients = sorted(df_norm["patient_id"].unique())
    rng.shuffle(patients)

    # Partition real normal patients into 3 disjoint groups so there is zero patient overlap.
    n_groups = np.array_split(patients, 3)
    group_labels = ["normal", "pancreatitis", "cancer"]
    rows: List[dict] = []

    for cls_name, group_pids in zip(group_labels, n_groups):
        sub = df_norm[df_norm["patient_id"].isin(set(group_pids))].copy()
        if max_per_class and len(sub) > max_per_class:
            # Sample uniformly across all patients in the group rather than taking first few patients.
            per_pat = max(1, max_per_class // max(1, len(group_pids)))
            sub = (
                sub.groupby("patient_id", group_keys=False)
                .head(per_pat)
                .iloc[:max_per_class]
                .copy()
            )

        if cls_name == "normal":
            for _, row in sub.iterrows():
                rows.append(
                    {
                        "patient_id": str(row["patient_id"]),
                        "image_path": str(row["image_path"]),
                        "label": "normal",
                        "source": str(row.get("source", "Task002_Pancreas")),
                        "stage": "none",
                    }
                )
        else:
            cls_dir = out_dir / "demo_rois" / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx, (_, row) in enumerate(sub.iterrows()):
                arr = np.asarray(Image.open(row["image_path"]).convert("L"), dtype=np.float32) / 255.0
                h, w = arr.shape
                yy, xx = np.ogrid[:h, :w]
                if cls_name == "pancreatitis":
                    # Diffuse swelling + mild heterogeneous texture perturbation
                    cy, cx = h // 2 + int(rng.integers(-12, 13)), w // 2 + int(rng.integers(-12, 13))
                    blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 32.0**2))
                    arr = np.clip(arr + 0.16 * blob + rng.normal(0.0, 0.03, arr.shape), 0.0, 1.0)
                    stage = "acute_demo"
                else:
                    # Focal hypodense/hyperdense mass lesion perturbation
                    cy, cx = h // 2 + int(rng.integers(-18, 19)), w // 2 + int(rng.integers(-18, 19))
                    r = float(rng.uniform(14.0, 24.0))
                    lesion = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * r**2))
                    arr = np.clip(arr - 0.30 * lesion + 0.10 * (lesion > 0.2), 0.0, 1.0)
                    stage = "early" if idx % 2 == 0 else "advanced"

                out_img = cls_dir / f"{cls_name}_{Path(row['image_path']).name}"
                Image.fromarray((arr * 255.0).astype(np.uint8)).save(out_img)
                rows.append(
                    {
                        "patient_id": f"{cls_name}_{row['patient_id']}",
                        "image_path": str(out_img),
                        "label": cls_name,
                        "source": "synthetic_demo_from_Task002",
                        "stage": stage,
                    }
                )

    cfg = PreprocessConfig(seed=seed)
    df = assign_patient_splits(pd.DataFrame(rows), cfg.train_ratio, cfg.val_ratio, seed=seed)
    out_csv = out_dir / "demo_cls_manifest.csv"
    df.to_csv(out_csv, index=False)
    print(f"Created 3-class demo manifest ({len(df)} ROIs) -> {out_csv}")
    print(df.groupby(["split", "label"]).size())
    return out_csv


def create_smoke_test_dataset(out_dir: Path, patients_per_class: int = 6, slices_per_patient: int = 4) -> Path:
    """Generate a tiny synthetic 3-class ROI dataset to verify Stage 2 + XAI end-to-end."""
    out_dir = Path(out_dir)
    rng = np.random.default_rng(42)
    rows = []

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = out_dir / "smoke_rois" / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for p in range(patients_per_class):
            pid = f"smoke_{cls_name}_{p:02d}"
            for s in range(slices_per_patient):
                img = rng.normal(loc=0.35 + 0.1 * cls_idx, scale=0.12, size=(224, 224))
                if cls_idx == 2:
                    img[85:135, 85:135] += 0.28
                elif cls_idx == 1:
                    img[70:150, 70:150] += 0.12
                img_u8 = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
                fpath = cls_dir / f"{pid}_s{s:02d}.png"
                Image.fromarray(img_u8).save(fpath)
                rows.append(
                    {
                        "patient_id": pid,
                        "image_path": str(fpath),
                        "label": cls_name,
                        "source": "synthetic_smoke",
                        "stage": "early" if cls_name == "cancer" and p % 2 == 0 else "unknown",
                    }
                )

    df = assign_patient_splits(pd.DataFrame(rows), train_ratio=0.65, val_ratio=0.15, seed=42)
    manifest_path = out_dir / "smoke_cls_manifest.csv"
    df.to_csv(manifest_path, index=False)
    print(f"Created smoke-test manifest -> {manifest_path}")
    return manifest_path


def _assign_split_for_patient(existing_df: pd.DataFrame, patient_id: str, label: str) -> str:
    """Preserve split if patient_id already exists; otherwise keep ~70/15/15 train/val/test balance."""
    if len(existing_df) > 0 and "patient_id" in existing_df.columns:
        matched = existing_df[existing_df["patient_id"].astype(str) == str(patient_id)]
        if len(matched) > 0 and "split" in matched.columns:
            return str(matched.iloc[0]["split"])
        cls_df = existing_df[existing_df["label"].astype(str) == str(label)]
        n_patients = cls_df["patient_id"].nunique() if len(cls_df) > 0 else 0
    else:
        n_patients = 0

    mod = n_patients % 7
    if mod == 5:
        return "val"
    if mod == 6:
        return "test"
    return "train"


def rebuild_combined_manifest(
    user_manifest_csv: Path,
    base_manifest_candidates: List[Path],
    combined_out_csv: Path,
) -> Path:
    """Merge existing base classification manifest with user-submitted records without patient leakage."""
    frames: List[pd.DataFrame] = []
    for cand in base_manifest_candidates:
        if cand.exists():
            frames.append(pd.read_csv(cand))
            break
    if user_manifest_csv.exists():
        frames.append(pd.read_csv(user_manifest_csv))

    if not frames:
        raise FileNotFoundError("No base or user manifest available to combine.")

    merged = pd.concat(frames, ignore_index=True)
    if "scan_date" not in merged.columns:
        merged["scan_date"] = ""
    else:
        merged["scan_date"] = merged["scan_date"].fillna("")
    if "submitted_at" not in merged.columns:
        merged["submitted_at"] = ""
    else:
        merged["submitted_at"] = merged["submitted_at"].fillna("")

    patient_split = merged.groupby("patient_id")["split"].first().to_dict()
    merged["split"] = merged["patient_id"].map(patient_split)

    combined_out_csv = Path(combined_out_csv)
    combined_out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(combined_out_csv, index=False)
    return combined_out_csv


def append_user_record_to_dataset(
    roi_image_path: Path,
    patient_id: str,
    scan_date: str,
    label: str,
    user_dataset_dir: Path,
    base_manifest_candidates: Optional[List[Path]] = None,
    combined_out_csv: Optional[Path] = None,
    stage: str = "unknown",
    source: str = "web_upload",
    predicted_label: str = "",
    confidence: Optional[float] = None,
) -> Dict[str, object]:
    """Persist a user-submitted ROI image and metadata (including scan_date) to the dataset."""
    clean_label = label.strip().lower()
    if clean_label not in CLASS_NAMES:
        raise ValueError(f"Invalid label '{label}'. Must be one of {CLASS_NAMES}.")

    clean_date = (scan_date or "").strip()
    if not clean_date:
        raise ValueError("Scan/entry date is required.")
    try:
        datetime.strptime(clean_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Invalid date format '{clean_date}'. Expected YYYY-MM-DD.") from exc

    clean_pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", (patient_id or "Patient").strip()) or "Patient"
    user_dataset_dir = Path(user_dataset_dir)
    images_dir = user_dataset_dir / "images" / clean_label
    images_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    dst_img = images_dir / f"{clean_pid}_{clean_date}_{timestamp}.png"
    shutil.copy2(roi_image_path, dst_img)

    user_manifest_csv = user_dataset_dir / "user_cls_manifest.csv"
    existing_user_df = pd.read_csv(user_manifest_csv) if user_manifest_csv.exists() else pd.DataFrame()

    # Check both base and user manifests so an existing patient always keeps their original split.
    split_ref_frames: List[pd.DataFrame] = []
    if base_manifest_candidates:
        for cand in base_manifest_candidates:
            if cand.exists():
                split_ref_frames.append(pd.read_csv(cand))
                break
    if len(existing_user_df) > 0:
        split_ref_frames.append(existing_user_df)
    split_ref_df = pd.concat(split_ref_frames, ignore_index=True) if split_ref_frames else pd.DataFrame()

    assigned_split = _assign_split_for_patient(split_ref_df, clean_pid, clean_label)
    record = {
        "patient_id": clean_pid,
        "scan_date": clean_date,
        "image_path": str(dst_img),
        "label": clean_label,
        "split": assigned_split,
        "source": (source or "web_upload").strip(),
        "stage": (stage or "unknown").strip(),
        "predicted_label": predicted_label,
        "confidence": round(float(confidence), 4) if confidence is not None else "",
        "submitted_at": datetime.now().isoformat(timespec="seconds"),
    }

    updated_user_df = pd.concat([existing_user_df, pd.DataFrame([record])], ignore_index=True)
    updated_user_df.to_csv(user_manifest_csv, index=False)

    combined_path_str = ""
    combined_count = len(updated_user_df)
    if combined_out_csv is not None and base_manifest_candidates is not None:
        combined_path = rebuild_combined_manifest(
            user_manifest_csv=user_manifest_csv,
            base_manifest_candidates=base_manifest_candidates,
            combined_out_csv=combined_out_csv,
        )
        combined_path_str = str(combined_path)
        combined_count = len(pd.read_csv(combined_path))

    return {
        "record": record,
        "user_manifest_path": str(user_manifest_csv),
        "user_total": len(updated_user_df),
        "combined_manifest_path": combined_path_str,
        "combined_total": combined_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge classification manifests, ingest folders, or create demo/smoke data.")
    parser.add_argument("--manifests", nargs="*", type=Path, default=[])
    parser.add_argument("--out-csv", type=Path, default=Path("data/processed/classification/cls_manifest.csv"))
    parser.add_argument("--smoke-dir", type=Path, default=None)
    parser.add_argument("--demo-from-normal", type=Path, default=None, help="Normal ROI CSV to build 3-class demo")
    parser.add_argument("--max-per-class", type=int, default=90)
    parser.add_argument("--normal-dir", type=Path, default=None)
    parser.add_argument("--pancreatitis-dir", type=Path, default=None)
    parser.add_argument("--cancer-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.smoke_dir is not None:
        create_smoke_test_dataset(args.smoke_dir)
    elif args.demo_from_normal is not None:
        create_demo_manifest_from_normal(
            args.demo_from_normal, args.out_csv.parent, max_per_class=args.max_per_class
        )
    elif any(d is not None for d in (args.normal_dir, args.pancreatitis_dir, args.cancer_dir)):
        ingest_class_directories(
            {
                "normal": args.normal_dir,
                "pancreatitis": args.pancreatitis_dir,
                "cancer": args.cancer_dir,
            },
            args.out_csv,
        )
    elif args.manifests:
        merge_classification_manifests(args.manifests, args.out_csv)
    else:
        raise ValueError("Provide --manifests, --normal-dir/--pancreatitis-dir/--cancer-dir, --demo-from-normal, or --smoke-dir.")


if __name__ == "__main__":
    main()
