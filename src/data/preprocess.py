"""CT preprocessing: HU windowing, voxel resampling, normalization, and slice extraction."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from src.config import PreprocessConfig
from src.data.evalseg_loader import load_ct_volume, load_mask_volume


def apply_ct_window(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Clip CT intensities to the soft-tissue window and normalize to [0, 1]."""
    clipped = np.clip(volume.astype(np.float32), hu_min, hu_max)
    return (clipped - hu_min) / (hu_max - hu_min)


def resample_volume(
    volume: np.ndarray,
    current_spacing: Optional[np.ndarray],
    target_spacing: Tuple[float, float, float],
    is_mask: bool = False,
) -> np.ndarray:
    """Resample a 3D volume to target voxel spacing."""
    if current_spacing is None or np.any(current_spacing <= 0):
        return volume
    zoom_factors = tuple(float(c) / float(t) for c, t in zip(current_spacing, target_spacing))
    order = 0 if is_mask else 1
    return zoom(volume, zoom=zoom_factors, order=order)


def resize_slice(slice_2d: np.ndarray, target_hw: Tuple[int, int], is_mask: bool = False) -> np.ndarray:
    """Resize a 2D axial slice to target height and width."""
    h, w = slice_2d.shape
    th, tw = target_hw
    if (h, w) == (th, tw):
        return slice_2d
    order = 0 if is_mask else 1
    return zoom(slice_2d, zoom=(th / h, tw / w), order=order)


def find_ct_mask_pairs(ct_dir: Path, mask_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Match CT files to ground-truth masks by stem (e.g., 021.nii <-> 021.pkl)."""
    ct_map: Dict[str, Path] = {}
    for path in sorted(ct_dir.iterdir()):
        if path.is_file() and (
            path.name.endswith(".nii") or path.name.endswith(".nii.gz") or path.name.endswith(".npy")
        ):
            stem = path.name.replace(".nii.gz", "").replace(".nii", "").replace(".npy", "")
            ct_map[stem] = path

    pairs: List[Tuple[str, Path, Path]] = []
    for mask_path in sorted(mask_dir.iterdir()):
        if not mask_path.is_file():
            continue
        stem = (
            mask_path.name.replace(".nii.gz", "")
            .replace(".nii", "")
            .replace(".pkl", "")
            .replace(".npy", "")
        )
        if stem in ct_map:
            pairs.append((stem, ct_map[stem], mask_path))
    return pairs


def assign_patient_splits(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Split dataframe by patient_id into train, val, and test without leakage.

    When a 'label' column is present, patients are split per class so every class
    is represented across train, val, and test.
    """
    df = df.copy()
    if "label" in df.columns:
        rng = np.random.default_rng(seed)
        patient_split: Dict[str, str] = {}
        for _, grp in df.groupby("label"):
            pids = sorted(grp["patient_id"].unique())
            rng.shuffle(pids)
            n = len(pids)
            if n < 3:
                for p in pids:
                    patient_split.setdefault(p, "train")
                continue
            n_test = max(1, int(round(n * max(0.05, 1.0 - train_ratio - val_ratio))))
            n_val = max(1, int(round(n * val_ratio)))
            if n_test + n_val >= n:
                n_test = 1
                n_val = 1
            for p in pids[:n_test]:
                patient_split.setdefault(p, "test")
            for p in pids[n_test : n_test + n_val]:
                patient_split.setdefault(p, "val")
            for p in pids[n_test + n_val :]:
                patient_split.setdefault(p, "train")
        df["split"] = df["patient_id"].map(patient_split)
        return df

    patients = df["patient_id"].unique()
    if len(patients) < 3:
        df["split"] = "train"
        return df

    test_ratio = max(0.05, 1.0 - train_ratio - val_ratio)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(gss1.split(df, groups=df["patient_id"]))

    train_val_df = df.iloc[train_val_idx]
    val_rel = val_ratio / (train_ratio + val_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed)
    train_sub_idx, val_sub_idx = next(
        gss2.split(train_val_df, groups=train_val_df["patient_id"])
    )

    df["split"] = "train"
    df.iloc[train_val_df.index[val_sub_idx], df.columns.get_loc("split")] = "val"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"
    return df


def _preprocess_single_case(
    args: Tuple[int, str, Path, Path, Path, PreprocessConfig]
) -> List[dict]:
    """Preprocess one 3D CT + mask pair into 2D .npz slices."""
    idx, patient_id, ct_path, mask_path, slices_dir, cfg = args
    ct_vol, ct_spacing = load_ct_volume(ct_path)
    mask_vol, mask_spacing = load_mask_volume(mask_path)

    if ct_vol.shape != mask_vol.shape:
        raise ValueError(
            f"Shape mismatch for {patient_id}: CT {ct_vol.shape} vs mask {mask_vol.shape}"
        )

    spacing = ct_spacing if ct_spacing is not None else mask_spacing
    ct_vol = apply_ct_window(ct_vol, cfg.hu_min, cfg.hu_max)
    ct_vol = resample_volume(ct_vol, spacing, cfg.target_spacing, is_mask=False)
    mask_vol = resample_volume(mask_vol, spacing, cfg.target_spacing, is_mask=True)
    mask_binary = (mask_vol > 0).astype(np.uint8)

    num_slices = ct_vol.shape[2]
    pos_indices = [
        z for z in range(num_slices) if int(mask_binary[:, :, z].sum()) >= cfg.min_pancreas_pixels
    ]
    neg_candidates = [z for z in range(num_slices) if z not in set(pos_indices)]
    num_neg = int(len(pos_indices) * cfg.negative_slice_ratio)
    rng = np.random.default_rng(cfg.seed + idx)
    neg_indices = (
        rng.choice(neg_candidates, size=min(num_neg, len(neg_candidates)), replace=False).tolist()
        if neg_candidates and num_neg > 0
        else []
    )

    case_records: List[dict] = []
    for z in sorted(pos_indices + neg_indices):
        ct_slice = resize_slice(ct_vol[:, :, z], cfg.seg_image_size, is_mask=False).astype(
            np.float32
        )
        mask_slice = resize_slice(mask_binary[:, :, z], cfg.seg_image_size, is_mask=True).astype(
            np.uint8
        )
        slice_file = slices_dir / f"{patient_id}_z{z:04d}.npz"
        np.savez_compressed(slice_file, image=ct_slice, mask=mask_slice)
        case_records.append(
            {
                "patient_id": patient_id,
                "slice_idx": int(z),
                "has_pancreas": int(mask_slice.sum() > 0),
                "pancreas_pixels": int(mask_slice.sum()),
                "npz_path": str(slice_file),
            }
        )
    return case_records


def preprocess_segmentation_dataset(
    ct_dir: Path,
    mask_dir: Path,
    out_dir: Path,
    cfg: PreprocessConfig,
    max_cases: Optional[int] = None,
    workers: int = 0,
) -> Path:
    """Convert 3D CT + mask volumes into compact 2D .npz slices and a split manifest CSV."""
    out_dir = Path(out_dir)
    slices_dir = out_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_ct_mask_pairs(ct_dir, mask_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching CT/mask pairs found in {ct_dir} and {mask_dir}")
    if max_cases is not None:
        pairs = pairs[:max_cases]

    tasks = [
        (idx, patient_id, ct_path, mask_path, slices_dir, cfg)
        for idx, (patient_id, ct_path, mask_path) in enumerate(pairs)
    ]
    if workers <= 0:
        workers = min(4, max(1, (os.cpu_count() or 2) // 2))

    records: List[dict] = []
    if workers == 1 or len(tasks) <= 2:
        for task in tqdm(tasks, desc="Preprocessing CT volumes"):
            records.extend(_preprocess_single_case(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_preprocess_single_case, task) for task in tasks]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Preprocessing CT volumes ({workers} workers)",
            ):
                records.extend(fut.result())

    records.sort(key=lambda r: (r["patient_id"], r["slice_idx"]))

    manifest_df = pd.DataFrame(records)
    manifest_df = assign_patient_splits(
        manifest_df,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
    )
    manifest_path = out_dir / "seg_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Saved {len(manifest_df)} slices across {manifest_df['patient_id'].nunique()} patients -> {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CT & GroundTruth into 2D slices.")
    parser.add_argument("--ct-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/segmentation"))
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()

    cfg = PreprocessConfig()
    preprocess_segmentation_dataset(
        ct_dir=args.ct_dir,
        mask_dir=args.mask_dir,
        out_dir=args.out_dir,
        cfg=cfg,
        max_cases=args.max_cases,
    )


if __name__ == "__main__":
    main()
