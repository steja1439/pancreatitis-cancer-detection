"""Crop pancreas ROI with surrounding tissue margin from U-Net or GT masks."""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.models.unet import UNet2D


def compute_padded_bbox(
    mask: np.ndarray, margin_ratio: float = 0.15
) -> Optional[Tuple[int, int, int, int]]:
    """Return (y1, y2, x1, x2) bounding box around non-zero mask pixels with margin."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None

    h, w = mask.shape
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1

    box_h = y_max - y_min
    box_w = x_max - x_min
    pad_y = max(4, int(round(box_h * margin_ratio)))
    pad_x = max(4, int(round(box_w * margin_ratio)))

    y1 = max(0, y_min - pad_y)
    y2 = min(h, y_max + pad_y)
    x1 = max(0, x_min - pad_x)
    x2 = min(w, x_max + pad_x)
    return y1, y2, x1, x2


def crop_roi_from_mask(
    image_2d: np.ndarray,
    mask_2d: np.ndarray,
    margin_ratio: float = 0.15,
    output_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Crop image_2d around mask_2d with margin; fall back to center crop if mask is empty."""
    bbox = compute_padded_bbox(mask_2d, margin_ratio=margin_ratio)
    if bbox is None:
        h, w = image_2d.shape
        ch, cw = int(h * 0.6), int(w * 0.6)
        y1 = (h - ch) // 2
        x1 = (w - cw) // 2
        crop = image_2d[y1 : y1 + ch, x1 : x1 + cw]
    else:
        y1, y2, x1, x2 = bbox
        crop = image_2d[y1:y2, x1:x2]

    crop_u8 = (np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(crop_u8).resize((output_size[1], output_size[0]), Image.BILINEAR)
    return np.asarray(pil_img, dtype=np.float32) / 255.0


@torch.no_grad()
def export_unet_roi_crops(
    seg_manifest_csv: Path,
    checkpoint_path: Path,
    out_dir: Path,
    label_name: str = "normal",
    source_name: str = "Task002_Pancreas",
    margin_ratio: float = 0.15,
    output_size: Tuple[int, int] = (224, 224),
    base_channels: int = 32,
    use_gt_fallback: bool = False,
    export_full_slice: bool = False,
) -> Path:
    """Run trained U-Net on preprocessed slices and save cropped pancreas ROIs + manifest."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_channels = int(state.get("base_channels", base_channels)) if isinstance(state, dict) else base_channels
    model = UNet2D(in_channels=1, num_classes=1, base_channels=ckpt_channels).to(device)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()

    out_dir = Path(out_dir)
    roi_dir = out_dir / "roi_images" / label_name
    roi_dir.mkdir(parents=True, exist_ok=True)
    full_dir = out_dir / "full_images" / label_name
    if export_full_slice:
        full_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(seg_manifest_csv)
    rows = []
    full_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Cropping ROIs with U-Net"):
        data = np.load(row["npz_path"])
        image = data["image"].astype(np.float32)
        gt_mask = (data["mask"] > 0).astype(np.uint8)

        inp = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
        prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()
        pred_mask = (prob >= 0.5).astype(np.uint8)

        if pred_mask.sum() < 10 and use_gt_fallback and gt_mask.sum() > 0:
            mask_to_use = gt_mask
        elif pred_mask.sum() < 10:
            continue
        else:
            mask_to_use = pred_mask

        cropped = crop_roi_from_mask(
            image, mask_to_use, margin_ratio=margin_ratio, output_size=output_size
        )
        out_img_path = roi_dir / f"{Path(row['npz_path']).stem}.png"
        Image.fromarray((cropped * 255.0).astype(np.uint8)).save(out_img_path)

        rows.append(
            {
                "patient_id": row["patient_id"],
                "image_path": str(out_img_path),
                "label": label_name,
                "split": row["split"],
                "source": source_name,
                "stage": "unknown",
            }
        )

        if export_full_slice:
            full_pil = Image.fromarray((np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
                (output_size[1], output_size[0]), Image.BILINEAR
            )
            full_img_path = full_dir / f"{Path(row['npz_path']).stem}.png"
            full_pil.save(full_img_path)
            full_rows.append(
                {
                    "patient_id": row["patient_id"],
                    "image_path": str(full_img_path),
                    "label": label_name,
                    "split": row["split"],
                    "source": source_name,
                    "stage": "unknown",
                }
            )

    out_manifest = out_dir / f"cls_manifest_{label_name}.csv"
    pd.DataFrame(rows).to_csv(out_manifest, index=False)
    print(f"Exported {len(rows)} ROI crops -> {out_manifest}")
    if export_full_slice:
        full_manifest = out_dir / f"cls_manifest_{label_name}_fullslice.csv"
        pd.DataFrame(full_rows).to_csv(full_manifest, index=False)
        print(f"Exported {len(full_rows)} full slices -> {full_manifest}")
    return out_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export U-Net cropped pancreas ROIs.")
    parser.add_argument("--seg-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/classification"))
    parser.add_argument("--label", type=str, default="normal")
    parser.add_argument("--source", type=str, default="Task002_Pancreas")
    parser.add_argument("--margin-ratio", type=float, default=0.15)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--use-gt-fallback", action="store_true")
    parser.add_argument("--export-full-slice", action="store_true")
    args = parser.parse_args()

    export_unet_roi_crops(
        seg_manifest_csv=args.seg_manifest,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        label_name=args.label,
        source_name=args.source,
        margin_ratio=args.margin_ratio,
        base_channels=args.base_channels,
        use_gt_fallback=args.use_gt_fallback,
        export_full_slice=args.export_full_slice,
    )


if __name__ == "__main__":
    main()
