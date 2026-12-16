"""Single-image / CT-slice inference with U-Net ROI cropping, ResNet50-CBAM, Grad-CAM++, and SHAP."""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from src.config import CLASS_NAMES, PreprocessConfig
from src.data.datasets import IMAGENET_MEAN, IMAGENET_STD
from src.data.evalseg_loader import load_ct_volume
from src.data.preprocess import apply_ct_window, resize_slice
from src.explainability.gradcam_shap import compute_gradcam_plusplus, compute_shap_map, denormalize_image
from src.models.classifier import build_classifier, disable_inplace_relu, get_gradcam_target_layer
from src.models.unet import UNet2D
from src.utils.roi_crop import crop_roi_from_mask


def load_slice_from_input(
    input_path: Path, slice_idx: Optional[int], cfg: PreprocessConfig
) -> Tuple[np.ndarray, int, int]:
    """Load a normalized [0, 1] 2D image and return (slice_2d, used_slice_idx, total_slices)."""
    suffix = input_path.name.lower()
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        vol, _ = load_ct_volume(input_path)
        total_slices = int(vol.shape[2])
        z = slice_idx if slice_idx is not None else total_slices // 2
        z = max(0, min(z, total_slices - 1))
        sl = apply_ct_window(vol[:, :, z], cfg.hu_min, cfg.hu_max)
        return resize_slice(sl, cfg.seg_image_size, is_mask=False).astype(np.float32), z, total_slices

    if suffix.endswith(".npz"):
        arr = np.load(input_path)["image"].astype(np.float32)
        return resize_slice(np.clip(arr, 0.0, 1.0), cfg.seg_image_size, is_mask=False), 0, 1

    if suffix.endswith(".npy"):
        arr = np.load(input_path).astype(np.float32)
        return resize_slice(np.clip(arr, 0.0, 1.0), cfg.seg_image_size, is_mask=False), 0, 1

    arr = np.asarray(Image.open(input_path).convert("L"), dtype=np.float32) / 255.0
    return resize_slice(arr, cfg.seg_image_size, is_mask=False), 0, 1


def _render_panel(fig_path: Path, render_fn) -> str:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    render_fn(fig, ax)
    ax.axis("off")
    fig.tight_layout(pad=0.25)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    return str(fig_path)


def prepare_roi_image(
    input_path: Path,
    unet_ckpt_path: Optional[Path] = None,
    slice_idx: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, int, int, float]:
    """Load scan slice, optionally segment pancreas with U-Net, and return cropped ROI array."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PreprocessConfig()
    slice_2d, used_slice_idx, total_slices = load_slice_from_input(input_path, slice_idx, cfg)

    pred_mask = None
    roi_2d = slice_2d
    pancreas_area_pct = 0.0
    if unet_ckpt_path is not None and Path(unet_ckpt_path).exists():
        seg_ckpt = torch.load(unet_ckpt_path, map_location=device, weights_only=False)
        base_ch = int(seg_ckpt.get("base_channels", 32)) if isinstance(seg_ckpt, dict) else 32
        unet = UNet2D(in_channels=1, num_classes=1, base_channels=base_ch).to(device)
        unet.load_state_dict(seg_ckpt["model_state_dict"] if "model_state_dict" in seg_ckpt else seg_ckpt)
        unet.eval()
        with torch.no_grad():
            seg_inp = torch.from_numpy(slice_2d).unsqueeze(0).unsqueeze(0).to(device)
            prob = torch.sigmoid(unet(seg_inp)).squeeze().cpu().numpy()
        pred_mask = (prob >= 0.5).astype(np.uint8)
        pancreas_area_pct = float(pred_mask.mean() * 100.0)
        roi_2d = crop_roi_from_mask(
            slice_2d, pred_mask, margin_ratio=cfg.roi_margin_ratio, output_size=cfg.cls_image_size
        )
    else:
        roi_2d = resize_slice(slice_2d, cfg.cls_image_size, is_mask=False).astype(np.float32)

    return slice_2d, pred_mask, roi_2d, used_slice_idx, total_slices, pancreas_area_pct


def run_inference(
    input_path: Path,
    cls_ckpt_path: Path,
    out_path: Path,
    unet_ckpt_path: Optional[Path] = None,
    slice_idx: Optional[int] = None,
    compute_shap: bool = True,
    panels_dir: Optional[Path] = None,
    save_roi_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run segmentation (optional) + 3-class prediction + Grad-CAM++ (+ optional SHAP) on one scan/slice."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PreprocessConfig()
    slice_2d, pred_mask, roi_2d, used_slice_idx, total_slices, pancreas_area_pct = prepare_roi_image(
        input_path=input_path,
        unet_ckpt_path=unet_ckpt_path,
        slice_idx=slice_idx,
    )

    pil_roi = Image.fromarray((np.clip(roi_2d, 0.0, 1.0) * 255.0).astype(np.uint8)).convert("RGB")
    if save_roi_path is not None:
        save_roi_path = Path(save_roi_path)
        save_roi_path.parent.mkdir(parents=True, exist_ok=True)
        pil_roi.save(save_roi_path)

    cls_ckpt = torch.load(cls_ckpt_path, map_location=device, weights_only=False)
    backbone = cls_ckpt.get("backbone", "resnet50_cbam")
    num_classes = cls_ckpt.get("num_classes", len(CLASS_NAMES))
    clf = build_classifier(backbone=backbone, num_classes=num_classes, pretrained=False).to(device)
    clf.load_state_dict(cls_ckpt["model_state_dict"])
    disable_inplace_relu(clf)
    clf.eval()

    tf = transforms.Compose(
        [
            transforms.Resize(cfg.cls_image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    inp = tf(pil_roi).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(clf(inp), dim=-1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]

    target_layer = get_gradcam_target_layer(clf, backbone)
    cam_map = compute_gradcam_plusplus(clf, target_layer, inp, pred_idx)
    shap_map = None
    if compute_shap:
        bg = torch.zeros((4, *inp.shape[1:]), device=device)
        shap_map = compute_shap_map(clf, bg, inp, pred_idx)

    rgb = denormalize_image(inp[0])
    cols = (1 if pred_mask is not None else 0) + 2 + (1 if shap_map is not None else 0)
    fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 4.2))
    if cols == 1:
        axes = [axes]
    col = 0
    if pred_mask is not None:
        axes[col].imshow(slice_2d, cmap="gray")
        if pred_mask.sum() > 0:
            axes[col].contour(pred_mask, colors="lime", linewidths=1.2)
        axes[col].set_title("CT + U-Net Pancreas Mask")
        axes[col].axis("off")
        col += 1

    axes[col].imshow(rgb)
    axes[col].set_title(f"ROI Pred: {pred_label} ({probs[pred_idx]:.2f})")
    axes[col].axis("off")
    col += 1

    axes[col].imshow(rgb)
    axes[col].imshow(cam_map, cmap="jet", alpha=0.45)
    axes[col].set_title("Grad-CAM++")
    axes[col].axis("off")
    col += 1

    if shap_map is not None and col < cols:
        vmax = float(np.percentile(np.abs(shap_map), 99)) + 1e-8
        axes[col].imshow(rgb, alpha=0.35)
        im = axes[col].imshow(shap_map, cmap="seismic", vmin=-vmax, vmax=vmax, alpha=0.75)
        fig.colorbar(im, ax=axes[col], fraction=0.046, pad=0.04)
        axes[col].set_title("SHAP Attribution")
        axes[col].axis("off")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    panel_paths: Dict[str, Optional[str]] = {}
    if panels_dir is not None:
        panels_dir = Path(panels_dir)
        if pred_mask is not None:
            def _draw_seg(_fig, ax):
                ax.imshow(slice_2d, cmap="gray")
                if pred_mask.sum() > 0:
                    ax.contour(pred_mask, colors="#22c55e", linewidths=1.5)

            panel_paths["segmentation"] = _render_panel(panels_dir / "segmentation.png", _draw_seg)
        else:
            panel_paths["segmentation"] = _render_panel(
                panels_dir / "segmentation.png", lambda _f, ax: ax.imshow(slice_2d, cmap="gray")
            )

        panel_paths["roi"] = _render_panel(panels_dir / "roi.png", lambda _f, ax: ax.imshow(rgb))
        panel_paths["gradcam"] = _render_panel(
            panels_dir / "gradcam.png",
            lambda _f, ax: (ax.imshow(rgb), ax.imshow(cam_map, cmap="jet", alpha=0.45)),
        )
        if shap_map is not None:
            def _draw_shap(f, ax):
                vmax = float(np.percentile(np.abs(shap_map), 99)) + 1e-8
                ax.imshow(rgb, alpha=0.35)
                im = ax.imshow(shap_map, cmap="seismic", vmin=-vmax, vmax=vmax, alpha=0.75)
                f.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            panel_paths["shap"] = _render_panel(panels_dir / "shap.png", _draw_shap)
        else:
            panel_paths["shap"] = None

    prob_dict = {name: float(probs[i]) for i, name in enumerate(CLASS_NAMES)}
    disease_detected = pred_label != "normal"
    disease_risk = float(prob_dict["pancreatitis"] + prob_dict["cancer"])

    return {
        "prediction": pred_label,
        "disease_detected": disease_detected,
        "confidence": float(probs[pred_idx]),
        "disease_probability": disease_risk,
        "probabilities": prob_dict,
        "slice_idx": used_slice_idx,
        "total_slices": total_slices,
        "pancreas_area_pct": round(pancreas_area_pct, 2),
        "used_unet_segmentation": pred_mask is not None,
        "visualization": str(out_path),
        "panels": panel_paths,
    }


def predict_single(
    input_path: Path,
    cls_ckpt_path: Path,
    out_path: Path,
    unet_ckpt_path: Optional[Path] = None,
    slice_idx: Optional[int] = None,
) -> dict:
    """CLI wrapper for single-scan prediction and explanation."""
    result = run_inference(
        input_path=input_path,
        cls_ckpt_path=cls_ckpt_path,
        out_path=out_path,
        unet_ckpt_path=unet_ckpt_path,
        slice_idx=slice_idx,
        compute_shap=True,
    )
    print(f"Prediction: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict pancreatic disease on a single CT slice or ROI image.")
    parser.add_argument("--input", type=Path, required=True, help="Path to .png, .npz, .npy, or .nii/.nii.gz")
    parser.add_argument("--cls-ckpt", type=Path, default=Path("checkpoints/resnet50_cbam_focal_best.pt"))
    parser.add_argument("--unet-ckpt", type=Path, default=Path("checkpoints/unet_best.pt"))
    parser.add_argument("--slice-idx", type=int, default=None, help="Axial slice index if input is 3D NIfTI")
    parser.add_argument("--out", type=Path, default=Path("outputs/prediction_explain.png"))
    args = parser.parse_args()

    predict_single(
        input_path=args.input,
        cls_ckpt_path=args.cls_ckpt,
        out_path=args.out,
        unet_ckpt_path=args.unet_ckpt,
        slice_idx=args.slice_idx,
    )


if __name__ == "__main__":
    main()
