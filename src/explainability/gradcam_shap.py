"""Grad-CAM++ heatmaps and SHAP attributions for pancreatic CT predictions."""

import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import CLASS_NAMES
from src.data.datasets import IMAGENET_MEAN, IMAGENET_STD, PancreasClassificationDataset
from src.models.classifier import build_classifier, disable_inplace_relu, get_gradcam_target_layer


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to [0, 1] RGB numpy image."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    return np.clip(img * std + mean, 0.0, 1.0)


def compute_gradcam_plusplus(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute Grad-CAM++ saliency map (Chattopadhay et al., 2018) using pytorch-grad-cam or hooks."""
    try:
        from pytorch_grad_cam import GradCAMPlusPlus
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])
        grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(target_class)])
        return grayscale_cam[0]
    except ImportError:
        pass

    activations = {}
    gradients = {}

    def fwd_hook(_mod, _inp, out):
        activations["value"] = out.detach()

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients["value"] = grad_out[0].detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    logits = model(input_tensor)
    score = logits[0, target_class]
    score.backward()

    h1.remove()
    h2.remove()

    acts = activations["value"][0]
    grads = gradients["value"][0]
    grads_2 = grads.pow(2)
    grads_3 = grads.pow(3)
    sum_acts = acts.sum(dim=(1, 2), keepdim=True)
    alpha_denom = 2.0 * grads_2 + sum_acts * grads_3 + 1e-8
    alphas = grads_2 / alpha_denom
    weights = (alphas * F.relu(grads)).sum(dim=(1, 2))

    cam_map = F.relu((weights.view(-1, 1, 1) * acts).sum(dim=0))
    cam_up = F.interpolate(
        cam_map.unsqueeze(0).unsqueeze(0),
        size=input_tensor.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze()
    cam_np = cam_up.cpu().numpy()
    cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
    return cam_np


def compute_shap_map(
    model: nn.Module,
    background: torch.Tensor,
    sample: torch.Tensor,
    target_class: int,
    nsamples: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Compute SHAP GradientExplainer pixel attribution map for target_class."""
    try:
        import shap
    except ImportError:
        return None

    if nsamples is None:
        nsamples = 100 if sample.device.type == "cuda" else 12

    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(sample, nsamples=nsamples)

    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[target_class])[0]
    else:
        sv = np.asarray(shap_values)[0]
        if sv.ndim == 4:
            sv = sv[..., target_class]

    if sv.shape[0] == 3:
        attr = np.mean(sv, axis=0)
    else:
        attr = np.mean(sv, axis=-1)
    return attr


def generate_explanations(
    manifest_csv: Path,
    checkpoint_path: Path,
    out_dir: Path,
    split: str = "test",
    num_samples: int = 8,
    bg_samples: int = 16,
) -> None:
    """Generate Original | Grad-CAM++ | SHAP explanation figures for sample predictions."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    backbone = ckpt.get("backbone", "resnet50_cbam")
    num_classes = ckpt.get("num_classes", len(CLASS_NAMES))

    model = build_classifier(backbone=backbone, num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    disable_inplace_relu(model)
    model.eval()
    target_layer = get_gradcam_target_layer(model, backbone)

    ds = PancreasClassificationDataset(manifest_csv, split=split, augment=False)
    if len(ds) == 0:
        raise ValueError(f"No samples found for split='{split}' in {manifest_csv}")

    bg_count = min(bg_samples, len(ds))
    if device.type == "cpu":
        bg_count = min(bg_count, 8)
    bg_loader = DataLoader(ds, batch_size=bg_count, shuffle=True)
    bg_batch, _, _ = next(iter(bg_loader))
    bg_batch = bg_batch.to(device)

    for idx in range(min(num_samples, len(ds))):
        img_tensor, true_label, meta = ds[idx]
        inp = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            probs = torch.softmax(model(inp), dim=-1)[0].cpu().numpy()
        pred_label = int(np.argmax(probs))

        cam_map = compute_gradcam_plusplus(model, target_layer, inp, pred_label)
        shap_map = compute_shap_map(model, bg_batch, inp, pred_label)

        rgb = denormalize_image(img_tensor)
        cols = 3 if shap_map is not None else 2
        fig, axes = plt.subplots(1, cols, figsize=(4.5 * cols, 4.2))

        axes[0].imshow(rgb)
        axes[0].set_title(
            f"ROI ({meta['patient_id']})\nTrue: {CLASS_NAMES[true_label]} | "
            f"Pred: {CLASS_NAMES[pred_label]} ({probs[pred_label]:.2f})"
        )
        axes[0].axis("off")

        axes[1].imshow(rgb)
        axes[1].imshow(cam_map, cmap="jet", alpha=0.45)
        axes[1].set_title("Grad-CAM++")
        axes[1].axis("off")

        if shap_map is not None:
            vmax = float(np.percentile(np.abs(shap_map), 99)) + 1e-8
            axes[2].imshow(rgb, alpha=0.35)
            im = axes[2].imshow(shap_map, cmap="seismic", vmin=-vmax, vmax=vmax, alpha=0.75)
            fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
            axes[2].set_title("SHAP Attribution")
            axes[2].axis("off")

        fig.tight_layout()
        save_path = out_dir / f"explain_{idx:02d}_{meta['patient_id']}.png"
        fig.savefig(save_path, dpi=180)
        plt.close(fig)
        print(f"Saved explanation -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM++ and SHAP explanations.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/explanations"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--num-samples", type=int, default=8)
    args = parser.parse_args()

    generate_explanations(
        manifest_csv=args.manifest,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        split=args.split,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
