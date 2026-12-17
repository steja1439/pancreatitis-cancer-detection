"""Build static Vercel distribution (vercel_dist/) with precomputed sample predictions & plots."""

import json
from pathlib import Path
import shutil

import pandas as pd

from app import (
    BUNDLED_SAMPLES_DIR,
    CHECKPOINTS_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    _build_api_response,
)
from predict import run_inference
from src.config import CLASS_NAMES


def build_vercel_site(out_dir: Path) -> None:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Frontend assets (index.html at root + static/{styles.css, app.js})
    shutil.copy2(PROJECT_ROOT / "frontend" / "index.html", out_dir / "index.html")
    static_dir = out_dir / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "frontend" / "styles.css", static_dir / "styles.css")
    shutil.copy2(PROJECT_ROOT / "frontend" / "app.js", static_dir / "app.js")

    # 2. Data JSONs & evaluation plots
    data_dir = out_dir / "data"
    plots_dir = data_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    cls_ckpt = CHECKPOINTS_DIR / "resnet50_cbam_focal_best.pt"
    unet_ckpt = CHECKPOINTS_DIR / "unet_best.pt"

    (data_dir / "health.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "classifier_ready": cls_ckpt.exists(),
                "unet_ready": unet_ckpt.exists(),
                "mode": "vercel_static",
            },
            indent=2,
        )
    )

    cls_eval_path = OUTPUTS_DIR / "resnet50_cbam_focal_best_test_eval.json"
    unet_eval_path = CHECKPOINTS_DIR / "unet_results.json"
    ablation_path = OUTPUTS_DIR / "ablation_summary.csv"

    cls_eval = json.loads(cls_eval_path.read_text()) if cls_eval_path.exists() else None
    unet_eval = json.loads(unet_eval_path.read_text()) if unet_eval_path.exists() else None
    ablation_rows = pd.read_csv(ablation_path).to_dict(orient="records") if ablation_path.exists() else []

    plot_map = {}
    for key, src_path in [
        ("confusion_matrix", OUTPUTS_DIR / "resnet50_cbam_focal_best_test_cm.png"),
        ("roc_curves", OUTPUTS_DIR / "resnet50_cbam_focal_best_test_roc.png"),
        ("cls_curves", CHECKPOINTS_DIR / "resnet50_cbam_focal_training_curves.png"),
        ("unet_curves", CHECKPOINTS_DIR / "unet_training_curves.png"),
    ]:
        if src_path.exists():
            shutil.copy2(src_path, plots_dir / src_path.name)
            plot_map[key] = f"./data/plots/{src_path.name}"
        else:
            plot_map[key] = None

    (data_dir / "metrics.json").write_text(
        json.dumps(
            {
                "classification_test": cls_eval,
                "segmentation": unet_eval,
                "ablation": ablation_rows,
                "plots": plot_map,
            },
            indent=2,
        )
    )

    (data_dir / "dataset.json").write_text(
        json.dumps(
            {
                "user_total": 0,
                "user_counts": {c: 0 for c in CLASS_NAMES},
                "combined_total": 219,
                "combined_counts": {"normal": 75, "pancreatitis": 72, "cancer": 72},
                "active_manifest": "data/processed/classification/demo_cls_manifest.csv",
                "user_manifest": "data/user_dataset/user_cls_manifest.csv",
                "recent_records": [],
            },
            indent=2,
        )
    )

    # 3. Precompute real model inference + Grad-CAM++ + SHAP for all 4 bundled held-out samples
    sample_specs = [
        ("ct_test_021_z0024", "Full CT Slice (Patient 021, z=24, U-Net Crop)", "normal", "full_ct", "ct_test_021_z0024.npz", "Demo-NORMAL"),
        ("roi_test_normal", "Test ROI Sample (Normal, Patient 045)", "normal", "roi", "roi_normal_045_z0004.png", "Demo-NORMAL"),
        ("roi_test_pancreatitis", "Test ROI Sample (Pancreatitis, Patient 071)", "pancreatitis", "roi", "roi_pancreatitis_071_z0036.png", "Demo-PANCREATITIS"),
        ("roi_test_cancer", "Test ROI Sample (Cancer, Patient 067)", "cancer", "roi", "roi_cancer_067_z0017.png", "Demo-CANCER"),
    ]

    samples_list = []
    precomputed_root = out_dir / "precomputed"
    for sid, label, gt, mode, fname, pid in sample_specs:
        src_file = BUNDLED_SAMPLES_DIR / fname
        if not src_file.exists():
            continue
        s_dir = precomputed_root / sid
        s_dir.mkdir(parents=True, exist_ok=True)

        raw = run_inference(
            input_path=src_file,
            cls_ckpt_path=cls_ckpt,
            out_path=s_dir / "combined_explain.png",
            unet_ckpt_path=unet_ckpt if mode == "full_ct" else None,
            compute_shap=True,
            panels_dir=s_dir,
        )
        payload = _build_api_response(sid, pid, fname, raw)
        payload["combined_image_url"] = f"./precomputed/{sid}/combined_explain.png"
        payload["panel_urls"] = {
            k: (f"./precomputed/{sid}/{Path(v).name}" if v else None)
            for k, v in (raw.get("panels") or {}).items()
        }
        (s_dir / "result.json").write_text(json.dumps(payload, indent=2))
        samples_list.append(
            {
                "id": sid,
                "label": label,
                "ground_truth": gt,
                "mode": mode,
                "precomputed_url": f"./precomputed/{sid}/result.json",
            }
        )

    (data_dir / "samples.json").write_text(json.dumps({"samples": samples_list}, indent=2))

    # 4. Minimal Vercel static configuration
    (out_dir / "vercel.json").write_text(
        json.dumps(
            {
                "$schema": "https://openapi.vercel.sh/vercel.json",
                "framework": None,
                "cleanUrls": True,
            },
            indent=2,
        )
    )
    print(f"Built Vercel static site at {out_dir} with {len(samples_list)} precomputed samples.")


if __name__ == "__main__":
    build_vercel_site(PROJECT_ROOT / "vercel_dist")
