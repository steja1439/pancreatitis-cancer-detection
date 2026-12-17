"""FastAPI web backend serving the Pancreatic Cancer Detection frontend and inference API."""

import argparse
import json
from pathlib import Path
import shutil
import uuid
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import pandas as pd
import uvicorn

from predict import prepare_roi_image, run_inference
from src.config import CLASS_NAMES
from src.data.build_cls_manifest import append_user_record_to_dataset


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
WEB_RUNS_DIR = OUTPUTS_DIR / "web_predictions"
DEMO_MANIFEST = PROJECT_ROOT / "data" / "processed" / "classification" / "demo_cls_manifest.csv"
REAL_MANIFEST = PROJECT_ROOT / "data" / "processed" / "classification" / "cls_manifest.csv"
COMBINED_MANIFEST = PROJECT_ROOT / "data" / "processed" / "classification" / "cls_manifest_combined.csv"
USER_DATASET_DIR = PROJECT_ROOT / "data" / "user_dataset"
USER_MANIFEST = USER_DATASET_DIR / "user_cls_manifest.csv"
SEG_MANIFEST = PROJECT_ROOT / "data" / "processed" / "segmentation" / "seg_manifest.csv"
BUNDLED_SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
BASE_MANIFEST_CANDIDATES = [REAL_MANIFEST, DEMO_MANIFEST]

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".npy", ".npz", ".nii", ".gz"}

app = FastAPI(
    title="Pancreatic Cancer Detection Portal",
    description="Explainable Hybrid U-Net + ResNet50-CBAM Diagnostic Interface",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
WEB_RUNS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts/web", StaticFiles(directory=str(WEB_RUNS_DIR)), name="web_artifacts")
if OUTPUTS_DIR.exists():
    app.mount("/artifacts/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="output_artifacts")


def _safe_filename(filename: str) -> str:
    clean = Path(filename or "scan.png").name
    suffix = "".join(Path(clean).suffixes).lower()
    if not any(suffix.endswith(ext) for ext in ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload .png, .jpg, .npz, .npy, or .nii/.nii.gz.",
        )
    return clean


def _resolve_checkpoints(use_unet: bool) -> tuple[Path, Optional[Path]]:
    cls_ckpt = CHECKPOINTS_DIR / "resnet50_cbam_focal_best.pt"
    if not cls_ckpt.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained classifier checkpoint not found at checkpoints/resnet50_cbam_focal_best.pt. Run python run_pipeline.py first.",
        )
    unet_ckpt = CHECKPOINTS_DIR / "unet_best.pt" if use_unet else None
    if use_unet and (unet_ckpt is None or not unet_ckpt.exists()):
        unet_ckpt = None
    return cls_ckpt, unet_ckpt


def _to_artifact_url(run_id: str, path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    return f"/artifacts/web/{run_id}/{p.name}"


def _build_api_response(
    run_id: str,
    patient_id: str,
    filename: str,
    raw_result: Dict[str, object],
) -> Dict[str, object]:
    panels = raw_result.get("panels") or {}
    pred = str(raw_result["prediction"])
    detected = bool(raw_result["disease_detected"])

    if pred == "cancer":
        verdict_title = "Disease Detected: Pancreatic Cancer Indicators"
        verdict_summary = (
            "The ResNet50-CBAM model detected focal imaging features consistent with pancreatic malignancy. "
            "Review the Grad-CAM++ and SHAP regions and consult a radiologist for clinical confirmation."
        )
        severity = "high"
    elif pred == "pancreatitis":
        verdict_title = "Disease Detected: Pancreatitis Indicators"
        verdict_summary = (
            "The classifier detected inflammatory imaging patterns consistent with pancreatitis. "
            "Clinical correlation and laboratory markers are recommended."
        )
        severity = "moderate"
    else:
        verdict_title = "No Disease Detected: Normal Pancreas"
        verdict_summary = (
            "The analyzed pancreatic region aligns with normal pancreatic parenchyma without malignant or "
            "inflammatory markers."
        )
        severity = "normal"

    return {
        "run_id": run_id,
        "patient_id": patient_id or "Anonymous",
        "filename": filename,
        "prediction": pred,
        "disease_detected": detected,
        "severity": severity,
        "verdict_title": verdict_title,
        "verdict_summary": verdict_summary,
        "confidence": raw_result["confidence"],
        "disease_probability": raw_result["disease_probability"],
        "probabilities": raw_result["probabilities"],
        "slice_idx": raw_result["slice_idx"],
        "total_slices": raw_result["total_slices"],
        "pancreas_area_pct": raw_result["pancreas_area_pct"],
        "used_unet_segmentation": raw_result["used_unet_segmentation"],
        "combined_image_url": _to_artifact_url(run_id, str(raw_result["visualization"])),
        "panel_urls": {
            "segmentation": _to_artifact_url(run_id, panels.get("segmentation")),
            "roi": _to_artifact_url(run_id, panels.get("roi")),
            "gradcam": _to_artifact_url(run_id, panels.get("gradcam")),
            "shap": _to_artifact_url(run_id, panels.get("shap")),
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "classifier_ready": (CHECKPOINTS_DIR / "resnet50_cbam_focal_best.pt").exists(),
        "unet_ready": (CHECKPOINTS_DIR / "unet_best.pt").exists(),
    }


@app.get("/api/samples")
def list_samples() -> Dict[str, List[Dict[str, str]]]:
    """Return a few held-out test samples so the user can test the UI in one click."""
    samples: List[Dict[str, str]] = []
    if SEG_MANIFEST.exists():
        seg_df = pd.read_csv(SEG_MANIFEST)
        pos_test = seg_df[(seg_df["split"] == "test") & (seg_df["has_pancreas"] == 1)]
        if len(pos_test) > 0:
            row = pos_test.iloc[0]
            p = Path(str(row["npz_path"]))
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if p.exists():
                samples.append(
                    {
                        "id": f"ct_test_{row['patient_id']}_{row['slice_idx']}",
                        "label": f"Full CT Slice (Patient {row['patient_id']}, z={row['slice_idx']}, U-Net Crop)",
                        "ground_truth": "normal",
                        "mode": "full_ct",
                        "path": str(p.relative_to(PROJECT_ROOT)),
                    }
                )

    if DEMO_MANIFEST.exists():
        cls_df = pd.read_csv(DEMO_MANIFEST)
        test_df = cls_df[cls_df["split"] == "test"]
        for cls_name in ("normal", "pancreatitis", "cancer"):
            sub = test_df[test_df["label"] == cls_name]
            if len(sub) > 0:
                row = sub.iloc[0]
                p = Path(str(row["image_path"]))
                if not p.is_absolute():
                    p = PROJECT_ROOT / p
                if p.exists():
                    samples.append(
                        {
                            "id": f"roi_test_{cls_name}",
                            "label": f"Test ROI Sample ({cls_name.title()}, Patient {row['patient_id']})",
                            "ground_truth": cls_name,
                            "mode": "roi",
                            "path": str(p.relative_to(PROJECT_ROOT)),
                        }
                    )

    if not samples and BUNDLED_SAMPLES_DIR.exists():
        bundled_specs = [
            ("ct_test_021_z0024", "Full CT Slice (Patient 021, z=24, U-Net Crop)", "normal", "full_ct", "ct_test_021_z0024.npz"),
            ("roi_test_normal", "Test ROI Sample (Normal, Patient 045)", "normal", "roi", "roi_normal_045_z0004.png"),
            ("roi_test_pancreatitis", "Test ROI Sample (Pancreatitis, Patient 071)", "pancreatitis", "roi", "roi_pancreatitis_071_z0036.png"),
            ("roi_test_cancer", "Test ROI Sample (Cancer, Patient 067)", "cancer", "roi", "roi_cancer_067_z0017.png"),
        ]
        for sid, label, gt, mode, fname in bundled_specs:
            p = BUNDLED_SAMPLES_DIR / fname
            if p.exists():
                samples.append(
                    {
                        "id": sid,
                        "label": label,
                        "ground_truth": gt,
                        "mode": mode,
                        "path": str(p.relative_to(PROJECT_ROOT)),
                    }
                )

    return {"samples": samples}


@app.get("/api/metrics")
def get_metrics() -> Dict[str, object]:
    """Expose saved validation, test, and ablation metrics for the dashboard."""
    cls_eval_path = OUTPUTS_DIR / "resnet50_cbam_focal_best_test_eval.json"
    unet_eval_path = CHECKPOINTS_DIR / "unet_results.json"
    ablation_path = OUTPUTS_DIR / "ablation_summary.csv"

    cls_eval = json.loads(cls_eval_path.read_text()) if cls_eval_path.exists() else None
    unet_eval = json.loads(unet_eval_path.read_text()) if unet_eval_path.exists() else None
    ablation_rows = pd.read_csv(ablation_path).to_dict(orient="records") if ablation_path.exists() else []

    return {
        "classification_test": cls_eval,
        "segmentation": unet_eval,
        "ablation": ablation_rows,
        "plots": {
            "confusion_matrix": "/artifacts/outputs/resnet50_cbam_focal_best_test_cm.png"
            if (OUTPUTS_DIR / "resnet50_cbam_focal_best_test_cm.png").exists()
            else None,
            "roc_curves": "/artifacts/outputs/resnet50_cbam_focal_best_test_roc.png"
            if (OUTPUTS_DIR / "resnet50_cbam_focal_best_test_roc.png").exists()
            else None,
        },
    }


def _display_path(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


@app.get("/api/dataset")
def get_dataset_summary() -> Dict[str, object]:
    """Return user-contributed dataset records and combined dataset class counts."""
    user_df = pd.read_csv(USER_MANIFEST) if USER_MANIFEST.exists() else pd.DataFrame()
    user_counts = (
        {cls: int((user_df["label"] == cls).sum()) for cls in CLASS_NAMES}
        if len(user_df) > 0
        else {cls: 0 for cls in CLASS_NAMES}
    )

    active_manifest = next((p for p in [COMBINED_MANIFEST, REAL_MANIFEST, DEMO_MANIFEST] if p.exists()), None)
    combined_df = pd.read_csv(active_manifest) if active_manifest is not None else pd.DataFrame()
    combined_counts = (
        {cls: int((combined_df["label"] == cls).sum()) for cls in CLASS_NAMES}
        if len(combined_df) > 0
        else {cls: 0 for cls in CLASS_NAMES}
    )

    recent_records: List[Dict[str, object]] = []
    if len(user_df) > 0:
        recent_df = user_df.tail(15).iloc[::-1].fillna("")
        recent_records = recent_df.to_dict(orient="records")

    return {
        "user_total": int(len(user_df)),
        "user_counts": user_counts,
        "combined_total": int(len(combined_df)),
        "combined_counts": combined_counts,
        "active_manifest": _display_path(active_manifest),
        "user_manifest": _display_path(USER_MANIFEST),
        "recent_records": recent_records,
    }


@app.post("/api/dataset/add")
async def add_to_dataset(
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    scan_date: str = Form(...),
    label: str = Form(...),
    stage: str = Form("unknown"),
    source: str = Form("web_upload"),
    use_unet: bool = Form(True),
    slice_idx: Optional[int] = Form(None),
) -> Dict[str, object]:
    """Add a patient scan and required date + metadata directly to the classification dataset."""
    clean_name = _safe_filename(file.filename or "scan.png")
    run_id = uuid.uuid4().hex[:10]
    run_dir = WEB_RUNS_DIR / f"ds_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    input_path = run_dir / clean_name

    with open(input_path, "wb") as dst:
        shutil.copyfileobj(file.file, dst)

    unet_ckpt = CHECKPOINTS_DIR / "unet_best.pt" if (use_unet and (CHECKPOINTS_DIR / "unet_best.pt").exists()) else None
    _, _, roi_2d, _, _, _ = prepare_roi_image(
        input_path=input_path,
        unet_ckpt_path=unet_ckpt,
        slice_idx=slice_idx,
    )
    roi_tmp = run_dir / "roi_for_dataset.png"
    Image.fromarray((roi_2d.clip(0.0, 1.0) * 255.0).astype("uint8")).convert("RGB").save(roi_tmp)

    try:
        saved = append_user_record_to_dataset(
            roi_image_path=roi_tmp,
            patient_id=patient_id,
            scan_date=scan_date,
            label=label,
            user_dataset_dir=USER_DATASET_DIR,
            base_manifest_candidates=BASE_MANIFEST_CANDIDATES,
            combined_out_csv=COMBINED_MANIFEST,
            stage=stage,
            source=source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "saved", **saved}


@app.post("/api/predict")
async def predict_upload(
    file: UploadFile = File(...),
    patient_id: str = Form("Patient-001"),
    scan_date: Optional[str] = Form(None),
    use_unet: bool = Form(True),
    compute_shap: bool = Form(True),
    slice_idx: Optional[int] = Form(None),
    save_to_dataset: bool = Form(False),
    dataset_label: str = Form("auto"),
    dataset_stage: str = Form("unknown"),
    dataset_source: str = Form("web_upload"),
) -> Dict[str, object]:
    clean_name = _safe_filename(file.filename or "scan.png")
    cls_ckpt, unet_ckpt = _resolve_checkpoints(use_unet)

    run_id = uuid.uuid4().hex[:10]
    run_dir = WEB_RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    input_path = run_dir / clean_name

    with open(input_path, "wb") as dst:
        shutil.copyfileobj(file.file, dst)

    roi_tmp = run_dir / "roi_for_dataset.png"
    raw_result = run_inference(
        input_path=input_path,
        cls_ckpt_path=cls_ckpt,
        out_path=run_dir / "combined_explain.png",
        unet_ckpt_path=unet_ckpt,
        slice_idx=slice_idx,
        compute_shap=compute_shap,
        panels_dir=run_dir,
        save_roi_path=roi_tmp if save_to_dataset else None,
    )
    response = _build_api_response(run_id, patient_id, clean_name, raw_result)
    response["scan_date"] = scan_date or ""

    if save_to_dataset:
        if not (scan_date or "").strip():
            raise HTTPException(
                status_code=400,
                detail="Please enter the required Scan / Entry Date before saving to the dataset.",
            )
        chosen_label = (
            str(raw_result["prediction"])
            if dataset_label.strip().lower() in ("", "auto")
            else dataset_label.strip().lower()
        )
        try:
            saved = append_user_record_to_dataset(
                roi_image_path=roi_tmp,
                patient_id=patient_id,
                scan_date=scan_date or "",
                label=chosen_label,
                user_dataset_dir=USER_DATASET_DIR,
                base_manifest_candidates=BASE_MANIFEST_CANDIDATES,
                combined_out_csv=COMBINED_MANIFEST,
                stage=dataset_stage,
                source=dataset_source,
                predicted_label=str(raw_result["prediction"]),
                confidence=float(raw_result["confidence"]),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        response["dataset_saved"] = saved

    return response


@app.post("/api/predict-sample")
def predict_sample(
    sample_path: str = Form(...),
    patient_id: str = Form("Sample-Test"),
    use_unet: bool = Form(True),
    compute_shap: bool = Form(False),
) -> Dict[str, object]:
    target = (PROJECT_ROOT / sample_path).resolve()
    if not str(target).startswith(str(PROJECT_ROOT.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Sample file not found inside project.")

    cls_ckpt, unet_ckpt = _resolve_checkpoints(use_unet)
    run_id = uuid.uuid4().hex[:10]
    run_dir = WEB_RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_result = run_inference(
        input_path=target,
        cls_ckpt_path=cls_ckpt,
        out_path=run_dir / "combined_explain.png",
        unet_ckpt_path=unet_ckpt,
        compute_shap=compute_shap,
        panels_dir=run_dir,
    )
    return _build_api_response(run_id, patient_id, target.name, raw_result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Pancreatic Cancer Detection Web Frontend.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
