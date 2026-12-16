"""Automated unit and integration tests for the Pancreatic Cancer Detection pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.config import CLASS_NAMES, ClassificationConfig, PreprocessConfig, SegmentationConfig
from src.data.build_cls_manifest import create_smoke_test_dataset
from src.data.preprocess import apply_ct_window, assign_patient_splits
from src.evaluate import evaluate_checkpoint
from src.explainability.gradcam_shap import (
    compute_gradcam_plusplus,
    compute_shap_map,
    generate_explanations,
)
from src.losses.focal_loss import FocalLoss, compute_class_alpha
from src.models.cbam import CBAM
from src.models.classifier import build_classifier, disable_inplace_relu, get_gradcam_target_layer
from src.models.unet import UNet2D
from src.train_classifier import train_classifier
from src.train_segmentation import train_unet
from src.utils.metrics import compute_classification_metrics, compute_segmentation_metrics
from src.utils.roi_crop import compute_padded_bbox, crop_roi_from_mask, export_unet_roi_crops
from fastapi.testclient import TestClient
from app import app


def test_unet_and_cbam_shapes() -> None:
    unet = UNet2D(in_channels=1, num_classes=1, base_channels=16)
    x_seg = torch.randn(2, 1, 128, 128)
    y_seg = unet(x_seg)
    assert y_seg.shape == (2, 1, 128, 128)

    cbam = CBAM(channels=64)
    feat = torch.randn(2, 64, 16, 16)
    out = cbam(feat)
    assert out.shape == feat.shape


def test_all_classifier_backbones_forward() -> None:
    x = torch.randn(2, 3, 224, 224)
    for backbone in ("resnet50_cbam", "resnet50", "densenet121", "vgg16"):
        model = build_classifier(backbone=backbone, num_classes=3, pretrained=False)
        logits = model(x)
        assert logits.shape == (2, 3)


def test_focal_loss_and_metrics() -> None:
    labels = np.array([0, 0, 0, 1, 1, 2])
    alpha = compute_class_alpha(labels, num_classes=3)
    assert alpha.shape == (3,)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    logits = torch.randn(6, 3, requires_grad=True)
    loss = criterion(logits, torch.tensor(labels, dtype=torch.long))
    assert loss.item() > 0.0
    loss.backward()

    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    metrics = compute_classification_metrics(np.array([0, 1, 2]), probs, CLASS_NAMES)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["roc_auc_ovr"] == 1.0


def test_ct_window_patient_split_and_roi_crop() -> None:
    vol = np.array([-500.0, 40.0, 500.0], dtype=np.float32)
    win = apply_ct_window(vol, hu_min=-160.0, hu_max=240.0)
    assert np.isclose(win[0], 0.0)
    assert np.isclose(win[1], 0.5)
    assert np.isclose(win[2], 1.0)

    df = pd.DataFrame(
        {
            "patient_id": [f"p{i // 2}" for i in range(20)],
            "slice": list(range(20)),
        }
    )
    split_df = assign_patient_splits(df, train_ratio=0.7, val_ratio=0.15, seed=42)
    # Zero patient overlap across splits
    splits_per_patient = split_df.groupby("patient_id")["split"].nunique()
    assert (splits_per_patient == 1).all()

    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[40:70, 50:90] = 1
    bbox = compute_padded_bbox(mask, margin_ratio=0.15)
    assert bbox is not None
    crop = crop_roi_from_mask(np.ones((128, 128), dtype=np.float32), mask, output_size=(224, 224))
    assert crop.shape == (224, 224)


def test_end_to_end_synthetic_seg_cls_xai(tmp_path: Path) -> None:
    # 1. Mini segmentation dataset
    slices_dir = tmp_path / "slices"
    slices_dir.mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(7)
    for pid_idx in range(6):
        pid = f"pat_{pid_idx:02d}"
        for s in range(2):
            img = rng.normal(0.3, 0.05, size=(128, 128)).astype(np.float32)
            mask = np.zeros((128, 128), dtype=np.uint8)
            mask[48:80, 48:80] = 1
            img[48:80, 48:80] += 0.35
            fpath = slices_dir / f"{pid}_z{s:02d}.npz"
            np.savez_compressed(fpath, image=np.clip(img, 0.0, 1.0), mask=mask)
            rows.append({"patient_id": pid, "npz_path": str(fpath)})

    seg_df = assign_patient_splits(pd.DataFrame(rows), train_ratio=0.65, val_ratio=0.15, seed=42)
    seg_manifest = tmp_path / "seg_manifest.csv"
    seg_df.to_csv(seg_manifest, index=False)

    ckpt_dir = tmp_path / "ckpts"
    unet_ckpt = train_unet(
        seg_manifest,
        ckpt_dir,
        SegmentationConfig(base_channels=8, epochs=1, batch_size=4, num_workers=0, use_amp=False),
        device_pref="cpu",
    )
    assert unet_ckpt.exists()

    normal_csv = export_unet_roi_crops(
        seg_manifest,
        unet_ckpt,
        tmp_path / "cls",
        base_channels=8,
        use_gt_fallback=True,
        export_full_slice=True,
    )
    assert normal_csv.exists()

    # 2. Mini classification + evaluation + Grad-CAM++ + SHAP
    cls_manifest = create_smoke_test_dataset(tmp_path / "cls", patients_per_class=4, slices_per_patient=2)
    cls_ckpt, metrics = train_classifier(
        cls_manifest,
        ckpt_dir,
        ClassificationConfig(
            backbone="resnet50_cbam",
            pretrained=False,
            epochs=1,
            batch_size=4,
            num_workers=0,
            use_amp=False,
        ),
        device_pref="cpu",
    )
    assert cls_ckpt.exists()
    assert "accuracy" in metrics

    eval_out = evaluate_checkpoint(cls_manifest, cls_ckpt, tmp_path / "out", split="test", batch_size=4, num_workers=0)
    assert (tmp_path / "out" / "resnet50_cbam_focal_best_test_cm.png").exists()
    assert (tmp_path / "out" / "resnet50_cbam_focal_best_test_roc.png").exists()
    assert "confusion_matrix" in eval_out

    generate_explanations(cls_manifest, cls_ckpt, tmp_path / "xai", split="test", num_samples=2, bg_samples=4)
    xai_files = list((tmp_path / "xai").glob("explain_*.png"))
    assert len(xai_files) >= 1

    # Verify direct Grad-CAM++ and SHAP function return shapes
    model = build_classifier("resnet50_cbam", num_classes=3, pretrained=False)
    disable_inplace_relu(model)
    model.eval()
    target_layer = get_gradcam_target_layer(model, "resnet50_cbam")
    inp = torch.randn(1, 3, 224, 224)
    cam = compute_gradcam_plusplus(model, target_layer, inp, target_class=0)
    shap_map = compute_shap_map(model, torch.zeros(2, 3, 224, 224), inp, target_class=0)
    assert cam.shape == (224, 224)
    assert shap_map is not None and shap_map.shape == (224, 224)

    seg_metrics = compute_segmentation_metrics(np.array([[[[4.0, -4.0]]]]), np.array([[[[1.0, 0.0]]]]))
    assert seg_metrics["dice"] > 0.99


def test_web_frontend_and_predict_api() -> None:
    import io
    from PIL import Image

    client = TestClient(app)
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "Pancreatic Disease Detection Portal" in res_home.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    health = res_health.json()
    assert health["classifier_ready"] is True
    assert health["unet_ready"] is True

    res_metrics = client.get("/api/metrics")
    assert res_metrics.status_code == 200
    assert res_metrics.json()["classification_test"]["accuracy"] > 0.9

    res_samples = client.get("/api/samples")
    assert res_samples.status_code == 200
    assert len(res_samples.json()["samples"]) >= 1

    # Test real file upload prediction without slow SHAP in unit test
    buf = io.BytesIO()
    Image.new("L", (224, 224), color=128).save(buf, format="PNG")
    buf.seek(0)
    res_pred = client.post(
        "/api/predict",
        files={"file": ("patient_scan.png", buf, "image/png")},
        data={"patient_id": "Test-Patient", "use_unet": "true", "compute_shap": "false"},
    )
    assert res_pred.status_code == 200
    payload = res_pred.json()
    assert payload["prediction"] in CLASS_NAMES
    assert "disease_detected" in payload
    assert payload["panel_urls"]["gradcam"] is not None


def test_user_dataset_addition_with_date(tmp_path: Path, monkeypatch) -> None:
    import io
    from PIL import Image
    import app as app_module

    user_dir = tmp_path / "user_dataset"
    user_manifest = user_dir / "user_cls_manifest.csv"
    combined_manifest = tmp_path / "cls_manifest_combined.csv"
    monkeypatch.setattr(app_module, "USER_DATASET_DIR", user_dir)
    monkeypatch.setattr(app_module, "USER_MANIFEST", user_manifest)
    monkeypatch.setattr(app_module, "COMBINED_MANIFEST", combined_manifest)

    client = TestClient(app)

    # 1. Explicit Save Only to Dataset with required scan_date
    buf1 = io.BytesIO()
    Image.new("L", (224, 224), color=140).save(buf1, format="PNG")
    buf1.seek(0)
    res_add = client.post(
        "/api/dataset/add",
        files={"file": ("scan_dec.png", buf1, "image/png")},
        data={
            "patient_id": "PAT-DATE-01",
            "scan_date": "2026-12-17",
            "label": "cancer",
            "stage": "early",
            "source": "vignan_clinic",
            "use_unet": "false",
        },
    )
    assert res_add.status_code == 200
    added = res_add.json()
    assert added["user_total"] == 1
    assert added["record"]["scan_date"] == "2026-12-17"
    assert added["record"]["label"] == "cancer"
    assert Path(added["record"]["image_path"]).exists()
    assert combined_manifest.exists()

    # 2. Predict + Auto-save to dataset
    buf2 = io.BytesIO()
    Image.new("L", (224, 224), color=110).save(buf2, format="PNG")
    buf2.seek(0)
    res_pred = client.post(
        "/api/predict",
        files={"file": ("scan_dec2.png", buf2, "image/png")},
        data={
            "patient_id": "PAT-DATE-02",
            "scan_date": "2026-12-16",
            "use_unet": "true",
            "compute_shap": "false",
            "save_to_dataset": "true",
            "dataset_label": "auto",
        },
    )
    assert res_pred.status_code == 200
    p_data = res_pred.json()
    assert p_data["scan_date"] == "2026-12-16"
    assert p_data["dataset_saved"]["user_total"] == 2
    assert p_data["dataset_saved"]["record"]["scan_date"] == "2026-12-16"

    # 3. Verify /api/dataset summary reflects both entries
    res_ds = client.get("/api/dataset")
    assert res_ds.status_code == 200
    ds_json = res_ds.json()
    assert ds_json["user_total"] == 2
    assert len(ds_json["recent_records"]) == 2

    # 4. Verify /api/samples falls back cleanly to bundled assets/samples when data/ is absent
    monkeypatch.setattr(app_module, "SEG_MANIFEST", tmp_path / "missing_seg.csv")
    monkeypatch.setattr(app_module, "DEMO_MANIFEST", tmp_path / "missing_demo.csv")
    res_fallback = client.get("/api/samples")
    assert res_fallback.status_code == 200
    assert len(res_fallback.json()["samples"]) == 4

