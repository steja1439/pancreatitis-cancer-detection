# Hybrid U-Net and ResNet50-CBAM Framework for Pancreatic Cancer Detection

[![Live Demo on Vercel](https://img.shields.io/badge/Live_Demo-Vercel-000000?logo=vercel)](https://pancreatitis-cancer-detection.vercel.app)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web_Portal-009688?logo=fastapi)](https://fastapi.tiangolo.com/)

Explainable two-stage deep learning framework for abdominal CT analysis, built for local execution in **VS Code**, cloud GPU training (**Google Colab**), and web deployment (**Vercel + FastAPI/Docker**).

**Institution:** Vignan's Institute of Information Technology (Autonomous), Visakhapatnam — IV-Year Sec: C, Batch-5

| Sl. No. | Team Member | Registration No. |
| :---: | :--- | :--- |
| 1 | Pureti Sri Uma Maheswari | `23L31A12D8` |
| 2 | Pothala Saiteja | `23L31A12D3` |
| 3 | Sangamreddy Abhilash | `23L31A12F4` |
| 4 | Putta Saipranav | `23L31A12E2` |
| 5 | Pottangi Bhanuprasad | `23L31A12D4` |

---

## Live Links
- **Hosted Web Portal (Vercel):** [https://pancreatitis-cancer-detection.vercel.app](https://pancreatitis-cancer-detection.vercel.app)
- **GitHub Repository:** [https://github.com/steja1439/pancreatitis-cancer-detection.git](https://github.com/steja1439/pancreatitis-cancer-detection.git)

---

## Key Capabilities & Workflow

```text
CT Scans (.nii / .npz / .png)
  └─> Preprocessing (HU [-160, 240] Windowing, 1×1×2.5 mm Resampling, Patient-Level Split)
        └─> Stage 1: 2D U-Net Pancreas Segmentation (Dice + BCE Loss, AdamW)
              └─> Pancreas ROI Cropping (15% Tissue Margin, 224×224)
                    └─> Stage 2: ResNet50 + CBAM (Focal Loss γ=2.0, AdamW)
                          ├─> 3-Class Verdict: Normal | Pancreatitis | Cancer
                          ├─> Explainability: Grad-CAM++ Heatmaps & SHAP Attributions
                          └─> Web Portal: Scan Upload, Date-Tracked Dataset Ingestion & Metrics
```

1. **Stage 1 (Segmentation):** 2D U-Net segments the pancreas from soft-tissue windowed (`WL=40, WW=400`), voxel-resampled CT slices (`Task002_Pancreas`), evaluated via **Dice** and **IoU**, and crops the pancreatic ROI with a 15% surrounding tissue margin.
2. **Stage 2 (Classification):** ImageNet-pretrained **ResNet50 + CBAM** (Channel & Spatial Attention after stages 1–4) trained with **Multi-Class Focal Loss** and **AdamW** classifies pancreatic ROIs into **`normal`**, **`pancreatitis`**, and **`cancer`**.
3. **Baselines & Ablations:** Automated benchmark comparing `VGG16`, `DenseNet121`, plain `ResNet50`, and `ResNet50+CBAM` across **Focal Loss vs. Cross-Entropy** and **U-Net ROI-cropped vs. full-slice** inputs.
4. **Explainability (XAI):** Generates **Grad-CAM++** heatmaps and **SHAP** (`GradientExplainer`) pixel attributions alongside confusion matrices, one-vs-rest ROC curves, and source/stage breakdowns.
5. **Interactive Web Frontend & Dataset Growth:** Built-in FastAPI + HTML/CSS/JS portal (`app.py`, `frontend/`) to upload patient scans, check disease status, inspect XAI panels, and save new labeled scans with a required **Scan / Entry Date** (`YYYY-MM-DD`) into `data/user_dataset/user_cls_manifest.csv` and `cls_manifest_combined.csv`.

---

## Verified Benchmark Results

### Stage 1 & Stage 2 Summary
| Stage | Model & Setup | Dataset Split | Key Metrics |
| :--- | :--- | :--- | :--- |
| **Stage 1 Segmentation** | `UNet2D` (`DiceBCELoss`, `base_channels=16`, 5 CPU epochs) | `Task002_Pancreas` (`460` held-out test slices) | **Test Dice:** `0.3144` \| **Test IoU:** `0.1865` (`Val Dice: 0.3414`) |
| **Stage 2 Classification** | `ResNet50 + CBAM` (`Focal Loss`, `AdamW`, 8 epochs) | `36` held-out test ROIs (`12` test patients) | **Test Accuracy:** `97.22%` \| **Macro-F1:** `0.9722` \| **ROC-AUC:** `0.9977` \| **Specificity:** `98.61%` |

### 3-Epoch Ablation Comparison (`outputs/ablation_summary.csv`)
| Experiment | Input Mode | Loss | Test Accuracy | Macro-F1 | ROC-AUC (OvR) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `vgg16_ce` | `unet_roi` | Cross-Entropy | `100.00%` | `1.0000` | `1.0000` |
| `resnet50_ce` | `unet_roi` | Cross-Entropy | `94.44%` | `0.9441` | `1.0000` |
| `resnet50_focal` | `unet_roi` | Focal Loss | `94.44%` | `0.9444` | `0.9884` |
| `densenet121_ce` | `unet_roi` | Cross-Entropy | `88.89%` | `0.8857` | `0.9954` |
| `resnet50_cbam_ce` | `unet_roi` | Cross-Entropy | `69.44%` | `0.6919` | `0.7998` |
| `resnet50_cbam_focal` *(3 ep -> 8 ep)* | `unet_roi` | Focal Loss | `33.33%` -> **`97.22%`** | `0.1667` -> **`0.9722`** | `0.5891` -> **`0.9977`** |
| `resnet50_cbam_focal_fullslice` *(3 ep)* | `full_slice` | Focal Loss | `33.33%` | `0.1702` | `0.5243` |

> **Dataset Disclosure:** `Task002_Pancreas` provides real abdominal CT volumes and **73 expert binary pancreas masks** (`0 = background`, `1 = pancreas`) without clinical `pancreatitis` or `cancer` labels. Stage 1 U-Net uses real `Task002_Pancreas` scans, while Stage 2 currently evaluates real U-Net cropped `normal` ROIs paired with synthetic lesion-perturbed `pancreatitis` and `cancer` demo counterparts (`demo_cls_manifest.csv`) until clinical hospital/PANORAMA scans are added.

---

## Project Structure

```text
pancreatitis-cancer-detection/
├── .vscode/
│   ├── settings.json                   # Anaconda Python interpreter, terminal PATH & pytest setup
│   ├── launch.json                     # One-click F5 debug/run configs (Web UI, tests, stages 1–7)
│   └── tasks.json                      # VS Code Terminal -> Run Task shortcuts
├── assets/
│   └── samples/                        # Bundled held-out test CT/ROI scans for out-of-the-box demo
├── checkpoints/
│   ├── unet_best.pt                    # Trained Stage 1 U-Net weights
│   ├── unet_results.json               # U-Net training history & test Dice/IoU
│   ├── resnet50_cbam_focal_best.pt     # Trained Stage 2 ResNet50+CBAM weights
│   └── resnet50_cbam_focal_results.json
├── frontend/
│   ├── index.html                      # Diagnostic web UI (upload, date-tracked dataset, XAI, metrics)
│   ├── styles.css                      # Dark clinical UI styling
│   └── app.js                          # Frontend API client & static-hybrid fallback
├── notebooks/
│   └── Colab_Pipeline.ipynb            # Google Colab T4/A100 training notebook
├── outputs/
│   ├── ablation_summary.csv            # 7-model baseline & ablation comparison table
│   ├── resnet50_cbam_focal_best_test_eval.json
│   ├── resnet50_cbam_focal_best_test_cm.png
│   ├── resnet50_cbam_focal_best_test_roc.png
│   └── explanations/                   # Grad-CAM++ & SHAP test visualizations
├── scripts/
│   └── build_vercel_site.py            # Builds vercel_dist/ static hybrid bundle with XAI maps
├── src/
│   ├── config.py                       # Central hyperparameters, paths & Windows-safe worker defaults
│   ├── data/
│   │   ├── evalseg_loader.py           # Loads evalseg SegmentArray .pkl & NIfTI CT volumes
│   │   ├── extract_pancreas_archive.py # Parallel extraction of Task002_Pancreas CT + masks
│   │   ├── preprocess.py               # HU windowing, resampling, slice extraction, stratified split
│   │   ├── datasets.py                 # Stage 1 & Stage 2 PyTorch Datasets (train-only augmentation)
│   │   └── build_cls_manifest.py       # Merge manifests, ingest folders, and date-tracked user appends
│   ├── models/
│   │   ├── unet.py                     # 2D U-Net segmentation architecture
│   │   ├── cbam.py                     # Channel + Spatial Attention (CBAM)
│   │   └── classifier.py               # ResNet50+CBAM, ResNet50, DenseNet121, VGG16 factory
│   ├── losses/
│   │   └── focal_loss.py               # Multi-class Focal Loss + inverse-frequency alpha
│   ├── explainability/
│   │   └── gradcam_shap.py             # Grad-CAM++ and SHAP visualizations
│   ├── utils/
│   │   ├── metrics.py                  # Dice, IoU, Acc, P, Sens, Spec, F1, ROC-AUC, subgroup splits
│   │   └── roi_crop.py                 # Pancreas bounding-box cropping + full-slice ablation export
│   ├── train_segmentation.py           # Stage 1 U-Net training, validation & test evaluation
│   ├── train_classifier.py             # Stage 2 training (Focal Loss + AdamW + optional AMP)
│   ├── evaluate.py                     # Confusion matrix, ROC curves, source-bias & stage breakdown
│   └── ablation.py                     # Automated baseline & ablation comparison runner
├── tests/
│   └── test_pipeline.py                # Automated pytest suite (7 unit & API integration tests)
├── vercel_dist/                        # Static Vercel deployment bundle (precomputed samples + UI)
├── app.py                              # FastAPI web backend serving UI, inference API & dataset saving
├── Dockerfile                          # Container image for hosting the PyTorch FastAPI backend
├── predict.py                          # Single CT/ROI inference + U-Net mask + Grad-CAM++ + SHAP
├── run_pipeline.py                     # End-to-end local VS Code pipeline runner
└── requirements.txt
```

---

## Quick Start in VS Code

1. **Clone & Open in VS Code:**
   ```powershell
   git clone https://github.com/steja1439/pancreatitis-cancer-detection.git
   cd pancreatitis-cancer-detection
   code .
   ```
2. **Install Dependencies** (using Python `3.11+` / Anaconda):
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run Using `F5` (Run and Debug) or VS Code Terminal:**
   - **Launch Web Frontend (`F5` -> `Launch Web Frontend (FastAPI)`):**
     ```powershell
     python app.py
     ```
     Open **http://127.0.0.1:8000** to upload scans (`.png`, `.jpg`, `.npz`, `.npy`, `.nii/.nii.gz`), test the 4 bundled held-out samples, view **Grad-CAM++** & **SHAP** maps, and save new patient scans with a required **Scan / Entry Date**.
   - **Run Automated Tests (`F5` -> `Run Pytest Suite`):**
     ```powershell
     python -m pytest -v tests/test_pipeline.py
     ```
     Verifies model shapes, Focal Loss, CT windowing, patient splits, end-to-end training/XAI, web API, and date-tracked dataset ingestion (**7/7 tests passing**).
   - **Run Full Training, Validation & Testing Pipeline (`F5` -> `Run Full Pipeline (Default)`):**
     ```powershell
     python run_pipeline.py --archive "path\to\archive (1).zip"
     ```
   - **Single-Scan CLI Inference:**
     ```powershell
     python predict.py --input assets/samples/ct_test_021_z0024.npz --out outputs/prediction_explain.png
     ```

---

## Adding Real Clinical Data (Web UI or CLI)
- **Via Web UI:** Enter **Patient ID**, required **Scan / Entry Date**, choose a label (`Normal`, `Pancreatitis`, `Cancer`, or `Auto`), and click **Analyze Patient Scan** (with *Add Patient Data & Scan to Dataset* checked) or **Save Only to Dataset**. Records save to `data/user_dataset/user_cls_manifest.csv` and auto-merge into `data/processed/classification/cls_manifest_combined.csv`.
- **Via CLI (External Class Folders):**
  ```powershell
  python -m src.data.build_cls_manifest `
    --normal-dir data/processed/classification/roi_images/normal `
    --pancreatitis-dir path/to/pancreatitis_rois `
    --cancer-dir path/to/cancer_rois `
    --out-csv data/processed/classification/cls_manifest.csv

  python run_pipeline.py --cls-manifest data/processed/classification/cls_manifest.csv --force
  ```

---

## Hosting on Vercel + Docker Backend
- **Frontend on Vercel:** Because PyTorch + trained weights exceed Vercel's 250 MB serverless bundle limit, `scripts/build_vercel_site.py` packages the UI, evaluation plots, and precomputed held-out Grad-CAM++/SHAP results into `vercel_dist/` (~9 MB), live at **[pancreatitis-cancer-detection.vercel.app](https://pancreatitis-cancer-detection.vercel.app)**.
- **Rebuild Static Bundle:**
  ```powershell
  python -m scripts.build_vercel_site
  ```
- **Live PyTorch Backend (`Dockerfile`):** Deploy `app.py` + `checkpoints/` to Hugging Face Spaces, Railway, Render, or Google Cloud Run using the included `Dockerfile`, then paste that backend URL into the **Connect** bar at the top of the Vercel site for live custom CT upload inference.
