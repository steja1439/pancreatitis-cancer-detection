# Hybrid U-Net and ResNet50-CBAM Framework for Pancreatic Cancer Detection

Explainable two-stage deep learning framework for abdominal CT analysis, ready to run locally in **VS Code** (Windows/Linux, CPU or GPU) as well as Google Colab:

1. **Stage 1 (Segmentation):** 2D U-Net segments the pancreas from soft-tissue windowed (`WL=40, WW=400`), voxel-resampled CT slices (`Task002_Pancreas`), evaluated via **Dice** and **IoU**, and crops the pancreatic ROI with a 15% surrounding tissue margin.
2. **Stage 2 (Classification):** Pretrained **ResNet50 + CBAM** (Channel & Spatial Attention) trained with **Focal Loss** and **AdamW** classifies pancreatic ROIs into **Normal**, **Pancreatitis**, and **Cancer**.
3. **Baselines & Ablations:** Compares `VGG16`, `DenseNet121`, plain `ResNet50`, and `ResNet50+CBAM` across **Focal Loss vs. Cross-Entropy** and **U-Net ROI-cropped vs. full-slice** inputs.
4. **Explainability:** Generates **Grad-CAM++** heatmaps and **SHAP** pixel attributions alongside confusion matrices, ROC curves, and source/stage breakdowns.

## Project Structure

```text
pancreatic-cancer-detection/
├── .vscode/
│   ├── settings.json                   # Python interpreter & pytest configuration
│   ├── launch.json                     # One-click F5 debug/run configs for every stage
│   └── tasks.json                      # VS Code Terminal -> Run Task shortcuts
├── notebooks/
│   └── Colab_Pipeline.ipynb            # Optional Google Colab T4 notebook
├── src/
│   ├── config.py                       # Hyperparameters, paths, Windows-safe worker defaults
│   ├── data/
│   │   ├── evalseg_loader.py           # Loads evalseg SegmentArray .pkl & NIfTI CT volumes
│   │   ├── extract_pancreas_archive.py # Parallel extraction of Task002_Pancreas from archive (1).zip
│   │   ├── preprocess.py               # HU windowing, resampling, slice extraction, patient split
│   │   ├── datasets.py                 # Stage 1 & Stage 2 PyTorch Datasets (train-only augmentation)
│   │   └── build_cls_manifest.py       # Merge manifests, ingest class folders, or build demo/smoke data
│   ├── models/
│   │   ├── unet.py                     # 2D U-Net segmentation model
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
├── assets/
│   └── samples/                        # Bundled held-out test CT/ROI scans for instant demo
├── scripts/
│   └── build_vercel_site.py            # Builds vercel_dist/ static hybrid bundle with XAI maps
├── vercel_dist/                        # Static Vercel deployment output (precomputed samples + UI)
├── tests/
│   └── test_pipeline.py                # Automated pytest suite (7 unit & API integration tests)
├── frontend/
│   ├── index.html                      # Diagnostic web UI (upload, date-tracked dataset, XAI, metrics)
│   ├── styles.css                      # Dark clinical UI styling
│   └── app.js                          # Frontend API client & static-hybrid fallback
├── app.py                              # FastAPI web backend serving UI, inference API & dataset ingestion
├── Dockerfile                          # Container image for hosting the PyTorch FastAPI backend
├── run_pipeline.py                     # End-to-end local VS Code pipeline runner
├── predict.py                          # Single CT/ROI inference + U-Net mask + Grad-CAM++ + SHAP
└── requirements.txt
```

## Dataset Notes (`Task002_Pancreas`)
- `Task002_Pancreas` provides abdominal **CT volumes** (`CT.zip`) and **73 expert binary pancreas masks** (`GroundTruth/*.pkl`, stored as `evalseg.io.segment_array.SegmentArray` with labels `0=background, 1=pancreas`).
- `extract_pancreas_archive.py` extracts the 73 GroundTruth-matched `Task002_Pancreas` CT volumes in parallel (skipping `.keepkaggle`), and `evalseg_loader.py` decodes `.pkl` masks even if `evalseg` is not installed.
- **Stage 2 3-class data:** `Task002_Pancreas` provides pancreas segmentation masks without clinical `pancreatitis` or `cancer` labels. By default, `run_pipeline.py` pairs real `Task002_Pancreas` cropped ROIs (`normal`) with a clearly tagged synthetic lesion demo (`demo_cls_manifest.csv`) so the full Stage 2 pipeline can be verified locally. You can add new labeled scans with a required **Scan / Entry Date** directly via the web UI (`data/user_dataset/user_cls_manifest.csv` -> `cls_manifest_combined.csv`) or merge external **Pancreatitis** and **Cancer** folders via:
  ```bash
  python -m src.data.build_cls_manifest \
    --normal-dir data/processed/classification/roi_images/normal \
    --pancreatitis-dir path/to/pancreatitis_rois \
    --cancer-dir path/to/cancer_rois \
    --out-csv data/processed/classification/cls_manifest.csv
  ```
  and pass `--cls-manifest data/processed/classification/cls_manifest.csv` to `run_pipeline.py`.

## Live Deployment (Vercel + Docker Backend)
- **Vercel Frontend:** [https://pancreatitis-cancer-detection.vercel.app](https://pancreatitis-cancer-detection.vercel.app) (built via `python -m scripts.build_vercel_site` into `vercel_dist/`).
- **Optional Live PyTorch Backend (`Dockerfile`):** Host `app.py` + `checkpoints/` on Hugging Face Spaces, Railway, Render, or Cloud Run using the included `Dockerfile`, then paste that backend URL into the **Connect** bar at the top of the Vercel page for live custom CT scan uploads.

## Running in VS Code
1. Clone [https://github.com/steja1439/pancreatitis-cancer-detection.git](https://github.com/steja1439/pancreatitis-cancer-detection.git) and open the folder in **VS Code** (`File -> Open Folder...`).
2. Select the Anaconda Python interpreter (`C:\Users\steja\anaconda3\python.exe`, preconfigured in `.vscode/settings.json`).
3. Use **Run and Debug (`Ctrl+Shift+D`)** to launch **"Launch Web Frontend (FastAPI)"**, **"Run Pytest Suite"**, **"Run Full Pipeline (Default)"**, or stages `1–7`, or run from the VS Code terminal:
   ```powershell
   # Launch the web frontend in your browser at http://127.0.0.1:8000
   python app.py

   # Run automated unit & integration tests
   python -m pytest -v tests/test_pipeline.py

   # Run full end-to-end pipeline (training, validation, testing, XAI, ablation)
   python run_pipeline.py

   # Predict & explain a single CT slice or ROI image via CLI
   python predict.py --input path/to/slice.png --out outputs/prediction_explain.png
   ```
