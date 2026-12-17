FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY app.py predict.py ./
COPY src ./src
COPY frontend ./frontend
COPY checkpoints ./checkpoints
COPY assets ./assets
COPY outputs/resnet50_cbam_focal_best_test_eval.json ./outputs/
COPY outputs/resnet50_cbam_focal_best_test_cm.png ./outputs/
COPY outputs/resnet50_cbam_focal_best_test_roc.png ./outputs/
COPY outputs/ablation_summary.csv ./outputs/

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
