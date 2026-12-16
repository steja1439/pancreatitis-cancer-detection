const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const fileLabel = document.getElementById("fileLabel");
const uploadPreviewBox = document.getElementById("uploadPreviewBox");
const uploadPreviewImg = document.getElementById("uploadPreviewImg");
const predictForm = document.getElementById("predictForm");
const submitBtn = document.getElementById("submitBtn");
const saveOnlyBtn = document.getElementById("saveOnlyBtn");
const saveToDatasetCheckbox = document.getElementById("saveToDataset");
const datasetFields = document.getElementById("datasetFields");
const datasetToast = document.getElementById("datasetToast");
const scanDateInput = document.getElementById("scanDate");

// Default scan date to today's local date (user can pick any required date)
if (scanDateInput && !scanDateInput.value) {
  const now = new Date();
  const yyyy = now.getFullYear();
  const mm = String(now.getMonth() + 1).padStart(2, "0");
  const dd = String(now.getDate()).padStart(2, "0");
  scanDateInput.value = `${yyyy}-${mm}-${dd}`;
}

if (saveToDatasetCheckbox) {
  saveToDatasetCheckbox.addEventListener("change", () => {
    datasetFields.classList.toggle("hidden", !saveToDatasetCheckbox.checked);
  });
}

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const errorBanner = document.getElementById("errorBanner");
const resultsContent = document.getElementById("resultsContent");
const resultPatientTag = document.getElementById("resultPatientTag");

function setStatusPills(data) {
  const container = document.getElementById("modelStatus");
  const clsPill = data.classifier_ready
    ? '<span class="pill pill-ok">ResNet50+CBAM Ready</span>'
    : '<span class="pill pill-warn">ResNet50+CBAM Not Trained</span>';
  const unetPill = data.unet_ready
    ? '<span class="pill pill-ok">U-Net Segmentation Ready</span>'
    : '<span class="pill pill-warn">U-Net Not Found</span>';
  container.innerHTML = `${unetPill} ${clsPill}`;
}

function showSelectedFile(file) {
  if (!file) return;
  fileLabel.textContent = `Selected: ${file.name}`;
  if (/\.(png|jpg|jpeg|bmp)$/i.test(file.name)) {
    const reader = new FileReader();
    reader.onload = (e) => {
      uploadPreviewImg.src = e.target.result;
      uploadPreviewBox.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  } else {
    uploadPreviewBox.classList.add("hidden");
  }
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => showSelectedFile(fileInput.files[0]));

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    fileInput.files = e.dataTransfer.files;
    showSelectedFile(e.dataTransfer.files[0]);
  }
});

function setLoading(isLoading) {
  submitBtn.disabled = isLoading;
  if (saveOnlyBtn) saveOnlyBtn.disabled = isLoading;
  errorBanner.classList.add("hidden");
  if (datasetToast) datasetToast.classList.add("hidden");
  if (isLoading) {
    emptyState.classList.add("hidden");
    resultsContent.classList.add("hidden");
    loadingState.classList.remove("hidden");
  } else {
    loadingState.classList.add("hidden");
  }
}

function showDatasetToast(saved) {
  if (!datasetToast || !saved || !saved.record) return;
  const r = saved.record;
  datasetToast.innerHTML = `
    <strong>Saved to Dataset!</strong> Patient <code>${r.patient_id}</code> (${r.scan_date}) labeled as
    <strong style="text-transform:capitalize">${r.label}</strong> (split: <code>${r.split}</code>).
    User dataset rows: <strong>${saved.user_total}</strong> • Combined dataset rows: <strong>${saved.combined_total}</strong>
  `;
  datasetToast.classList.remove("hidden");
}

function showError(msg) {
  loadingState.classList.add("hidden");
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function renderResult(data) {
  loadingState.classList.add("hidden");
  emptyState.classList.add("hidden");
  errorBanner.classList.add("hidden");
  resultsContent.classList.remove("hidden");

  const dateTag = data.scan_date ? ` • ${data.scan_date}` : "";
  resultPatientTag.textContent = `${data.patient_id}${dateTag} • ${data.filename}`;
  resultPatientTag.classList.remove("hidden");

  if (data.dataset_saved) {
    showDatasetToast(data.dataset_saved);
  }

  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict-banner ${data.severity}`;
  document.getElementById("verdictBadge").textContent = data.disease_detected
    ? "DISEASE POSITIVE"
    : "DISEASE NEGATIVE";
  document.getElementById("verdictTitle").textContent = data.verdict_title;
  document.getElementById("verdictSummary").textContent = data.verdict_summary;
  document.getElementById("confidenceVal").textContent = `${(data.confidence * 100).toFixed(1)}%`;
  document.getElementById("diseaseRiskVal").textContent = `Disease Risk: ${(data.disease_probability * 100).toFixed(1)}%`;

  const probBars = document.getElementById("probBars");
  const order = ["normal", "pancreatitis", "cancer"];
  probBars.innerHTML = order
    .map((cls) => {
      const pct = ((data.probabilities[cls] || 0) * 100).toFixed(1);
      return `
        <div class="prob-row">
          <strong style="text-transform:capitalize">${cls}</strong>
          <div class="bar-track"><div class="bar-fill bar-${cls}" style="width:${pct}%"></div></div>
          <span>${pct}%</span>
        </div>
      `;
    })
    .join("");

  const metaStrip = document.getElementById("metaStrip");
  metaStrip.innerHTML = `
    <span class="meta-chip">U-Net ROI Crop: ${data.used_unet_segmentation ? "Enabled" : "Bypassed"}</span>
    <span class="meta-chip">Pancreas Mask Coverage: ${data.pancreas_area_pct}%</span>
    <span class="meta-chip">Slice: ${data.slice_idx + 1} / ${data.total_slices}</span>
  `;

  const downloadLink = document.getElementById("downloadCombined");
  if (data.combined_image_url) {
    downloadLink.href = `${data.combined_image_url}?t=${Date.now()}`;
    downloadLink.classList.remove("hidden");
  } else {
    downloadLink.classList.add("hidden");
  }

  const panelsGrid = document.getElementById("panelsGrid");
  const panelMeta = [
    ["segmentation", data.used_unet_segmentation ? "1. CT + U-Net Pancreas Mask" : "1. Input CT / ROI"],
    ["roi", "2. Cropped Pancreas ROI"],
    ["gradcam", "3. Grad-CAM++ Attention"],
    ["shap", "4. SHAP Pixel Attribution"],
  ];

  panelsGrid.innerHTML = panelMeta
    .filter(([key]) => data.panel_urls && data.panel_urls[key])
    .map(
      ([key, title]) => `
        <div class="panel-card">
          <h4>${title}</h4>
          <img src="${data.panel_urls[key]}?t=${Date.now()}" alt="${title}" />
        </div>
      `
    )
    .join("");
}

predictForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files.length) {
    showError("Please choose a patient scan file (.png, .jpg, .npz, .npy, .nii) or click a test sample below.");
    return;
  }

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  formData.append("patient_id", document.getElementById("patientId").value || "Patient-001");
  formData.append("scan_date", scanDateInput ? scanDateInput.value : "");
  formData.append("use_unet", document.getElementById("useUnet").checked ? "true" : "false");
  formData.append("compute_shap", document.getElementById("computeShap").checked ? "true" : "false");
  formData.append("save_to_dataset", saveToDatasetCheckbox && saveToDatasetCheckbox.checked ? "true" : "false");
  formData.append("dataset_label", document.getElementById("datasetLabel").value);
  formData.append("dataset_stage", document.getElementById("datasetStage").value);
  formData.append("dataset_source", document.getElementById("datasetSource").value || "web_upload");
  const sliceVal = document.getElementById("sliceIdx").value;
  if (sliceVal !== "") {
    formData.append("slice_idx", sliceVal);
  }

  setLoading(true);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Prediction failed.");
    renderResult(payload);
    if (payload.dataset_saved) {
      await loadDatasetSummary();
    }
  } catch (err) {
    showError(err.message);
  } finally {
    submitBtn.disabled = false;
    if (saveOnlyBtn) saveOnlyBtn.disabled = false;
  }
});

if (saveOnlyBtn) {
  saveOnlyBtn.addEventListener("click", async () => {
    if (!fileInput.files.length) {
      showError("Please upload a scan file before saving to the dataset.");
      return;
    }
    const chosenLabel = document.getElementById("datasetLabel").value;
    if (chosenLabel === "auto") {
      showError("Select an explicit class label (Normal, Pancreatitis, or Cancer) for Save Only, or click Analyze Patient Scan to auto-label.");
      return;
    }
    if (!scanDateInput || !scanDateInput.value) {
      showError("Please enter the required Scan / Entry Date.");
      return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("patient_id", document.getElementById("patientId").value || "Patient-001");
    formData.append("scan_date", scanDateInput.value);
    formData.append("label", chosenLabel);
    formData.append("stage", document.getElementById("datasetStage").value);
    formData.append("source", document.getElementById("datasetSource").value || "web_upload");
    formData.append("use_unet", document.getElementById("useUnet").checked ? "true" : "false");
    const sliceVal = document.getElementById("sliceIdx").value;
    if (sliceVal !== "") {
      formData.append("slice_idx", sliceVal);
    }

    setLoading(true);
    try {
      const res = await fetch("/api/dataset/add", { method: "POST", body: formData });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.detail || "Failed to save record.");
      loadingState.classList.add("hidden");
      emptyState.classList.remove("hidden");
      showDatasetToast(payload);
      await loadDatasetSummary();
    } catch (err) {
      showError(err.message);
    } finally {
      submitBtn.disabled = false;
      saveOnlyBtn.disabled = false;
    }
  });
}

async function runSample(sample) {
  const formData = new FormData();
  formData.append("sample_path", sample.path);
  formData.append("patient_id", `Demo-${sample.ground_truth.toUpperCase()}`);
  formData.append("use_unet", sample.mode === "full_ct" ? "true" : "false");
  formData.append("compute_shap", document.getElementById("computeShap").checked ? "true" : "false");

  setLoading(true);
  try {
    const res = await fetch("/api/predict-sample", { method: "POST", body: formData });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Sample prediction failed.");
    renderResult(payload);
  } catch (err) {
    showError(err.message);
  } finally {
    submitBtn.disabled = false;
  }
}

async function initDashboard() {
  try {
    const healthRes = await fetch("/api/health");
    setStatusPills(await healthRes.json());
  } catch {
    setStatusPills({ classifier_ready: false, unet_ready: false });
  }

  try {
    const smpRes = await fetch("/api/samples");
    const { samples } = await smpRes.json();
    const list = document.getElementById("samplesList");
    if (!samples || !samples.length) {
      list.innerHTML = '<span class="muted">No test samples found. Run the training pipeline first.</span>';
    } else {
      list.innerHTML = "";
      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.innerHTML = `<span>${s.label}</span><span class="pill pill-muted">Test</span>`;
        btn.addEventListener("click", () => runSample(s));
        list.appendChild(btn);
      });
    }
  } catch {
    document.getElementById("samplesList").innerHTML = '<span class="muted">Could not load samples.</span>';
  }

  try {
    const metRes = await fetch("/api/metrics");
    const m = await metRes.json();
    const body = document.getElementById("metricsBody");
    const cls = m.classification_test;
    const seg = m.segmentation && m.segmentation.test;
    if (!cls && !seg) {
      body.innerHTML = '<span class="muted">Metrics not available yet. Run python run_pipeline.py.</span>';
      return;
    }

    const kpis = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Stage 2 Test Accuracy</div><div class="kpi-val">${cls ? (cls.accuracy * 100).toFixed(2) + "%" : "--"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Stage 2 Macro-F1</div><div class="kpi-val">${cls ? (cls.f1_macro * 100).toFixed(2) + "%" : "--"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Stage 2 ROC-AUC (OvR)</div><div class="kpi-val">${cls && cls.roc_auc_ovr ? cls.roc_auc_ovr.toFixed(4) : "--"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Stage 2 Specificity</div><div class="kpi-val">${cls ? (cls.specificity_macro * 100).toFixed(2) + "%" : "--"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Stage 1 U-Net Test Dice</div><div class="kpi-val">${seg ? seg.dice.toFixed(4) : "--"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Stage 1 U-Net Test IoU</div><div class="kpi-val">${seg ? seg.iou.toFixed(4) : "--"}</div></div>
      </div>
    `;

    let table = "";
    if (m.ablation && m.ablation.length) {
      const rowsHtml = m.ablation
        .map(
          (r) => `
          <tr>
            <td>${r.experiment}</td>
            <td>${r.input_mode}</td>
            <td>${r.loss}</td>
            <td>${(Number(r.accuracy) * 100).toFixed(2)}%</td>
            <td>${(Number(r.f1_macro) * 100).toFixed(2)}%</td>
            <td>${Number(r.roc_auc_ovr).toFixed(4)}</td>
          </tr>
        `
        )
        .join("");
      table = `
        <table class="ablation-table">
          <thead>
            <tr><th>Experiment</th><th>Input</th><th>Loss</th><th>Test Acc</th><th>Macro-F1</th><th>ROC-AUC</th></tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      `;
    }

    body.innerHTML = kpis + table;
  } catch {
    document.getElementById("metricsBody").innerHTML = '<span class="muted">Could not load metrics.</span>';
  }
  try {
    await loadDatasetSummary();
  } catch {
    document.getElementById("datasetBody").innerHTML = '<span class="muted">Could not load dataset records.</span>';
  }
}

async function loadDatasetSummary() {
  const res = await fetch("/api/dataset");
  const ds = await res.json();
  const labelEl = document.getElementById("datasetManifestLabel");
  const bodyEl = document.getElementById("datasetBody");
  if (labelEl) {
    labelEl.textContent = ds.active_manifest
      ? `Active Manifest: ${ds.active_manifest}`
      : `User Manifest: ${ds.user_manifest}`;
  }

  const kpis = `
    <div class="kpi-grid">
      <div class="kpi-box"><div class="kpi-label">User-Added Scans</div><div class="kpi-val">${ds.user_total}</div></div>
      <div class="kpi-box"><div class="kpi-label">Combined Dataset Total</div><div class="kpi-val">${ds.combined_total}</div></div>
      <div class="kpi-box"><div class="kpi-label">Total Normal</div><div class="kpi-val">${ds.combined_counts.normal || 0}</div></div>
      <div class="kpi-box"><div class="kpi-label">Total Pancreatitis</div><div class="kpi-val">${ds.combined_counts.pancreatitis || 0}</div></div>
      <div class="kpi-box"><div class="kpi-label">Total Cancer</div><div class="kpi-val">${ds.combined_counts.cancer || 0}</div></div>
    </div>
  `;

  let table = '<p class="muted">No user-submitted patient records yet. Enter a Scan / Entry Date and upload a scan above to add one.</p>';
  if (ds.recent_records && ds.recent_records.length) {
    const rowsHtml = ds.recent_records
      .map(
        (r) => `
        <tr>
          <td>${r.scan_date || "--"}</td>
          <td>${r.patient_id}</td>
          <td style="text-transform:capitalize">${r.label}</td>
          <td>${r.stage || "unknown"}</td>
          <td><code>${r.split}</code></td>
          <td>${r.source || "web_upload"}</td>
        </tr>
      `
      )
      .join("");
    table = `
      <table class="ablation-table">
        <thead>
          <tr><th>Scan Date</th><th>Patient ID</th><th>Label</th><th>Stage</th><th>Split</th><th>Source</th></tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }
  bodyEl.innerHTML = kpis + table;
}

initDashboard();
