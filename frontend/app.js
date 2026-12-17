const BACKEND_STORAGE_KEY = "pancreas_backend_url";

function getConfiguredBackendUrl() {
  const saved = (localStorage.getItem(BACKEND_STORAGE_KEY) || "").trim().replace(/\/+$/, "");
  return saved;
}

function apiUrl(path) {
  const base = getConfiguredBackendUrl();
  return base ? `${base}${path}` : path;
}

function assetUrl(path) {
  if (!path) return path;
  if (/^https?:\/\//i.test(path)) return path;
  const base = getConfiguredBackendUrl();
  if (base && path.startsWith("/artifacts/")) {
    return `${base}${path}`;
  }
  return path;
}

let STATIC_MODE = false;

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

const backendBar = document.getElementById("backendBar");
const backendUrlInput = document.getElementById("backendUrlInput");
const saveBackendUrlBtn = document.getElementById("saveBackendUrlBtn");
const clearBackendUrlBtn = document.getElementById("clearBackendUrlBtn");
const exportCsvBtn = document.getElementById("exportCsvBtn");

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

if (backendUrlInput) {
  backendUrlInput.value = getConfiguredBackendUrl();
}
if (saveBackendUrlBtn) {
  saveBackendUrlBtn.addEventListener("click", () => {
    const val = (backendUrlInput.value || "").trim().replace(/\/+$/, "");
    if (val) {
      localStorage.setItem(BACKEND_STORAGE_KEY, val);
    } else {
      localStorage.removeItem(BACKEND_STORAGE_KEY);
    }
    window.location.reload();
  });
}
if (clearBackendUrlBtn) {
  clearBackendUrlBtn.addEventListener("click", () => {
    localStorage.removeItem(BACKEND_STORAGE_KEY);
    if (backendUrlInput) backendUrlInput.value = "";
    window.location.reload();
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
  const modePill = STATIC_MODE
    ? '<span class="pill pill-warn">Vercel Static Demo</span>'
    : '<span class="pill pill-ok">Live ML Backend</span>';
  container.innerHTML = `${modePill} ${unetPill} ${clsPill}`;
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
    const url = assetUrl(data.combined_image_url);
    downloadLink.href = `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;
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
    .map(([key, title]) => {
      const url = assetUrl(data.panel_urls[key]);
      return `
        <div class="panel-card">
          <h4>${title}</h4>
          <img src="${url}?t=${Date.now()}" alt="${title}" />
        </div>
      `;
    })
    .join("");
}

function getLocalRecords() {
  try {
    return JSON.parse(localStorage.getItem("pancreas_user_records") || "[]");
  } catch {
    return [];
  }
}

function saveLocalRecord(record) {
  const existing = getLocalRecords();
  existing.push(record);
  localStorage.setItem("pancreas_user_records", JSON.stringify(existing));
  return existing;
}

predictForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files.length) {
    showError("Please choose a patient scan file (.png, .jpg, .npz, .npy, .nii) or click a test sample below.");
    return;
  }

  if (STATIC_MODE) {
    showError(
      "Live custom scan inference requires connecting a running PyTorch backend URL in the bar at the top (or running python app.py locally). You can test all 4 held-out scans below or click 'Save Only to Dataset' to record patient entries with dates."
    );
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
    const res = await fetch(apiUrl("/api/predict"), { method: "POST", body: formData });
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

    if (STATIC_MODE) {
      const pid = document.getElementById("patientId").value || "Patient-001";
      const rec = {
        patient_id: pid,
        scan_date: scanDateInput.value,
        image_path: fileInput.files[0].name,
        label: chosenLabel,
        stage: document.getElementById("datasetStage").value,
        split: "train",
        source: document.getElementById("datasetSource").value || "vercel_web_upload",
      };
      const all = saveLocalRecord(rec);
      showDatasetToast({
        record: rec,
        user_total: all.length,
        combined_total: 219 + all.length,
      });
      await loadDatasetSummary();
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
      const res = await fetch(apiUrl("/api/dataset/add"), { method: "POST", body: formData });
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
  setLoading(true);
  try {
    if (STATIC_MODE && sample.precomputed_url) {
      const res = await fetch(sample.precomputed_url);
      if (!res.ok) throw new Error("Precomputed sample result not found.");
      const payload = await res.json();
      renderResult(payload);
      return;
    }

    const formData = new FormData();
    formData.append("sample_path", sample.path);
    formData.append("patient_id", `Demo-${sample.ground_truth.toUpperCase()}`);
    formData.append("use_unet", sample.mode === "full_ct" ? "true" : "false");
    formData.append("compute_shap", document.getElementById("computeShap").checked ? "true" : "false");

    const res = await fetch(apiUrl("/api/predict-sample"), { method: "POST", body: formData });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Sample prediction failed.");
    renderResult(payload);
  } catch (err) {
    showError(err.message);
  } finally {
    submitBtn.disabled = false;
    if (saveOnlyBtn) saveOnlyBtn.disabled = false;
  }
}

async function fetchJsonWithStaticFallback(apiPath, staticPath) {
  try {
    const res = await fetch(apiUrl(apiPath));
    const ctype = res.headers.get("content-type") || "";
    if (res.ok && ctype.includes("application/json")) {
      return { data: await res.json(), isStatic: false };
    }
  } catch {
    // Fall through to static bundle
  }
  const sRes = await fetch(staticPath);
  if (!sRes.ok) throw new Error(`Failed loading ${staticPath}`);
  return { data: await sRes.json(), isStatic: true };
}

async function initDashboard() {
  try {
    const { data, isStatic } = await fetchJsonWithStaticFallback("/api/health", "./data/health.json");
    STATIC_MODE = isStatic;
    if (STATIC_MODE && backendBar) {
      backendBar.classList.remove("hidden");
    }
    setStatusPills(data);
  } catch {
    STATIC_MODE = true;
    if (backendBar) backendBar.classList.remove("hidden");
    setStatusPills({ classifier_ready: false, unet_ready: false });
  }

  try {
    const { data } = await fetchJsonWithStaticFallback("/api/samples", "./data/samples.json");
    const samples = data.samples;
    const list = document.getElementById("samplesList");
    if (!samples || !samples.length) {
      list.innerHTML = '<span class="muted">No test samples found.</span>';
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
    const { data: m } = await fetchJsonWithStaticFallback("/api/metrics", "./data/metrics.json");
    const body = document.getElementById("metricsBody");
    const cls = m.classification_test;
    const seg = m.segmentation && m.segmentation.test;
    if (!cls && !seg) {
      body.innerHTML = '<span class="muted">Metrics not available yet. Run python run_pipeline.py.</span>';
    } else {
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

      let plotsHtml = "";
      if (m.plots && (m.plots.confusion_matrix || m.plots.roc_curves)) {
        plotsHtml = '<div class="plots-grid">';
        if (m.plots.confusion_matrix) {
          plotsHtml += `<div class="plot-card"><h4>Test Confusion Matrix</h4><img src="${assetUrl(m.plots.confusion_matrix)}" alt="Confusion Matrix" /></div>`;
        }
        if (m.plots.roc_curves) {
          plotsHtml += `<div class="plot-card"><h4>One-vs-Rest ROC Curves</h4><img src="${assetUrl(m.plots.roc_curves)}" alt="ROC Curves" /></div>`;
        }
        if (m.plots.cls_curves) {
          plotsHtml += `<div class="plot-card"><h4>ResNet50+CBAM Training Curves</h4><img src="${assetUrl(m.plots.cls_curves)}" alt="Classifier Curves" /></div>`;
        }
        plotsHtml += "</div>";
      }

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

      body.innerHTML = kpis + plotsHtml + table;
    }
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
  let ds;
  if (!STATIC_MODE) {
    const res = await fetch(apiUrl("/api/dataset"));
    ds = await res.json();
  } else {
    const baseRes = await fetch("./data/dataset.json");
    ds = await baseRes.json();
    const localRecs = getLocalRecords();
    localRecs.forEach((r) => {
      ds.user_total += 1;
      ds.combined_total += 1;
      ds.combined_counts[r.label] = (ds.combined_counts[r.label] || 0) + 1;
      ds.recent_records.unshift(r);
    });
    if (exportCsvBtn && localRecs.length > 0) {
      exportCsvBtn.classList.remove("hidden");
      exportCsvBtn.onclick = () => {
        const headers = ["patient_id", "scan_date", "image_path", "label", "split", "source", "stage"];
        const csvRows = [headers.join(",")].concat(
          localRecs.map((r) => headers.map((h) => JSON.stringify(r[h] || "")).join(","))
        );
        const blob = new Blob([csvRows.join("\n")], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "user_cls_manifest.csv";
        a.click();
        URL.revokeObjectURL(url);
      };
    }
  }

  const labelEl = document.getElementById("datasetManifestLabel");
  const bodyEl = document.getElementById("datasetBody");
  if (labelEl) {
    labelEl.textContent = STATIC_MODE
      ? "Browser Session + Base Manifest (Download CSV supported)"
      : ds.active_manifest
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
