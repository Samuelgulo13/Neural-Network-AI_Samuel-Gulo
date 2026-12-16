/**
 * Mesin Inferensi WebAssembly Mandiri (LiteRT.js XNNPACK) + Filter OOD 3 Lapis
 * Berjalan 100% di browser melalui Cloudflare Workers tanpa ketergantungan server Python lokal.
 */

import { loadLiteRt, loadAndCompile, Tensor } from "https://esm.run/@litertjs/core@2.6.0";

const LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const MODEL_URL = "/models/pc_parts_model.tflite";
const LABELS_URL = "/models/class_labels.json";
const OOD_URL = "/models/ood_calibration.json";

const DEFAULT_DISPLAY_METADATA = {
  cables: { title: "Kabel Komputer (Cables)", desc: "Kabel daya PSU, kabel data SATA, atau kabel konektor periferal dan internal PC." },
  case: { title: "Casing Komputer (PC Case)", desc: "Sasis pelindung tempat merakit motherboard, PSU, kartu grafis, dan sistem pendingin." },
  cpu: { title: "Prosesor (CPU)", desc: "Central Processing Unit, unit pemrosesan utama instruksi komputasi pada motherboard." },
  gpu: { title: "Kartu Grafis (GPU / VGA Card)", desc: "Graphics Processing Unit khusus pemrosesan visual, rendering 3D, dan komputasi paralel." },
  hdd: { title: "Hard Disk Drive (HDD)", desc: "Perangkat penyimpanan data magnetik berbasis piringan berputar berkapasitas besar." },
  headset: { title: "Headset / Headphone", desc: "Perangkat audio kepala untuk keluaran suara dan komunikasi mikrofon." },
  keyboard: { title: "Papan Ketik (Keyboard)", desc: "Perangkat input utama berbasis tombol mekanis maupun membran untuk pengetikan." },
  microphone: { title: "Mikrofon (Microphone)", desc: "Perangkat input penangkap gelombang suara untuk perekaman dan komunikasi." },
  monitor: { title: "Monitor Komputer", desc: "Layar penampil visual keluaran grafis dari sistem komputer." },
  motherboard: { title: "Motherboard (Papan Induk)", desc: "Papan sirkuit utama penghubung CPU, RAM, GPU, penyimpanan, dan seluruh periferal." },
  mouse: { title: "Mouse Komputer", desc: "Perangkat input penunjuk genggam untuk navigasi kursor pada antarmuka grafis." },
  ram: { title: "Memori RAM (Random Access Memory)", desc: "Keping memori kerja akses cepat sementara bagi sistem operasi dan aplikasi aktif." },
  speakers: { title: "Speaker Komputer", desc: "Perangkat pengeras suara eksternal untuk keluaran audio komputer." },
  webcam: { title: "Kamera Web (Webcam)", desc: "Kamera digital penangkap video langsung untuk konferensi dan pemindaian visual." },
  bukan_komponen: { title: "Bukan Komponen Komputer", desc: "Objek berada di luar kategori perangkat keras dan periferal komputer." },
};

const SVG_CHECK_SHIELD = `
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
    <polyline points="9 12 11 14 15 10"/>
  </svg>`;

const SVG_REJECT_OCTAGON = `
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>
    <line x1="15" y1="9" x2="9" y2="15"/>
    <line x1="9" y1="9" x2="15" y2="15"/>
  </svg>`;

// State
let liteRtInitPromise = null;
let compiledModel = null;
let labelsMeta = null;
let oodCalibration = null;
let engineReady = false;

let currentSensitivity = "balanced";
let currentUploadDataUrl = null;
let lastAnalyzedDataUrl = null;
let mediaStream = null;
let autoScanTimer = null;
let isPredicting = false;

// Offscreen preprocessing canvas (224x224)
const preprocessCanvas = document.createElement("canvas");
const preprocessCtx = preprocessCanvas.getContext("2d", { willReadFrequently: true });

// DOM Elements
const modelStatusPill = document.getElementById("modelStatusPill");
const btnReloadModel = document.getElementById("btnReloadModel");
const setupGuideBanner = document.getElementById("setupGuideBanner");
const setupBannerText = document.getElementById("setupBannerText");
const segButtons = document.querySelectorAll(".seg-btn");

const tabUpload = document.getElementById("tabUpload");
const tabCamera = document.getElementById("tabCamera");
const paneUpload = document.getElementById("paneUpload");
const paneCamera = document.getElementById("paneCamera");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const uploadEmptyState = document.getElementById("uploadEmptyState");
const uploadPreviewWrap = document.getElementById("uploadPreviewWrap");
const uploadPreviewImg = document.getElementById("uploadPreviewImg");
const uploadMetaRow = document.getElementById("uploadMetaRow");
const uploadFileName = document.getElementById("uploadFileName");
const uploadFileSize = document.getElementById("uploadFileSize");
const btnAnalyzeUpload = document.getElementById("btnAnalyzeUpload");
const btnClearUpload = document.getElementById("btnClearUpload");

const cameraDeviceSelect = document.getElementById("cameraDeviceSelect");
const chkAutoScan = document.getElementById("chkAutoScan");
const cameraEmptyState = document.getElementById("cameraEmptyState");
const cameraVideo = document.getElementById("cameraVideo");
const cameraCanvas = document.getElementById("cameraCanvas");
const btnStartCamera = document.getElementById("btnStartCamera");
const btnCaptureCamera = document.getElementById("btnCaptureCamera");
const btnStopCamera = document.getElementById("btnStopCamera");
const inputErrorBox = document.getElementById("inputErrorBox");

const telemetryLatency = document.getElementById("telemetryLatency");
const resultIdleState = document.getElementById("resultIdleState");
const resultActiveWrap = document.getElementById("resultActiveWrap");
const verdictBanner = document.getElementById("verdictBanner");
const verdictIconWrap = document.getElementById("verdictIconWrap");
const verdictStatusChip = document.getElementById("verdictStatusChip");
const verdictClassCode = document.getElementById("verdictClassCode");
const verdictHeading = document.getElementById("verdictHeading");
const verdictDescription = document.getElementById("verdictDescription");
const verdictReasonNote = document.getElementById("verdictReasonNote");

const metricConfidence = document.getElementById("metricConfidence");
const metricSimilarity = document.getElementById("metricSimilarity");
const metricNegativeProb = document.getElementById("metricNegativeProb");
const metricEntropy = document.getElementById("metricEntropy");
const oodLayersList = document.getElementById("oodLayersList");
const topBarsContainer = document.getElementById("topBarsContainer");
const candidatesFootnote = document.getElementById("candidatesFootnote");
const catalogChips = document.querySelectorAll(".cat-chip");

function showError(msg) {
  if (!msg) {
    inputErrorBox.hidden = true;
    inputErrorBox.textContent = "";
    return;
  }
  inputErrorBox.textContent = msg;
  inputErrorBox.hidden = false;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

// ============================================================================
// MATH & 3-LAYER OOD ENGINE (1:1 PORT FROM PYTHON ood_engine.py)
// ============================================================================
function l2Unit(vec) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  const out = new Float32Array(vec.length);
  if (norm < 1e-8) return out;
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm;
  }
  return out;
}

function dotProduct(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    s += a[i] * b[i];
  }
  return s;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function evaluateOodDecision(probsRaw, embeddingRaw, meta, calibration, sensitivity = "balanced") {
  const n = probsRaw.length;
  const p = new Float64Array(n);
  let pSum = 0;
  for (let i = 0; i < n; i++) {
    p[i] = Math.max(0, Number(probsRaw[i]) || 0);
    pSum += p[i];
  }
  if (pSum <= 0) {
    for (let i = 0; i < n; i++) p[i] = 1.0 / Math.max(1, n);
  } else {
    for (let i = 0; i < n; i++) p[i] /= pSum;
  }

  const classes = meta.classes;
  const negClass = meta.negative_class || "bukan_komponen";
  const displayMeta = { ...DEFAULT_DISPLAY_METADATA, ...(meta.display_metadata || {}) };

  const negIdx = classes.indexOf(negClass);
  const pcIndices = [];
  for (let i = 0; i < classes.length; i++) {
    if (i !== negIdx) pcIndices.push(i);
  }

  const cal = calibration || {};
  const baseNegMax = Number(cal.max_negative_prob ?? 0.35);
  const baseMinConf = Number(cal.default_min_confidence ?? 0.55);
  const baseMaxEnt = Number(cal.default_max_entropy ?? 0.65);

  let mode = (sensitivity || "balanced").toLowerCase();
  let maxNegProb = baseNegMax;
  let minConfidence = baseMinConf;
  let maxEntropy = baseMaxEnt;
  let simOffset = 0.0;

  if (mode === "strict") {
    maxNegProb = Math.max(0.18, baseNegMax - 0.10);
    minConfidence = Math.min(0.88, baseMinConf + 0.12);
    maxEntropy = Math.max(0.32, baseMaxEnt - 0.12);
    simOffset = 0.06;
  } else if (mode === "relaxed") {
    maxNegProb = Math.min(0.65, baseNegMax + 0.15);
    minConfidence = Math.max(0.32, baseMinConf - 0.13);
    maxEntropy = Math.min(0.84, baseMaxEnt + 0.12);
    simOffset = -0.07;
  } else {
    mode = "balanced";
  }

  let overallTopIdx = 0;
  for (let i = 1; i < n; i++) {
    if (p[i] > p[overallTopIdx]) overallTopIdx = i;
  }
  const overallTopClass = classes[overallTopIdx];
  const negativeProb = negIdx >= 0 ? p[negIdx] : 0.0;

  let bestPcIdx = pcIndices[0];
  for (const idx of pcIndices) {
    if (p[idx] > p[bestPcIdx]) bestPcIdx = idx;
  }
  const bestPcClass = classes[bestPcIdx];
  const bestPcProb = p[bestPcIdx];

  // Normalized Shannon entropy in [0, 1]
  let entSum = 0;
  for (let i = 0; i < n; i++) {
    entSum += p[i] * Math.log(Math.max(p[i], 1e-12));
  }
  const entropyVal = clamp(-entSum / Math.log(Math.max(2, n)), 0.0, 1.0);

  // Layer 1: Explicit Negative Class Detector
  const layer1Passed = negIdx >= 0 ? (overallTopClass !== negClass && negativeProb < maxNegProb) : true;

  // Layer 2: L2 Feature Embedding Cosine Similarity
  const centroids = cal.centroids || {};
  const simThresholds = cal.similarity_thresholds || {};
  let cosineSim = null;
  let simThreshold = null;
  let layer2Passed = true;

  if (embeddingRaw && centroids[bestPcClass]) {
    const embU = l2Unit(embeddingRaw);
    const centU = l2Unit(centroids[bestPcClass]);
    if (embU.length === centU.length && embU.length > 0) {
      cosineSim = dotProduct(embU, centU);
      const rawThr = Number(simThresholds[bestPcClass] ?? 0.58);
      simThreshold = clamp(rawThr + simOffset, 0.25, 0.92);
      layer2Passed = cosineSim >= simThreshold;
    }
  }

  // Layer 3: Minimum Confidence & Maximum Entropy Gate
  const confPassed = bestPcProb >= minConfidence;
  const entropyPassed = entropyVal <= maxEntropy;
  const layer3Passed = confPassed && entropyPassed;

  const isPcPart = Boolean(layer1Passed && layer2Passed && layer3Passed);

  const rankedPc = [...pcIndices].sort((a, b) => p[b] - p[a]).slice(0, 5);
  const topPredictions = rankedPc.map((idx) => ({
    class_key: classes[idx],
    title: (displayMeta[classes[idx]] || { title: classes[idx] }).title,
    probability: p[idx],
  }));

  const oodChecks = {
    layer1_negative_class: {
      passed: layer1Passed,
      negative_probability: negativeProb,
      max_allowed: maxNegProb,
    },
    layer2_embedding_similarity: {
      passed: layer2Passed,
      cosine_similarity: cosineSim,
      min_required: simThreshold,
    },
    layer3_confidence_entropy: {
      passed: layer3Passed,
      confidence: bestPcProb,
      min_confidence: minConfidence,
      normalized_entropy: entropyVal,
      max_entropy: maxEntropy,
    },
  };

  if (!isPcPart) {
    let reason = "";
    let rejectedBy = "";
    if (!layer1Passed) {
      reason = `Objek terdeteksi berada di luar perangkat keras komputer (skor bukan_komponen ${(negativeProb * 100).toFixed(1)}% melewati batas ${(maxNegProb * 100).toFixed(1)}%).`;
      rejectedBy = "Lapis 1: Kelas Penolak Objek Umum";
    } else if (!layer2Passed && cosineSim !== null && simThreshold !== null) {
      reason = `Ciri struktur visual objek tidak cocok dengan profil komponen komputer (kemiripan fitur ${(cosineSim * 100).toFixed(1)}%, di bawah ambang ${(simThreshold * 100).toFixed(1)}%).`;
      rejectedBy = "Lapis 2: Ketidakcocokan Vektor Fitur Visual";
    } else if (!confPassed) {
      reason = `Tingkat keyakinan deteksi terlalu rendah (${(bestPcProb * 100).toFixed(1)}%, minimal ${(minConfidence * 100).toFixed(1)}%) sehingga ditolak sebagai komponen komputer.`;
      rejectedBy = "Lapis 3: Keyakinan di Bawah Ambang Minimum";
    } else {
      reason = `Pola gambar terlalu ambigu di antara banyak kelas (entropi distribusi ${(entropyVal * 100).toFixed(1)}% melebihi batas ${(maxEntropy * 100).toFixed(1)}%).`;
      rejectedBy = "Lapis 3: Ketidakpastian Entropi Tinggi";
    }

    return {
      is_pc_part: false,
      sensitivity: mode,
      verdict_title: "Bukan Komponen Komputer",
      verdict_reason: reason,
      rejected_by: rejectedBy,
      predicted_class: null,
      display_name: "Bukan Komponen Komputer",
      description: "Gambar atau objek di depan kamera tidak dikenali sebagai salah satu dari 14 komponen komputer.",
      confidence: bestPcProb,
      negative_probability: negativeProb,
      cosine_similarity: cosineSim,
      similarity_threshold: simThreshold,
      normalized_entropy: entropyVal,
      ood_checks: oodChecks,
      top_predictions: topPredictions,
    };
  }

  const metaEntry = displayMeta[bestPcClass] || {
    title: bestPcClass.toUpperCase(),
    desc: "Komponen perangkat keras komputer.",
  };

  return {
    is_pc_part: true,
    sensitivity: mode,
    verdict_title: metaEntry.title,
    verdict_reason: "Objek terverifikasi lolos seluruh 3 lapis pemeriksaan fitur perangkat keras komputer.",
    rejected_by: null,
    predicted_class: bestPcClass,
    display_name: metaEntry.title,
    description: metaEntry.desc,
    confidence: bestPcProb,
    negative_probability: negativeProb,
    cosine_similarity: cosineSim,
    similarity_threshold: simThreshold,
    normalized_entropy: entropyVal,
    ood_checks: oodChecks,
    top_predictions: topPredictions,
  };
}

// ============================================================================
// WEBASSEMBLY MODEL INITIALIZATION & INFERENCE
// ============================================================================
async function initEdgeModel(forceReload = false) {
  engineReady = false;
  setupGuideBanner.hidden = true;
  modelStatusPill.className = "status-pill status-loading";
  modelStatusPill.textContent = "Memuat mesin AI WebAssembly...";

  try {
    if (!liteRtInitPromise) {
      liteRtInitPromise = loadLiteRt(LITERT_WASM_DIR);
    }
    await liteRtInitPromise;

    if (forceReload && compiledModel) {
      try {
        compiledModel.delete();
      } catch (_) {}
      compiledModel = null;
    }

    const cacheOpt = forceReload ? "no-cache" : "default";
    const [labelsResp, oodResp] = await Promise.all([
      fetch(LABELS_URL, { cache: cacheOpt }),
      fetch(OOD_URL, { cache: cacheOpt }),
    ]);

    if (!labelsResp.ok) throw new Error(`Gagal memuat class_labels.json (${labelsResp.status})`);
    if (!oodResp.ok) throw new Error(`Gagal memuat ood_calibration.json (${oodResp.status})`);

    labelsMeta = await labelsResp.json();
    oodCalibration = await oodResp.json();

    modelStatusPill.textContent = "Mengompilasi model TFLite...";
    compiledModel = await loadAndCompile(MODEL_URL, { accelerator: "wasm" });

    // Warmup run (1x224x224x3 zeros)
    const imgSize = Number(labelsMeta.img_size || 224);
    const dummyTensor = new Tensor(new Float32Array(imgSize * imgSize * 3), [1, imgSize, imgSize, 3]);
    let warmOuts = [];
    try {
      warmOuts = await compiledModel.run([dummyTensor]);
    } finally {
      dummyTensor.delete();
      for (const t of warmOuts) {
        try { t.delete(); } catch (_) {}
      }
    }

    engineReady = true;
    modelStatusPill.className = "status-pill status-ready";
    modelStatusPill.textContent = "Cloudflare Edge AI Aktif (WASM)";
    setupGuideBanner.hidden = true;
  } catch (err) {
    engineReady = false;
    modelStatusPill.className = "status-pill status-error";
    modelStatusPill.textContent = "Gagal memuat model AI";
    setupBannerText.textContent = `Terjadi kendala saat menginisialisasi model di browser: ${err.message || err}. Klik tombol Muat ulang model untuk mencoba kembali.`;
    setupGuideBanner.hidden = false;
  }
}

function loadImageElement(srcUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Gagal membaca berkas citra."));
    img.src = srcUrl;
  });
}

function extractRgbFloat32(imgEl, targetSize) {
  preprocessCanvas.width = targetSize;
  preprocessCanvas.height = targetSize;
  preprocessCtx.imageSmoothingEnabled = true;
  preprocessCtx.imageSmoothingQuality = "high";
  preprocessCtx.clearRect(0, 0, targetSize, targetSize);
  preprocessCtx.drawImage(imgEl, 0, 0, targetSize, targetSize);

  const rgba = preprocessCtx.getImageData(0, 0, targetSize, targetSize).data;
  const rgb = new Float32Array(targetSize * targetSize * 3);
  let dst = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    rgb[dst++] = rgba[i];     // R [0..255]
    rgb[dst++] = rgba[i + 1]; // G [0..255]
    rgb[dst++] = rgba[i + 2]; // B [0..255]
  }
  return rgb;
}

async function runPrediction(imageDataUrl) {
  if (isPredicting) return;
  if (!engineReady || !compiledModel || !labelsMeta) {
    showError("Mesin AI masih sedang dimuat di browser. Tunggu hingga indikator di kanan atas berwarna hijau.");
    return;
  }

  isPredicting = true;
  lastAnalyzedDataUrl = imageDataUrl;
  showError("");

  const origBtnText = btnAnalyzeUpload.querySelector("span").textContent;
  btnAnalyzeUpload.querySelector("span").textContent = "Memeriksa objek...";
  btnAnalyzeUpload.disabled = true;

  let inputTensor = null;
  let outputTensors = [];

  try {
    const t0 = performance.now();
    const imgEl = await loadImageElement(imageDataUrl);
    const origW = imgEl.naturalWidth || imgEl.width;
    const origH = imgEl.naturalHeight || imgEl.height;

    const imgSize = Number(labelsMeta.img_size || 224);
    const embDim = Number(oodCalibration?.embedding_dim || labelsMeta.embedding_dim || 256);
    const numClasses = labelsMeta.classes.length;

    const rgbData = extractRgbFloat32(imgEl, imgSize);
    inputTensor = new Tensor(rgbData, [1, imgSize, imgSize, 3]);
    outputTensors = await compiledModel.run([inputTensor]);

    let probsArr = null;
    let embArr = null;

    for (const outT of outputTensors) {
      const shp = outT.shape;
      const lastDim = shp[shp.length - 1];
      const copied = Float32Array.from(await outT.data());
      if (lastDim === numClasses && !probsArr) {
        probsArr = copied;
      } else if (lastDim === embDim && !embArr) {
        embArr = copied;
      }
    }

    if (!probsArr && outputTensors.length > 0) {
      probsArr = Float32Array.from(await outputTensors[0].data());
    }

    const latencyMs = (performance.now() - t0).toFixed(1);
    const result = evaluateOodDecision(
      probsArr,
      embArr,
      labelsMeta,
      oodCalibration,
      currentSensitivity
    );
    result.latency_ms = latencyMs;
    result.image_resolution = `${origW}x${origH}`;
    renderResult(result);
  } catch (err) {
    showError(`Gagal menjalankan analisis AI di browser: ${err.message || err}`);
  } finally {
    if (inputTensor) {
      try { inputTensor.delete(); } catch (_) {}
    }
    for (const t of outputTensors) {
      try { t.delete(); } catch (_) {}
    }
    isPredicting = false;
    btnAnalyzeUpload.querySelector("span").textContent = origBtnText;
    if (currentUploadDataUrl) btnAnalyzeUpload.disabled = false;
  }
}

// ============================================================================
// UI EVENT HANDLERS & RENDERING
// ============================================================================
btnReloadModel.addEventListener("click", () => initEdgeModel(true));

segButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    segButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentSensitivity = btn.dataset.sensitivity || "balanced";
    if (lastAnalyzedDataUrl && engineReady && !isPredicting) {
      runPrediction(lastAnalyzedDataUrl);
    }
  });
});

function switchTab(mode) {
  showError("");
  if (mode === "upload") {
    tabUpload.classList.add("active");
    tabUpload.setAttribute("aria-selected", "true");
    tabCamera.classList.remove("active");
    tabCamera.setAttribute("aria-selected", "false");
    paneUpload.hidden = false;
    paneCamera.hidden = true;
    stopAutoScan();
  } else {
    tabCamera.classList.add("active");
    tabCamera.setAttribute("aria-selected", "true");
    tabUpload.classList.remove("active");
    tabUpload.setAttribute("aria-selected", "false");
    paneCamera.hidden = false;
    paneUpload.hidden = true;
    populateCameraDevices();
  }
}

tabUpload.addEventListener("click", () => switchTab("upload"));
tabCamera.addEventListener("click", () => switchTab("camera"));

function loadUploadFile(file) {
  showError("");
  if (!file || !file.type.startsWith("image/")) {
    showError("Pilih berkas gambar yang valid (JPG, PNG, atau WebP).");
    return;
  }
  const reader = new FileReader();
  reader.onload = (ev) => {
    currentUploadDataUrl = ev.target.result;
    uploadPreviewImg.src = currentUploadDataUrl;
    uploadEmptyState.hidden = true;
    uploadPreviewWrap.hidden = false;
    uploadMetaRow.hidden = false;
    uploadFileName.textContent = file.name || "gambar_tempel.png";
    uploadFileSize.textContent = formatBytes(file.size || 0);
    btnAnalyzeUpload.disabled = false;
    btnClearUpload.hidden = false;
  };
  reader.readAsDataURL(file);
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    loadUploadFile(fileInput.files[0]);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag-over");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag-over");
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
    loadUploadFile(e.dataTransfer.files[0]);
  }
});

window.addEventListener("paste", (e) => {
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      switchTab("upload");
      loadUploadFile(item.getAsFile());
      break;
    }
  }
});

btnClearUpload.addEventListener("click", () => {
  currentUploadDataUrl = null;
  fileInput.value = "";
  uploadPreviewImg.removeAttribute("src");
  uploadPreviewWrap.hidden = true;
  uploadEmptyState.hidden = false;
  uploadMetaRow.hidden = true;
  btnAnalyzeUpload.disabled = true;
  btnClearUpload.hidden = true;
  showError("");
});

btnAnalyzeUpload.addEventListener("click", () => {
  if (currentUploadDataUrl) {
    runPrediction(currentUploadDataUrl);
  }
});

// Camera Handling
async function populateCameraDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoInputs = devices.filter((d) => d.kind === "videoinput");
    const currentVal = cameraDeviceSelect.value;
    cameraDeviceSelect.innerHTML = "";
    if (videoInputs.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Kamera default perangkat";
      cameraDeviceSelect.appendChild(opt);
      return;
    }
    videoInputs.forEach((dev, idx) => {
      const opt = document.createElement("option");
      opt.value = dev.deviceId;
      opt.textContent = dev.label || `Kamera ${idx + 1}`;
      cameraDeviceSelect.appendChild(opt);
    });
    if (currentVal) cameraDeviceSelect.value = currentVal;
  } catch (_) {}
}

async function startCamera() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Browser ini tidak mendukung akses kamera WebRTC.");
    return;
  }
  stopCamera();
  try {
    const devId = cameraDeviceSelect.value;
    const constraints = {
      video: devId
        ? { deviceId: { exact: devId }, width: { ideal: 960 }, height: { ideal: 720 } }
        : { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 720 } },
      audio: false,
    };
    mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
    cameraVideo.srcObject = mediaStream;
    await cameraVideo.play();
    cameraEmptyState.hidden = true;
    cameraVideo.hidden = false;
    btnStartCamera.hidden = true;
    btnStopCamera.hidden = false;
    btnCaptureCamera.disabled = false;
    await populateCameraDevices();
    if (chkAutoScan.checked) {
      startAutoScan();
    }
  } catch (err) {
    showError(`Tidak dapat mengakses kamera: ${err.message || err}`);
  }
}

function stopAutoScan() {
  if (autoScanTimer) {
    clearInterval(autoScanTimer);
    autoScanTimer = null;
  }
}

function startAutoScan() {
  stopAutoScan();
  autoScanTimer = setInterval(() => {
    if (mediaStream && !cameraVideo.hidden && !isPredicting && engineReady) {
      captureAndPredictCamera();
    }
  }, 1000);
}

function stopCamera() {
  stopAutoScan();
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  cameraVideo.srcObject = null;
  cameraVideo.hidden = true;
  cameraEmptyState.hidden = false;
  btnStartCamera.hidden = false;
  btnStopCamera.hidden = true;
  btnCaptureCamera.disabled = true;
}

function captureAndPredictCamera() {
  if (!mediaStream || cameraVideo.videoWidth === 0) return;
  const w = cameraVideo.videoWidth;
  const h = cameraVideo.videoHeight;
  cameraCanvas.width = w;
  cameraCanvas.height = h;
  const ctx = cameraCanvas.getContext("2d");
  ctx.drawImage(cameraVideo, 0, 0, w, h);
  const dataUrl = cameraCanvas.toDataURL("image/jpeg", 0.9);
  runPrediction(dataUrl);
}

btnStartCamera.addEventListener("click", startCamera);
btnStopCamera.addEventListener("click", stopCamera);
btnCaptureCamera.addEventListener("click", captureAndPredictCamera);
cameraDeviceSelect.addEventListener("change", () => {
  if (mediaStream) startCamera();
});
chkAutoScan.addEventListener("change", () => {
  if (chkAutoScan.checked && mediaStream) {
    startAutoScan();
  } else {
    stopAutoScan();
  }
});

function renderResult(res) {
  resultIdleState.hidden = true;
  resultActiveWrap.hidden = false;

  telemetryLatency.textContent = `${res.latency_ms} ms | ${res.image_resolution || ""}`;

  catalogChips.forEach((chip) => {
    if (res.is_pc_part && chip.dataset.class === res.predicted_class) {
      chip.classList.add("active-match");
    } else {
      chip.classList.remove("active-match");
    }
  });

  if (res.is_pc_part) {
    verdictBanner.className = "verdict-card verdict-valid";
    verdictIconWrap.innerHTML = SVG_CHECK_SHIELD;
    verdictStatusChip.textContent = "Komponen Komputer Terverifikasi";
    verdictClassCode.textContent = `kelas: ${res.predicted_class}`;
    verdictHeading.textContent = res.display_name;
    verdictDescription.textContent = res.description;
    verdictReasonNote.textContent = res.verdict_reason;
    candidatesFootnote.textContent = "Urutan probabilitas komponen";
  } else {
    verdictBanner.className = "verdict-card verdict-rejected";
    verdictIconWrap.innerHTML = SVG_REJECT_OCTAGON;
    verdictStatusChip.textContent = res.rejected_by || "Objek Ditolak oleh Filter OOD";
    verdictClassCode.textContent = "status: non-komponen";
    verdictHeading.textContent = "Bukan Komponen Komputer";
    verdictDescription.textContent = res.description;
    verdictReasonNote.textContent = res.verdict_reason;
    candidatesFootnote.textContent = "Ditolak (hanya referensi kemiripan terdekat)";
  }

  metricConfidence.textContent = `${(res.confidence * 100).toFixed(1)}%`;
  metricSimilarity.textContent =
    res.cosine_similarity !== null && res.cosine_similarity !== undefined
      ? `${(res.cosine_similarity * 100).toFixed(1)}%`
      : "N/A";
  metricNegativeProb.textContent = `${(res.negative_probability * 100).toFixed(1)}%`;
  metricEntropy.textContent = `${(res.normalized_entropy * 100).toFixed(1)}%`;

  const checks = res.ood_checks || {};
  const l1 = checks.layer1_negative_class || {};
  const l2 = checks.layer2_embedding_similarity || {};
  const l3 = checks.layer3_confidence_entropy || {};

  const rows = [
    {
      passed: Boolean(l1.passed),
      title: "Lapis 1: Detektor Kelas Penolak (bukan_komponen)",
      meta: `Skor asing ${(Number(l1.negative_probability || 0) * 100).toFixed(1)}% (batas < ${(Number(l1.max_allowed || 0.35) * 100).toFixed(0)}%)`,
    },
    {
      passed: Boolean(l2.passed),
      title: "Lapis 2: Kemiripan Struktur Fitur (Cosine Similarity)",
      meta:
        l2.cosine_similarity !== null && l2.cosine_similarity !== undefined
          ? `Kemiripan ${(l2.cosine_similarity * 100).toFixed(1)}% (min ${(l2.min_required * 100).toFixed(1)}%)`
          : "Kalibrasi centroid opsional",
    },
    {
      passed: Boolean(l3.passed),
      title: "Lapis 3: Ambang Keyakinan & Kepastian Entropi",
      meta: `Keyakinan ${(Number(l3.confidence || 0) * 100).toFixed(1)}% (min ${(Number(l3.min_confidence || 0.55) * 100).toFixed(0)}%) | Entropi ${(Number(l3.normalized_entropy || 0) * 100).toFixed(0)}%`,
    },
  ];

  oodLayersList.innerHTML = "";
  rows.forEach((r) => {
    const li = document.createElement("li");
    li.className = `ood-row ${r.passed ? "ood-pass" : "ood-fail"}`;
    li.innerHTML = `
      <div class="ood-row-left">
        <span class="ood-status-dot" aria-hidden="true"></span>
        <span>${r.title}</span>
      </div>
      <span class="ood-row-meta">${r.passed ? "LOLOS" : "DITOLAK"} | ${r.meta}</span>
    `;
    oodLayersList.appendChild(li);
  });

  topBarsContainer.innerHTML = "";
  (res.top_predictions || []).forEach((item, idx) => {
    const pct = Math.max(0, Math.min(100, item.probability * 100));
    const row = document.createElement("div");
    row.className = "bar-item";
    const fillClass = res.is_pc_part && idx === 0 ? "bar-fill" : "bar-fill bar-muted";
    row.innerHTML = `
      <div class="bar-label-row">
        <span class="bar-name">${item.title}</span>
        <span class="bar-pct">${pct.toFixed(1)}%</span>
      </div>
      <div class="bar-track">
        <div class="${fillClass}" style="width: ${pct.toFixed(1)}%"></div>
      </div>
    `;
    topBarsContainer.appendChild(row);
  });
}

// Start initializing LiteRT WebAssembly immediately
initEdgeModel(false);
