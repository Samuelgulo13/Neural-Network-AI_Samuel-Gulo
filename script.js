(() => {
  "use strict";

  // SVG Icons (Zero emojis, pure clean inline vectors)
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
  let currentSensitivity = "balanced";
  let currentUploadDataUrl = null;
  let lastAnalyzedDataUrl = null;
  let mediaStream = null;
  let autoScanTimer = null;
  let isPredicting = false;
  let serverReady = false;

  // DOM References
  const modelStatusPill = document.getElementById("modelStatusPill");
  const btnReloadModel = document.getElementById("btnReloadModel");
  const setupGuideBanner = document.getElementById("setupGuideBanner");
  const expectedModelsPath = document.getElementById("expectedModelsPath");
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

  // Health Check & Hot Reload
  async function checkHealth(isManualReload = false) {
    try {
      const endpoint = isManualReload ? "/api/reload" : "/api/health";
      const method = isManualReload ? "POST" : "GET";
      if (isManualReload) {
        modelStatusPill.className = "status-pill status-loading";
        modelStatusPill.textContent = "Memuat ulang model...";
      }
      const resp = await fetch(endpoint, { method });
      const data = await resp.json();

      if (data.models_dir) {
        expectedModelsPath.textContent = data.models_dir;
      }

      if (data.status === "ready") {
        serverReady = true;
        modelStatusPill.className = "status-pill status-ready";
        const oodBadge = data.has_ood_centroids ? "Filter 3 Lapis Aktif" : "Model Aktif";
        modelStatusPill.textContent = `${oodBadge} (${data.engine})`;
        setupGuideBanner.hidden = true;
      } else if (data.status === "loading") {
        serverReady = false;
        modelStatusPill.className = "status-pill status-loading";
        modelStatusPill.textContent = "Menyiapkan TensorFlow...";
        setTimeout(() => checkHealth(false), 1800);
      } else if (data.status === "waiting_for_model") {
        serverReady = false;
        modelStatusPill.className = "status-pill status-waiting";
        modelStatusPill.textContent = "Menunggu berkas model Colab";
        setupGuideBanner.hidden = false;
      } else {
        serverReady = false;
        modelStatusPill.className = "status-pill status-error";
        modelStatusPill.textContent = "Gagal memuat model";
        setupGuideBanner.hidden = false;
      }
    } catch (err) {
      serverReady = false;
      modelStatusPill.className = "status-pill status-error";
      modelStatusPill.textContent = "Server lokal terputus";
    }
  }

  btnReloadModel.addEventListener("click", () => checkHealth(true));

  // Sensitivity switcher
  segButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      segButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentSensitivity = btn.dataset.sensitivity || "balanced";
      if (lastAnalyzedDataUrl && serverReady && !isPredicting) {
        runPrediction(lastAnalyzedDataUrl);
      }
    });
  });

  // Tab switching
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

  // File Upload & Clipboard Handling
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
    } catch (_) {
      // Ignore device enumeration errors prior to permission
    }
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
      if (mediaStream && !cameraVideo.hidden && !isPredicting && serverReady) {
        captureAndPredictCamera();
      }
    }, 1200);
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

  // Core Prediction & Rendering
  async function runPrediction(imageDataUrl) {
    if (isPredicting) return;
    isPredicting = true;
    lastAnalyzedDataUrl = imageDataUrl;
    showError("");

    const origBtnText = btnAnalyzeUpload.querySelector("span").textContent;
    btnAnalyzeUpload.querySelector("span").textContent = "Memeriksa objek...";
    btnAnalyzeUpload.disabled = true;

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: imageDataUrl,
          sensitivity: currentSensitivity,
        }),
      });
      const res = await resp.json();

      if (!resp.ok) {
        showError(res.error || "Gagal menjalankan prediksi pada server.");
        if (resp.status === 503) {
          checkHealth(false);
        }
        return;
      }
      renderResult(res);
    } catch (err) {
      showError(`Gagal terhubung ke server inferensi: ${err.message || err}`);
    } finally {
      isPredicting = false;
      btnAnalyzeUpload.querySelector("span").textContent = origBtnText;
      if (currentUploadDataUrl) btnAnalyzeUpload.disabled = false;
    }
  }

  function renderResult(res) {
    resultIdleState.hidden = true;
    resultActiveWrap.hidden = false;

    telemetryLatency.textContent = `${res.latency_ms} ms | ${res.image_resolution || ""}`;

    // Highlight matching chip in bottom 14-class strip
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

    // Render 3-Layer OOD Ledger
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

    // Render Top-5 Bars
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

  // Initial health poll
  checkHealth(false);
})();
