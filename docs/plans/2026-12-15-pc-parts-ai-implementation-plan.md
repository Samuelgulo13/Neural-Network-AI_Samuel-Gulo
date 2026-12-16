# Sistem AI Klasifikasi 14 Komponen Komputer & Deteksi Objek Asing — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merapikan penamaan berurutan 3.279 foto dataset di `d:\PC Parts` + menyiapkan arsip ZIP siap unggah, membangun notebook pelatihan Google Colab (`EfficientNetV2B0` + penolak objek asing 3 lapis), serta membangun aplikasi web pengujian lokal dengan fitur unggah gambar, kamera langsung, dan deteksi tegas **"Bukan Komponen Komputer"**.

**Architecture:** Dataset lokal `d:\PC Parts` dijaga murni berisi 14 folder kelas dengan nama berurutan `<kategori>_001.jpg`..`<kategori>_NNN.jpg`. Di Google Colab, model `EfficientNetV2B0` dilatih dua tahap (warmup + fine-tuning) pada 14 kelas komponen PC + kelas ke-15 `bukan_komponen`, dengan augmentasi di pipeline `tf.data` agar grafik model murni deterministik saat diekspor ke `.keras` dan `.tflite` dual-output (`feature_embedding` 256-dim + `class_probs` 15-dim) beserta `ood_calibration.json`. Di komputer lokal (`d:\PC Parts AI`), `server.py` memuat model secara asinkron dan mengevaluasi 3 lapis pertahanan OOD sebelum menyajikan hasil ke antarmuka web (`index.html`, `style.css`, `script.js`).

**Tech Stack:** Python 3.12–3.14, TensorFlow 2.16+ / Keras 3, TensorFlow Lite, NumPy, Pillow, Scikit-Learn, HTML5 / CSS3 / Vanilla JS (`MediaDevices.getUserMedia`, Fetch API, SVG icons).

**Spec:** `C:\Users\Lenovo\.gemini\antigravity\brain\dc6bd4d2-3ca3-4056-bf40-7fb58b93e718\desain_sistem_ai_pc_parts.md`

## Global Constraints

- Folder `d:\PC Parts` WAJIB tetap murni hanya berisi 14 subfolder gambar (`cables`, `case`, `cpu`, `gpu`, `hdd`, `headset`, `keyboard`, `microphone`, `monitor`, `motherboard`, `mouse`, `ram`, `speakers`, `webcam`) dengan total tepat 3.279 berkas `.jpg`.
- Seluruh berkas kode, notebook, arsip ZIP bantu, dan pengujian ditempatkan di `d:\PC Parts AI`.
- DILARANG menggunakan karakter emoji atau stiker di seluruh notebook, kode Python, HTML, CSS, JS, dan dokumentasi (`no-stickers` policy).
- Format penyimpanan model utama menggunakan `.keras` (Keras 3 native) dan `.tflite` dual-output (`[feature_embedding, class_probs]`), menghindari kegagalan pickle `.h5` pada Python 3.13+.
- Rentang piksel input model wajib konsisten `float32` `[0.0, 255.0]` berukuran `224 x 224 x 3` antara Google Colab dan `server.py`.

## Review Focus

1. **Tabrakan nama saat penamaan ulang di tempat (`10.jpg` vs urutan baru)**: Harus memakai *two-phase atomic rename* (`__tmp_rename_XXXX.jpg` -> `<kategori>_XXX.jpg`) dengan *natural numeric sort* dan verifikasi jumlah berkas sebelum/sesudah per kelas.
2. **Gambar kamera/unggah berformat RGBA (PNG transparan), Grayscale, CMYK, WebP, atau berorientasi EXIF miring**: `server.py` wajib menjalankan `ImageOps.exif_transpose(img).convert("RGB")` dan menolak berkas korup/kosong dengan HTTP 400 JSON yang rapi.
3. **Permutasi urutan tensor output pada TFLite (`embedding` vs `probs`)**: `server.py` wajib mengidentifikasi tensor `embedding` (`shape[-1] == 256`) dan `probs` (`shape[-1] == num_classes`) berdasarkan dimensi bentuknya, bukan mengasumsikan indeks `0` atau `1`.
4. **Kondisi sebelum pengguna mengunduh model hasil latihan Colab ke folder lokal**: `server.py` tidak boleh crash saat dijalankan sebelum berkas model ada; harus masuk ke status `waiting_for_model` dengan panduan jelas di UI web dan endpoint `POST /api/reload` untuk memuat model seketika tanpa restart server.
5. **Objek polos / tembok / wajah manusia / benda acak di kamera**: Kombinasi kelas `bukan_komponen` (Cek 1), *cosine similarity* terhadap *centroid* L2 kelas komponen (Cek 2), dan ambang *confidence* + *normalized Shannon entropy* (Cek 3) wajib mengembalikan `"is_pc_part": false` dengan alasan penolakan yang spesifik.

---

### Task 1: Penamaan Ulang Berurutan 3.279 Foto di `d:\PC Parts` dan Pembuatan Arsip ZIP Siap Unggah

**Files:**
- Create: `d:\PC Parts AI\scripts\rename_and_pack_dataset.py`
- Create: `d:\PC Parts AI\tests\test_dataset_integrity.py`
- Modify (in-place file renames only): `d:\PC Parts\<14_folders>\*.jpg`
- Produce archive: `d:\PC Parts AI\PC_Parts.zip`

**Interfaces:**
- Produces:
  - 14 folder di `d:\PC Parts\<cat>\<cat>_001.jpg` .. `<cat>_<N:03d>.jpg` (total 3.279 berkas).
  - Arsip `d:\PC Parts AI\PC_Parts.zip` berisi struktur `PC Parts/<cat>/<cat>_001.jpg` yang siap diunggah pengguna ke Google Drive.

- [ ] **Step 1: Tulis pengujian integritas dataset di `d:\PC Parts AI\tests\test_dataset_integrity.py`**
  Memverifikasi ke-14 nama kelas, jumlah persis tiap kelas (`cables`: 298, `case`: 282, `cpu`: 142, `gpu`: 156, `hdd`: 262, `headset`: 264, `keyboard`: 268, `microphone`: 214, `monitor`: 256, `motherboard`: 241, `mouse`: 210, `ram`: 226, `speakers`: 296, `webcam`: 164), pola nama persis `^<cat>_\d{3}\.jpg$` tanpa nomor terlewat dari `001`..`N`, 0 berkas/folder ekstra di `d:\PC Parts`, header JPEG valid, dan kesesuaian isi `d:\PC Parts AI\PC_Parts.zip`.
- [ ] **Step 2: Jalankan pengujian sebelum rename untuk memastikan status awal gagal pada aturan penamaan**
- [ ] **Step 3: Implementasikan dan jalankan `rename_and_pack_dataset.py` (Two-Phase Atomic Rename + pembuatan `PC_Parts.zip`)**
- [ ] **Step 4: Jalankan `test_dataset_integrity.py` dan pastikan seluruh pemeriksaan LULUS 100%**

---

### Task 2: Pembuatan Notebook Pelatihan Google Colab (`Training_Klasifikasi_PC_Parts_Colab.ipynb`)

**Files:**
- Create: `d:\PC Parts AI\scripts\build_colab_notebook.py`
- Create: `d:\PC Parts AI\Training_Klasifikasi_PC_Parts_Colab.ipynb`
- Copy to Drive (kemudahan akses): `G:\My Drive\Training_Klasifikasi_PC_Parts_Colab.ipynb`
- Create: `d:\PC Parts AI\tests\test_notebook_validity.py`

**Interfaces:**
- Produces notebook yang saat dijalankan di Google Colab menghasilkan artefak di `/content/drive/MyDrive/Output_AI_PC_Parts/`:
  - `pc_parts_model.keras` (Keras 3 model dengan layer bernama `"feature_embedding"` berdimensi 256 dan `"class_probs"` berdimensi 15)
  - `pc_parts_model.tflite` (TFLite dual-output: `[embedding (1,256), probs (1,15)]`)
  - `class_labels.json` (`{"classes": [...15 sorted names...], "pc_part_classes": [...14 names...], "negative_class": "bukan_komponen", "display_names": {...}, "img_size": 224}`)
  - `ood_calibration.json` (`{"embedding_dim": 256, "negative_class": "bukan_komponen", "max_negative_prob": 0.35, "default_min_confidence": 0.55, "default_max_entropy": 0.65, "centroids": {cat: [256 floats]}, "similarity_thresholds": {cat: float}}`)
  - `training_history_curves.png`, `confusion_matrix.png`, `classification_report.txt`, `ood_rejection_preview.png`.

- [ ] **Step 1: Tulis `test_notebook_validity.py`**
  Memverifikasi validitas skema `nbformat` v4, keberadaan ID unik di tiap sel, 0 karakter emoji di seluruh sel markdown & code, kompilasi sintaks `ast.parse` untuk seluruh sel kode Python, serta keberadaan kontrak nama berkas artefak (`pc_parts_model.keras`, `pc_parts_model.tflite`, `class_labels.json`, `ood_calibration.json`) dan nama layer (`feature_embedding`, `class_probs`).
- [ ] **Step 2: Implementasikan `build_colab_notebook.py` dan bangkitkan `Training_Klasifikasi_PC_Parts_Colab.ipynb`**
  Menyertakan 11 tahapan terstruktur dengan judul dan argumentasi metodologis mendalam (mount Drive + dukungan link Google Drive / pencarian otomatis `PC_Parts.zip`, ekstraksi ke SSD lokal Colab, pembangunan kelas ke-15 `bukan_komponen` otomatis dari objek non-elektronik `cifar100` + pola latar ruangan/dinding/meja polos, *stratified split* 80:20, pipeline `tf.data` + augmentasi dunia nyata, `EfficientNetV2B0` warmup 15 epoch + fine-tuning 50 epoch dengan `class_weight` & `label_smoothing=0.05`, evaluasi statistik 15 kelas, kalibrasi centroid L2 & uji simulasi penolakan OOD, serta ekspor lengkap ke Google Drive).
- [ ] **Step 3: Jalankan `test_notebook_validity.py` dan pastikan LULUS 100%**

---

### Task 3: Pembangunan Mesin Inferensi & Filter OOD 3 Lapis (`ood_engine.py` & `server.py`)

**Files:**
- Create: `d:\PC Parts AI\ood_engine.py`
- Create: `d:\PC Parts AI\server.py`
- Create: `d:\PC Parts AI\tests\test_ood_and_server.py`

**Interfaces:**
- `ood_engine.py` exposes:
  - `evaluate_ood_decision(probs: np.ndarray, embedding: np.ndarray | None, labels_meta: dict, calibration: dict, sensitivity: str = "balanced") -> dict`
  - `PCComponentInferenceService` managing async model loading (`models/` or project root), supporting both `.tflite` dual-output and `.keras` (`feature_embedding` + `class_probs`), plus `reload_models() -> dict`.
- `server.py` exposes HTTP endpoints on `http://127.0.0.1:8000` (`0.0.0.0:8000`):
  - `GET /`, `GET /index.html`, `GET /style.css`, `GET /script.js`
  - `GET /api/health` -> JSON status (`ready`, `loading`, `waiting_for_model`), engine type, model info, loaded classes, expected model folder path.
  - `POST /api/reload` -> triggers model re-scan & load without restarting Python process.
  - `POST /api/predict` -> accepts `{"image": "<dataURL or base64>", "sensitivity": "strict"|"balanced"|"relaxed"}` and returns structured JSON (`is_pc_part`, `verdict_title`, `verdict_reason`, `predicted_class`, `display_name`, `description`, `confidence`, `negative_prob`, `cosine_similarity`, `similarity_threshold`, `normalized_entropy`, `ood_checks`, `top_predictions`, `latency_ms`).

- [ ] **Step 1: Tulis `test_ood_and_server.py`**
  Menguji:
  1. Ketiga lapis penolakan OOD (Lapis 1: `bukan_komponen` dominan atau `>= threshold`; Lapis 2: `cosine_similarity < threshold` walaupun softmax satu kelas tinggi; Lapis 3: probabilitas rendah / entropi tinggi merata) serta kasus komponen PC valid yang lolos ketiga lapis.
  2. Mode sensitivitas `strict`, `balanced`, dan `relaxed`.
  3. Pembuatan model Keras 3 (`EfficientNetV2B0`-like functional graph dengan `feature_embedding` 256-dim & `class_probs` 15-dim) dan konversi `.tflite` nyata menggunakan TensorFlow lokal, lalu memuatnya ke `PCComponentInferenceService` dan memverifikasi HTTP `GET /api/health`, `POST /api/predict` (JPEG, PNG RGBA, gambar korup), serta `POST /api/reload`!
- [ ] **Step 2: Implementasikan `ood_engine.py` dan `server.py`**
- [ ] **Step 3: Jalankan `test_ood_and_server.py` dengan Python 3.14 lokal dan pastikan seluruh pengujian LULUS**

---

### Task 4: Pembangunan Antarmuka Web Pengujian (`index.html`, `style.css`, `script.js`) & Panduan Penggunaan

**Files:**
- Create: `d:\PC Parts AI\index.html`
- Create: `d:\PC Parts AI\style.css`
- Create: `d:\PC Parts AI\script.js`
- Create: `d:\PC Parts AI\JALANKAN_WEB.bat`
- Create: `d:\PC Parts AI\PANDUAN_PENGGUNAAN.md`

**Interfaces:**
- Consumes REST API from `server.py` (`/api/health`, `/api/predict`, `/api/reload`).

- [ ] **Step 1: Rancang sistem token visual perangkat keras presisi (Hardware Diagnostic Workbench)**
  Menggunakan estetika meja uji perangkat keras laboratorium (*Hardware Diagnostic Bench*): latar permukaan terang bersih (`#F6F8FA` & `#FFFFFF`), tinta utama tajam (`#111827`), aksen biru sinyal teknis (`#0F62FE`), indikator terverifikasi komponen hijau zamrud (`#059669`), indikator penolakan objek asing merah/amber tegas (`#DC2626` / `#FEF2F2`), tipografi `Plus Jakarta Sans` + `JetBrains Mono` untuk telemetri metrik, 100% ikon SVG vektor murni tanpa satu pun karakter emoji.
- [ ] **Step 2: Bangun `index.html`, `style.css`, dan `script.js`**
  Fitur lengkap:
  - Indikator status model langsung di bilah atas + tombol **Muat Ulang Model** (dan panduan langkah penempatan file `.keras` / `.tflite` + `.json` bila model Colab belum ditaruh di folder `models/`).
  - Tab/panel **Unggah Citra** (*Drag & Drop*, telusuri file, tempel langsung `Ctrl+V`) dan **Kamera Langsung** (pilih perangkat kamera, ambil foto sekali klik, serta mode **Pemindaian Otomatis / Live Scan** setiap 1,2 detik untuk menguji benda nyata di depan kamera secara *real-time*).
  - Pilihan tingkat ketetatan filter objek asing: **Ketat**, **Seimbang (Rekomendasi)**, **Longgar**.
  - Kartu hasil diagnostik yang membedakan secara kontras:
    - **Status Komponen PC Teridentifikasi**: Nama komponen, kategori teknis + fungsi komponennya pada PC, persentase keyakinan, kemiripan fitur kosinus, latensi (ms), status lolos 3 lapis filter OOD, dan grafik batang Top-5 kelas.
    - **Status Ditolak — Bukan Komponen Komputer**: Peringatan merah tegas **"Bukan Komponen Komputer"**, penjelasan lapis filter mana yang menolak objek tersebut, nilai kemiripan fitur & entropi, tanpa menampilkan tebakan komponen yang menyesatkan.
- [ ] **Step 3: Buat pintasan klik dua kali `JALANKAN_WEB.bat` dan `PANDUAN_PENGGUNAAN.md`**

---

### Task 5: Audit Menyeluruh End-to-End & Pengujian Browser Langsung

- [ ] **Step 1: Pemindaian anti-emoji di seluruh berkas proyek (`*.py`, `*.ipynb`, `*.html`, `*.css`, `*.js`, `*.md`)**
- [ ] **Step 2: Jalankan `server.py` dengan model uji fungsional sementara, verifikasi UI di browser menggunakan subagen `browser` (menguji tampilan desktop, interaksi unggah gambar, tampilan hasil komponen valid vs peringatan "Bukan Komponen Komputer", lalu bersihkan model uji sementara agar folder `models/` siap menerima model hasil Google Colab pengguna)**
