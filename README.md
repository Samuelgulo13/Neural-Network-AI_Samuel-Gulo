# Sistem AI Klasifikasi 14 Komponen Komputer & Deteksi Objek Asing (OOD)

Sistem *Computer Vision* berbasis **TensorFlow / Keras 3 (`EfficientNetV2B0`)** dan **LiteRT WebAssembly (`XNNPACK WASM`)** untuk mengidentifikasi **14 kategori komponen dan periferal komputer** melalui unggahan foto maupun kamera langsung (*webcam*), dilengkapi sistem pertahanan **3 Lapis Penolak Objek Asing (*Out-of-Distribution / Bukan Komponen Komputer*)**.

- **Demo Publik (Cloudflare Workers — Aktif 24/7)**: https://pc-parts-ai.samuelfgulo.workers.dev

---

## Fitur Utama

1. **Klasifikasi 14 Komponen & Periferal Komputer**
   Mendeteksi `cables`, `case`, `cpu`, `gpu`, `hdd`, `headset`, `keyboard`, `microphone`, `monitor`, `motherboard`, `mouse`, `ram`, `speakers`, dan `webcam` yang dilatih dari **3.279 citra terkurasi**.
2. **Fine-Tuning Dua Tahap (`EfficientNetV2B0`)**
   - **Fase A (Head Warmup — 15 Epoch)**: Membekukan tulang punggung jaringan untuk menstabilkan lapisan `feature_embedding` (256 dimensi) dan `class_probs`.
   - **Fase B (Deep Fine-Tuning — hingga 50 Epoch)**: Membuka 90 lapisan konvolusi teratas secara selektif (dengan `BatchNormalization` tetap dikunci), dipadukan dengan `class_weight` berimbang, `label_smoothing=0.05`, serta augmentasi pencahayaan/kontras/jarak kamera nyata di dalam pipeline `tf.data`.
3. **Pagar Penolak "Bukan Komponen Komputer" 3 Lapis (*3-Layer OOD Guard*)**
   - **Lapis 1 — Detektor Kelas Penolak (`bukan_komponen`)**: Dilatih mengenali ratusan variasi objek umum non-elektronik (manusia/wajah, perabot ruangan, botol/gelas, makanan, hewan, pemandangan, kendaraan) serta tekstur dinding dan meja kosong.
   - **Lapis 2 — Kemiripan Vektor Fitur L2 (*Cosine Similarity*)**: Mengukur kesamaan kosinus antara vektor `feature_embedding` citra uji dan *centroid* fitur masing-masing kelas komponen PC pada `ood_calibration.json`.
   - **Lapis 3 — Ambang Keyakinan & Entropi Distribusi**: Menolak citra yang memiliki tingkat keyakinan di bawah batas minimum atau *normalized Shannon entropy* yang terlalu merata, dilengkapi 3 mode sensitivitas (**Ketat / Seimbang / Longgar**) di antarmuka web.
4. **Inferensi Mandiri di Cloudflare Edge (`LiteRT.js WebAssembly`)**
   Berjalan langsung di peramban laptop maupun kamera belakang *smartphone* melalui HTTPS tanpa bergantung pada server Python lokal.

---

## Ringkasan Evaluasi Model

- **Akurasi Penolakan Objek Asing (`bukan_komponen`)**: **Recall 100,00%** | **Precision 98,78%** | **F1-Score 99,39%**
- **Akurasi Validasi Keseluruhan (15 Kelas)**: **80,05%** (737 sampel validasi terstratifikasi 80:20)

### Visualisasi Hasil Pelatihan & Kalibrasi Fitur

![Kurva Konvergensi Pelatihan](models/training_history_curves.png)

![Pemisahan Ruang Fitur L2 Komponen PC vs Objek Asing](models/ood_rejection_preview.png)

![Confusion Matrix 15 Kelas](models/confusion_matrix.png)

---

## Struktur Repositori

```text
.
├── Training_Klasifikasi_PC_Parts_Colab.ipynb   # Notebook pelatihan lengkap untuk Google Colab (T4 GPU)
├── PC_Parts.zip                                # Arsip dataset 14 kategori (3.279 citra bernama berurutan)
├── cloudflare/                                 # Aplikasi produksi Cloudflare Workers + LiteRT WebAssembly
│   ├── wrangler.jsonc                          # Konfigurasi Cloudflare Workers & Static Assets
│   ├── src/worker.js                           # Entrypoint Cloudflare Worker + Observability Logs/Traces
│   └── public/                                 # Antarmuka Web & model TFLite dual-output statis
├── models/                                     # Artefak hasil pelatihan (.keras, .tflite, kalibrasi OOD, laporan)
├── server.py                                   # Alternatif server HTTP lokal berbasis Python
├── ood_engine.py                               # Mesin evaluasi 3 lapis OOD & pemuat dual-output Python
├── index.html / style.css / script.js          # Antarmuka meja uji lokal
├── scripts/                                    # Skrip penamaan dataset berurutan & pembangkit notebook
└── tests/                                      # Pengujian otomatis integritas dataset, notebook, dan mesin OOD
```

---

## Cara Menjalankan

### 1. Melalui Akses Online Cloudflare (Rekomendasi)
Langsung buka https://pc-parts-ai.samuelfgulo.workers.dev melalui browser di komputer atau *smartphone* Anda.

### 2. Menjalankan Server Python Lokal (Opsional)
```bash
python server.py
```
Kemudian buka `http://localhost:8000` di peramban (atau klik dua kali `JALANKAN_WEB.bat` pada Windows).

### 3. Melatih Ulang di Google Colab
1. Unggah `PC_Parts.zip` ke Google Drive (`MyDrive`).
2. Buka `Training_Klasifikasi_PC_Parts_Colab.ipynb` di Google Colab dengan akselerator **T4 GPU**, lalu jalankan seluruh sel dari Tahap 1 hingga Tahap 11.
