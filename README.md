# Sistem AI Klasifikasi 14 Komponen Komputer & Pembatas Objek Asing (Custom CNN `.keras` + Python Streamlit OOP)

Sistem *Computer Vision* berbasis **Python**, **TensorFlow / Keras 3 (`.keras`)**, dan **Streamlit** dengan arsitektur **100% Pelatihan Mandiri Dari Nol (*Custom Residual-Attention CNN / Tanpa Transfer Learning*)** untuk mengidentifikasi **14 kategori komponen dan periferal komputer** serta menolak objek asing melalui **1 folder pembatas fisik (`bukan_komponen`)** dan **Pagar Verifikasi 3 Lapis (*3-Layer OOD Guard*)**.

Seluruh kode aplikasi web Python dibagi secara rapi menggunakan **Pemrograman Berorientasi Objek (*OOP*) ke dalam 9 kelas terpisah** agar terstruktur, mudah dipelihara, dan mudah didokumentasikan pada laporan akademik.

---

## 1. Struktur Folder Proyek yang Telah Dirapikan

```text
PC Parts AI/
├── Dataset Komponen Komputer/                # Dataset utama 15 folder (3.579 foto RGB 256x256 berurutan)
├── Dataset_Komponen_Komputer.zip             # Arsip ZIP 15 folder (40,25 MB) siap pakai untuk Google Colab
├── Training_Klasifikasi_PC_Parts_Colab.ipynb # Notebook pelatihan Custom Res-SE CNN di GPU Google Colab
├── models/                                   # Lokasi penyimpanan pc_parts_model.keras & JSON kalibrasi
├── app.py                                    # Entrypoint utama web Streamlit (class PCPartsDiagnosticApp)
├── src/                                      # Paket modular OOP Python (inti AI & antarmuka)
│   ├── config.py                             # class AppConfig
│   ├── image_processor.py                    # class ImageProcessor
│   ├── ood_guard.py                          # class OODSecurityGuard
│   ├── model_manager.py                      # class KerasModelManager
│   └── ui/
│       ├── theme_styler.py                   # class WorkbenchThemeStyler
│       ├── header_panel.py                   # class HeaderPanel
│       ├── input_panel.py                    # class OpticalInputPanel
│       └── result_panel.py                   # class DiagnosticResultPanel
├── tests/                                    # Unit test otomatis dataset, notebook, kelas OOP, & Streamlit
├── Dokumen_Laporan/                          # Arsip berkas laporan UAS (.docx) dan tangkapan layar
├── JALANKAN_STREAMLIT.bat                    # Pintasan Windows menjalankan aplikasi web Streamlit
├── requirements.txt                          # Daftar pustaka Python (streamlit, tensorflow, pillow, numpy)
└── README.md                                 # Dokumentasi arsitektur, kelas OOP, dan panduan penggunaan
```

---

## 2. Rincian Dataset 15 Folder (`3.579` Citra Valid `256x256` RGB)

Seluruh citra berada di dalam `Dataset Komponen Komputer/` dan telah dinamai secara berurutan:

| No | Nama Folder Kelas | Rentang Nama Berkas | Jumlah Citra | Peran Kategori |
|---:|---|---|---:|---|
| 1 | `cables` | `cables_001.jpg` – `cables_298.jpg` | 298 | Komponen / Periferal PC |
| 2 | `case` | `case_001.jpg` – `case_282.jpg` | 282 | Komponen / Periferal PC |
| 3 | `cpu` | `cpu_001.jpg` – `cpu_142.jpg` | 142 | Komponen / Periferal PC |
| 4 | `gpu` | `gpu_001.jpg` – `gpu_156.jpg` | 156 | Komponen / Periferal PC |
| 5 | `hdd` | `hdd_001.jpg` – `hdd_262.jpg` | 262 | Komponen / Periferal PC |
| 6 | `headset` | `headset_001.jpg` – `headset_264.jpg` | 264 | Komponen / Periferal PC |
| 7 | `keyboard` | `keyboard_001.jpg` – `keyboard_268.jpg` | 268 | Komponen / Periferal PC |
| 8 | `microphone` | `microphone_001.jpg` – `microphone_214.jpg` | 214 | Komponen / Periferal PC |
| 9 | `monitor` | `monitor_001.jpg` – `monitor_256.jpg` | 256 | Komponen / Periferal PC |
| 10 | `motherboard` | `motherboard_001.jpg` – `motherboard_241.jpg` | 241 | Komponen / Periferal PC |
| 11 | `mouse` | `mouse_001.jpg` – `mouse_210.jpg` | 210 | Komponen / Periferal PC |
| 12 | `ram` | `ram_001.jpg` – `ram_226.jpg` | 226 | Komponen / Periferal PC |
| 13 | `speakers` | `speakers_001.jpg` – `speakers_296.jpg` | 296 | Komponen / Periferal PC |
| 14 | `webcam` | `webcam_001.jpg` – `webcam_164.jpg` | 164 | Komponen / Periferal PC |
| 15 | `bukan_komponen` | `bukan_komponen_001.jpg` – `bukan_komponen_300.jpg` | 300 | **Pembatas Objek Non-Komputer (OOD)** |
| | **TOTAL** | | **3.579** | |

---

## 3. Dokumentasi Arsitektur Modular OOP (9 Kelas Python)

Setiap berkas Python hanya memuat **1 kelas fokus** (*50–222 baris per berkas*) untuk memudahkan penjelasan pada laporan:

| No | Nama Kelas (`class`) | Lokasi Berkas | Tanggung Jawab Utama | Metode Penting |
|---:|---|---|---|---|
| 1 | `PCPartsDiagnosticApp` | `app.py` | Kelas pengarah utama (*orchestrator*) siklus eksekusi halaman Streamlit dan cache model. | `run()`, `get_cached_model_manager()` |
| 2 | `AppConfig` | `src/config.py` | Menyimpan konfigurasi dimensi input (`192x192`), daftar 14 komponen, kelas `bukan_komponen`, serta kamus deskripsi komponen. | `get_model_search_directories()` |
| 3 | `ImageProcessor` | `src/image_processor.py` | Membaca byte gambar unggahan/kamera, memperbaiki rotasi EXIF, mengonversi RGBA ke RGB, dan membentuk tensor `float32` `(1, H, W, 3)`. | `decode_to_pil()`, `prepare_tensor()`, `set_target_size()` |
| 4 | `OODSecurityGuard` | `src/ood_guard.py` | Mengevaluasi 3 lapis pertahanan *Out-of-Distribution* (skor `bukan_komponen`, *cosine similarity* L2, keyakinan & entropi Shannon). | `evaluate()` |
| 5 | `KerasModelManager` | `src/model_manager.py` | Memuat model resmi `pc_parts_model.keras`, menolak model *Transfer Learning* lama, mengekstrak `feature_embedding`, dan menjalankan inferensi. | `load_model()`, `predict_from_bytes()`, `get_status_info()` |
| 6 | `WorkbenchThemeStyler` | `src/ui/theme_styler.py` | Mengatur konfigurasi halaman lebar Streamlit, menyuntikkan CSS meja uji diagnostik, dan menyediakan ikon vektor SVG murni. | `apply_page_config_and_css()`, `clean_html()` |
| 7 | `HeaderPanel` | `src/ui/header_panel.py` | Merender bilah kepala atas, indikator status model `.keras`, kontrol sensitivitas (`Ketat`/`Seimbang`/`Longgar`), dan tombol muat ulang. | `render()` |
| 8 | `OpticalInputPanel` | `src/ui/input_panel.py` | Merender kolom kiri berisi tab **Unggah foto** dan **Kamera langsung** beserta pratinjau citra uji. | `render()` |
| 9 | `DiagnosticResultPanel` | `src/ui/result_panel.py` | Merender kolom kanan hasil identifikasi (kartu hijau valid vs merah ditolak, 4 kotak metrik, audit 3 lapis OOD, bar Top-5) dan katalog 14 kelas. | `render_decision_column()`, `render_catalog_footer()` |

### Diagram Relasi Kelas (Mermaid)

```mermaid
classDiagram
    class PCPartsDiagnosticApp {
        +AppConfig config
        +HeaderPanel header_panel
        +DiagnosticResultPanel result_panel
        +run()
    }
    class AppConfig {
        +int DEFAULT_IMG_SIZE
        +List PC_PART_CLASSES
        +str NEGATIVE_CLASS
        +get_model_search_directories()
    }
    class KerasModelManager {
        +ImageProcessor processor
        +OODSecurityGuard ood_guard
        +load_model()
        +predict_from_bytes()
        +get_status_info()
    }
    class ImageProcessor {
        +int target_size
        +decode_to_pil()
        +prepare_tensor()
    }
    class OODSecurityGuard {
        +Dict SENSITIVITY_PROFILES
        +evaluate()
    }
    class WorkbenchThemeStyler {
        +apply_page_config_and_css()
        +clean_html()
    }
    class HeaderPanel {
        +render()
    }
    class OpticalInputPanel {
        +render()
    }
    class DiagnosticResultPanel {
        +render_decision_column()
        +render_catalog_footer()
    }

    PCPartsDiagnosticApp --> AppConfig
    PCPartsDiagnosticApp --> KerasModelManager
    PCPartsDiagnosticApp --> WorkbenchThemeStyler
    PCPartsDiagnosticApp --> HeaderPanel
    PCPartsDiagnosticApp --> OpticalInputPanel
    PCPartsDiagnosticApp --> DiagnosticResultPanel
    KerasModelManager --> AppConfig
    KerasModelManager --> ImageProcessor
    KerasModelManager --> OODSecurityGuard
    OpticalInputPanel --> ImageProcessor
```

---

## 4. Visualisasi Hasil Pelatihan Custom Res-SE CNN (120 Epoch, Tanpa Transfer Learning)

- **Arsitektur Model**: `Custom_Res_SE_CNN_From_Scratch` (102 lapisan, `5.262.479` parameter, ukuran berkas `20,41 MB` dalam format resmi `pc_parts_model.keras`).
- **Pembagian Dataset**: Stratified Split 80:20 (`2.863` citra latih / `716` citra validasi pada 15 kelas).

### Kurva Konvergensi Akurasi & Loss (120 Epoch)
![Kurva Konvergensi Pelatihan Custom Res-SE CNN](models/training_history_curves.png)

### Pemisahan Ruang Fitur L2 (Komponen PC vs `bukan_komponen`)
![Pemisahan Ruang Fitur L2](models/ood_rejection_preview.png)

### Confusion Matrix 15 Kelas
![Confusion Matrix Evaluasi 15 Kelas](models/confusion_matrix.png)

---

## 5. Panduan Langkah demi Langkah Pelatihan & Deployment Web

### Tahap 1 — Melatih Model Custom Res-SE CNN di GPU Google Colab
1. Pastikan berkas `Dataset_Komponen_Komputer.zip` dan `Training_Klasifikasi_PC_Parts_Colab.ipynb` sudah berada di **My Drive** Google Drive Anda.
2. Buka `Training_Klasifikasi_PC_Parts_Colab.ipynb` menggunakan **Google Colaboratory**.
3. Pilih menu **Runtime -> Change runtime type -> T4 GPU**, lalu klik **Save**.
4. Klik **Runtime -> Run all** untuk menjalankan **Tahap 1 s.d. Tahap 10** (pelatihan dari nol hingga 120 epoch tanpa Transfer Learning).
5. Setelah selesai, hasil pelatihan tersimpan otomatis di `MyDrive/Output_AI_PC_Parts/`:
   - `pc_parts_model.keras` (model utama format resmi Keras v3)
   - `class_labels.json` (daftar 15 kelas & metadata)
   - `ood_calibration.json` (centroid vektor fitur L2 256-dimensi & ambang kosinus)

### Tahap 2 — Menjalankan Aplikasi Web Python Streamlit secara Lokal
1. Pastikan `pc_parts_model.keras`, `class_labels.json`, dan `ood_calibration.json` berada di folder `models/`.
2. Klik dua kali `JALANKAN_STREAMLIT.bat` (atau jalankan `streamlit run app.py` melalui terminal).
3. Buka `http://localhost:8501` di browser untuk menguji unggahan foto maupun tangkapan kamera langsung.

### Tahap 3 — Deploy Online Gratis ke Streamlit Community Cloud
1. Buka https://share.streamlit.io dan masuk menggunakan akun GitHub `Samuelgulo13`.
2. Klik **Create app** -> pilih repositori **`Samuelgulo13/Neural-Network-AI_Samuel-Gulo`**, branch **`main`**, dan Main file path **`app.py`**.
3. Klik **Deploy** untuk mendapatkan tautan web publik `.streamlit.app` yang aktif 24/7.
