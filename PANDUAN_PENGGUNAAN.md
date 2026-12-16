# Panduan Pelatihan Google Colab dan Pengujian Web Lokal — AI Klasifikasi 14 Komponen Komputer

Dokumen ini menjelaskan langkah berurutan mulai dari pengunggahan dataset yang telah dirapikan, pelatihan AI di Google Colab, hingga pengujian kamera dan unggah gambar di aplikasi web lokal.

---

## 1. Status Dataset yang Telah Dirapikan

- Folder dataset asli di `d:\PC Parts` tetap dijaga murni hanya berisi **14 folder komponen** dengan total **3.279 berkas `.jpg`** yang telah dinamai secara berurutan:
  - `cables` (`cables_001.jpg` s.d. `cables_298.jpg`)
  - `case` (`case_001.jpg` s.d. `case_282.jpg`)
  - `cpu` (`cpu_001.jpg` s.d. `cpu_142.jpg`)
  - `gpu` (`gpu_001.jpg` s.d. `gpu_156.jpg`)
  - `hdd` (`hdd_001.jpg` s.d. `hdd_262.jpg`)
  - `headset` (`headset_001.jpg` s.d. `headset_264.jpg`)
  - `keyboard` (`keyboard_001.jpg` s.d. `keyboard_268.jpg`)
  - `microphone` (`microphone_001.jpg` s.d. `microphone_214.jpg`)
  - `monitor` (`monitor_001.jpg` s.d. `monitor_256.jpg`)
  - `motherboard` (`motherboard_001.jpg` s.d. `motherboard_241.jpg`)
  - `mouse` (`mouse_001.jpg` s.d. `mouse_210.jpg`)
  - `ram` (`ram_001.jpg` s.d. `ram_226.jpg`)
  - `speakers` (`speakers_001.jpg` s.d. `speakers_296.jpg`)
  - `webcam` (`webcam_001.jpg` s.d. `webcam_164.jpg`)
- Untuk memudahkan Anda, arsip ZIP siap unggah telah dibuatkan di:
  - `d:\PC Parts AI\PC_Parts.zip` (ukuran ~33,9 MB).

---

## 2. Langkah Pelatihan di Google Colab

1. Hapus folder `PC Parts` lama di Google Drive Anda sesuai rencana, lalu unggah berkas `d:\PC Parts AI\PC_Parts.zip` ke root **My Drive** Google Drive Anda (atau Anda dapat men-zip sendiri folder `d:\PC Parts` menjadi `PC Parts.zip`).
2. Buka berkas notebook `Training_Klasifikasi_PC_Parts_Colab.ipynb` di Google Colab:
   - Salinan lokal: `d:\PC Parts AI\Training_Klasifikasi_PC_Parts_Colab.ipynb`
   - Salinan otomatis di Google Drive Anda: `G:\My Drive\Training_Klasifikasi_PC_Parts_Colab.ipynb`
3. Di menu Google Colab, pastikan memilih **Runtime -> Change runtime type -> T4 GPU**.
4. Klik **Runtime -> Run all** untuk menjalankan Tahap 1 sampai Tahap 11.
5. Setelah Tahap 11 selesai, seluruh hasil pelatihan otomatis tersimpan di Google Drive Anda pada folder:
   `MyDrive/Output_AI_PC_Parts/`

---

## 3. Langkah Menjalankan Aplikasi Web Pengujian Lokal

1. Ambil 4 berkas hasil pelatihan dari `MyDrive/Output_AI_PC_Parts/`:
   - `pc_parts_model.tflite` (dan/atau `pc_parts_model.keras`)
   - `class_labels.json`
   - `ood_calibration.json`
2. Letakkan berkas tersebut ke dalam folder:
   `d:\PC Parts AI\models\`
   *(Catatan: Jika aplikasi Google Drive Desktop `G:\My Drive` aktif di laptop Anda, `server.py` juga mampu mendeteksi otomatis berkas langsung dari `G:\My Drive\Output_AI_PC_Parts`!)*.
3. Klik dua kali berkas `d:\PC Parts AI\JALANKAN_WEB.bat` (atau jalankan `python server.py` di terminal pada folder `d:\PC Parts AI`).
4. Browser akan membuka `http://localhost:8000`:
   - Gunakan tab **Unggah foto** (seret gambar, pilih berkas, atau tekan `Ctrl + V`) untuk menguji foto baru dari luar dataset.
   - Gunakan tab **Kamera langsung** (bisa mengaktifkan centang **Deteksi otomatis tiap 1,2 detik**) untuk mengarahkan benda asli di depan kamera.
   - Apabila kamera menyorot wajah, tangan, dinding kamar, botol minum, atau objek non-komputer, sistem 3 lapis akan menolaknya dan menampilkan status merah tegas **Bukan Komponen Komputer**.
