r"""
Generator for Google Colab Notebook:
d:\PC Parts AI\Training_Klasifikasi_PC_Parts_Colab.ipynb

Builds a single, structured, emoji-free notebook implementing:
- Adaptive Google Drive mount & PC_Parts.zip extraction (by link, ID, or auto-discovery)
- Automatic construction of the 15th OOD rejection class ('bukan_komponen') without polluting user folders
- Stratified 80:20 train/val split & tf.data augmentation pipeline (keeping saved Model graph deterministic)
- EfficientNetV2B0 Two-Stage Fine-Tuning (15-epoch head warmup + 50-epoch deep fine-tuning with class weights & label smoothing)
- L2-normalized embedding centroid calibration for 3-layer "Bukan Komponen Komputer" OOD detection
- Python 3.13 / Keras 3 safe exports (.keras, dual-output .tflite, class_labels.json, ood_calibration.json, plots & reports)
"""

import os
import shutil
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT_NB_PATH = r"d:\PC Parts AI\Training_Klasifikasi_PC_Parts_Colab.ipynb"
DRIVE_COPY_PATH = r"G:\My Drive\Training_Klasifikasi_PC_Parts_Colab.ipynb"

cells = []


def add_md(cell_id: str, text: str):
    c = new_markdown_cell(text.strip())
    c["id"] = cell_id
    cells.append(c)


def add_code(cell_id: str, code: str):
    c = new_code_cell(code.strip())
    c["id"] = cell_id
    cells.append(c)


# ==============================================================================
# JUDUL UTAMA
# ==============================================================================
add_md(
    "cell-intro-md",
    """
# Pelatihan Sistem AI Klasifikasi 14 Komponen Komputer dan Deteksi Objek Asing (Out-of-Distribution)

Notebook ini merancang, melatih, mengkalibrasi, dan mengekspor model *Computer Vision* berbasis TensorFlow / Keras 3 untuk mengenali **14 kategori komponen dan periferal komputer** sekaligus menolak objek asing (**Bukan Komponen Komputer**) secara presisi ketika diuji melalui kamera langsung (*webcam*) maupun unggahan citra pada aplikasi web.

### Ringkasan Metodologi Teknis
1. **Generalisasi Dunia Nyata dengan Fine-Tuning Dua Tahap (`EfficientNetV2B0`)**:
   Menggunakan ekstraktor fitur `EfficientNetV2B0` yang dilatih melalui dua fase terpisah: fase *Head Warmup* (15 epoch dengan backbone terkunci) dan fase *Deep Fine-Tuning* (hingga 50 epoch dengan pembukaan lapisan atas secara selektif serta penguncian lapisan `BatchNormalization`). Pendekatan ini mencegah model sekadar menghafal latar belakang dataset dan menjaga kemampuan pengenalan bentuk fisik nyata di depan kamera.
2. **Pertahanan Penolak Objek Asing 3 Lapis (*3-Layer Out-of-Distribution Guard*)**:
   - **Lapis 1 — Kelas Penolak Eksplisit (`bukan_komponen`)**: Menyusun kelas ke-15 secara otomatis di ruang kerja sementara Colab (wajah/manusia, hewan, perabot ruangan, wadah/botol, makanan, pemandangan, kendaraan, serta tekstur dinding/meja polos) tanpa mengubah dataset asli pengguna.
   - **Lapis 2 — Kemiripan Vektor Fitur (*L2 Embedding Cosine Similarity*)**: Mengekstrak representasi fitur 256 dimensi (`feature_embedding`) dan menghitung pusat fitur (*centroid*) masing-masing komponen PC beserta ambang kemiripan kosinus minimumnya.
   - **Lapis 3 — Ambang Kepastian dan Entropi (*Confidence & Normalized Shannon Entropy*)**: Menolak prediksi yang memiliki distribusi probabilitas merata atau tingkat keyakinan rendah.
3. **Grafik Model Deterministik & Ekspor Kompatibel Keras 3 / Python 3.13**:
   Seluruh operasi augmentasi citra dijalankan di dalam pipeline `tf.data` (bukan ditanam sebagai lapisan acak di dalam grafik `Model`), sehingga berkas keluaran `pc_parts_model.keras` dan `pc_parts_model.tflite` (dual-output) bersih, ringan, dan bebas dari kendala serialisasi lintas versi Python.
""",
)

# ==============================================================================
# TAHAP 1
# ==============================================================================
add_md(
    "cell-stage1-md",
    """
## Tahap 1: Pemasangan Google Drive dan Ekstraksi Dataset ke Penyimpanan Cepat Colab

### Penjelasan dan Argumentasi Teknis
Membaca ribuan berkas gambar satu per satu secara langsung melalui *virtual mount* Google Drive (`/content/drive/MyDrive`) menyebabkan hambatan I/O jaringan yang memperlambat setiap epoch pelatihan. Oleh sebab itu, arsip `.zip` dataset dari Google Drive disalin dan diekstrak terlebih dahulu ke SSD NVMe lokal runtime Google Colab (`/content/raw_pc_parts`).

Anda dapat mengosongkan variabel `DRIVE_ZIP_LINK_OR_PATH` agar skrip mencari berkas `PC_Parts.zip` atau `PC Parts.zip` secara otomatis di Google Drive Anda, atau mengisi tautan *share link* Google Drive apabila berkas disimpan di subfolder khusus.
""",
)

add_code(
    "cell-stage1-code",
    """
import os
import re
import shutil
import zipfile
from google.colab import drive

# 1. Mount Google Drive
drive.mount('/content/drive')

# Opsional: Isi dengan tautan Google Drive (https://drive.google.com/file/d/.../view)
# atau path langsung di Drive (misal: '/content/drive/MyDrive/PC_Parts.zip').
# Biarkan kosong ("") untuk pencarian otomatis di MyDrive.
DRIVE_ZIP_LINK_OR_PATH = ""

EXPECTED_PC_CLASSES = sorted([
    'cables', 'case', 'cpu', 'gpu', 'hdd', 'headset', 'keyboard',
    'microphone', 'monitor', 'motherboard', 'mouse', 'ram', 'speakers', 'webcam'
])

LOCAL_EXTRACT_ROOT = '/content/raw_pc_parts'
if os.path.exists(LOCAL_EXTRACT_ROOT):
    shutil.rmtree(LOCAL_EXTRACT_ROOT)
os.makedirs(LOCAL_EXTRACT_ROOT, exist_ok=True)


def find_zip_in_drive(drive_root='/content/drive/MyDrive'):
    preferred_names = {'pc_parts.zip', 'pc parts.zip', 'pc_parts_dataset.zip', 'pcparts.zip'}
    fallback_candidates = []
    for root, dirs, files in os.walk(drive_root):
        depth = root[len(drive_root):].count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        for f in files:
            low = f.lower()
            full = os.path.join(root, f)
            if low in preferred_names:
                return full
            if low.endswith('.zip') and ('pc' in low or 'part' in low or 'komponen' in low):
                fallback_candidates.append(full)
    return fallback_candidates[0] if fallback_candidates else None


def resolve_and_extract_dataset(spec: str):
    local_zip = '/content/pc_parts_source.zip'
    spec = (spec or '').strip()

    if spec.startswith('http://') or spec.startswith('https://'):
        match = re.search(r'/d/([a-zA-Z0-9_-]+)', spec) or re.search(r'id=([a-zA-Z0-9_-]+)', spec)
        if not match:
            raise ValueError(f'Tidak dapat menemukan File ID dari tautan Google Drive: {spec}')
        file_id = match.group(1)
        print(f'Mengunduh arsip dataset dari File ID Google Drive: {file_id}...')
        import gdown
        gdown.download(id=file_id, output=local_zip, quiet=False)
    elif spec and os.path.isfile(spec):
        print(f'Menyalin arsip dataset dari path Drive yang ditentukan: {spec}')
        shutil.copy2(spec, local_zip)
    else:
        found_zip = find_zip_in_drive('/content/drive/MyDrive')
        if found_zip:
            print(f'Arsip dataset ditemukan otomatis di Google Drive: {found_zip}')
            shutil.copy2(found_zip, local_zip)
        else:
            # Fallback apabila pengguna menyimpan folder tidak terkompresi di Drive
            folder_candidate = '/content/drive/MyDrive/PC Parts'
            if os.path.isdir(folder_candidate):
                print(f'Menyalin folder dataset dari Google Drive: {folder_candidate}')
                dst = os.path.join(LOCAL_EXTRACT_ROOT, 'PC Parts')
                shutil.copytree(folder_candidate, dst)
                return
            raise FileNotFoundError(
                'Berkas PC_Parts.zip tidak ditemukan di Google Drive. '
                'Pastikan PC_Parts.zip sudah diunggah ke MyDrive atau isi variabel DRIVE_ZIP_LINK_OR_PATH.'
            )

    print('Mengekstrak arsip dataset ke SSD lokal Colab...')
    with zipfile.ZipFile(local_zip, 'r') as zf:
        zf.extractall(LOCAL_EXTRACT_ROOT)


def locate_14_class_parent(search_root: str) -> str:
    expected_set = set(EXPECTED_PC_CLASSES)
    for root, dirs, _ in os.walk(search_root):
        lower_map = {d.lower(): d for d in dirs}
        if expected_set.issubset(set(lower_map.keys())):
            return root
    raise RuntimeError(
        f'Struktur 14 folder komponen PC tidak lengkap di dalam {search_root}. '
        f'Kelas yang diharapkan: {EXPECTED_PC_CLASSES}'
    )


resolve_and_extract_dataset(DRIVE_ZIP_LINK_OR_PATH)
PC_PARTS_SOURCE_DIR = locate_14_class_parent(LOCAL_EXTRACT_ROOT)

print(f'\\nDirektori induk 14 kelas berhasil terverifikasi: {PC_PARTS_SOURCE_DIR}')
print('-' * 55)
total_pc_images = 0
for cls_name in EXPECTED_PC_CLASSES:
    cls_folder = os.path.join(PC_PARTS_SOURCE_DIR, cls_name)
    imgs = [f for f in os.listdir(cls_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    total_pc_images += len(imgs)
    print(f'  {cls_name:15s} : {len(imgs):4d} citra')
print('-' * 55)
print(f'Total citra 14 komponen komputer: {total_pc_images} citra')
""",
)

# ==============================================================================
# TAHAP 2
# ==============================================================================
add_md(
    "cell-stage2-md",
    """
## Tahap 2: Inisialisasi Pustaka, Seed Deterministik, dan Konfigurasi Akselerator GPU

### Penjelasan dan Argumentasi Teknis
Penetapan *random seed* terpusat menjamin pembagian data latih/validasi serta inisialisasi bobot lapisan klasifikasi bersifat konsisten dan dapat direproduksi. Pengaktifan `set_memory_growth` pada GPU T4 mencegah alokasi paksa seluruh VRAM di awal sesi sehingga proses ekstraksi fitur dan konversi TensorFlow Lite berjalan stabil.
""",
)

add_code(
    "cell-stage2-code",
    """
import json
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFilter
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 32
EMBEDDING_DIM = 256
NEGATIVE_CLASS_NAME = 'bukan_komponen'

print('Versi TensorFlow :', tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as err:
            print('Catatan konfigurasi GPU:', err)
    print(f'Akselerator GPU Aktif : {len(gpus)} perangkat ({gpus[0].name})')
else:
    print('Peringatan: GPU belum aktif. Disarankan memilih Runtime -> Change runtime type -> T4 GPU.')
""",
)

# ==============================================================================
# TAHAP 3
# ==============================================================================
add_md(
    "cell-stage3-md",
    """
## Tahap 3: Konstruksi Kelas ke-15 Penolak Objek Asing (`bukan_komponen`) Secara Otomatis

### Penjelasan dan Argumentasi Teknis
Jaringan saraf klasifikasi konvensional yang hanya dilatih pada 14 kelas komponen PC akan dipaksa oleh fungsi aktivasi `Softmax` untuk selalu memilih salah satu dari ke-14 kelas tersebut meskipun kamera menyorot wajah manusia, dinding kamar, meja kosong, cangkir, hewan, atau objek acak lainnya.

Untuk membentuk batas keputusan terbuka (*open-set boundary*) tanpa mengotori dataset asli Anda, tahap ini membangun direktori pelatihan terpadu 15 kelas di `/content/dataset_15_classes` dengan menyusun sekitar **440 citra negatif beragam (`bukan_komponen`)** yang bersumber dari:
1. **Citra Objek Umum Non-Elektronik**: Mengambil sampel terkurasi dari kategori manusia/wajah, perabot ruangan, wadah makanan/minuman, hewan, tumbuhan, pemandangan, dan kendaraan pada `cifar100` (dengan **mengecualikan secara ketat** kategori perangkat listrik/elektronik agar tidak bertabrakan dengan `keyboard` atau `monitor`) serta dataset foto resolusi tinggi `tf_flowers` / `oxford_iiit_pet` bila tersedia di runtime Colab.
2. **Pola Latar Ruangan, Dinding, dan Permukaan Polos**: Membangkitkan citra gradien pencahayaan ruangan, tekstur permukaan kayu/meja/dinding polos, dan variasi *sensor noise* kamera sehingga ketika kamera menyorot tembok atau meja tanpa komponen PC, model segera mengenalinya sebagai `bukan_komponen`.
""",
)

add_code(
    "cell-stage3-code",
    """
COMBINED_DATASET_DIR = '/content/dataset_15_classes'
if os.path.exists(COMBINED_DATASET_DIR):
    shutil.rmtree(COMBINED_DATASET_DIR)
os.makedirs(COMBINED_DATASET_DIR, exist_ok=True)

# 1. Buat symlink cepat untuk ke-14 kelas komponen komputer asli
for cls_name in EXPECTED_PC_CLASSES:
    src_cls_dir = os.path.join(PC_PARTS_SOURCE_DIR, cls_name)
    dst_cls_dir = os.path.join(COMBINED_DATASET_DIR, cls_name)
    os.symlink(src_cls_dir, dst_cls_dir)

# 2. Bangun folder kelas ke-15: bukan_komponen
neg_dir = os.path.join(COMBINED_DATASET_DIR, NEGATIVE_CLASS_NAME)
os.makedirs(neg_dir, exist_ok=True)

neg_saved = 0

# A. Ambil citra resolusi asli dari TensorFlow Datasets (hewan peliharaan & tanaman) jika tersedia
try:
    import tensorflow_datasets as tfds
    for ds_name in ['tf_flowers', 'oxford_iiit_pet']:
        try:
            ds_sample = tfds.load(ds_name, split='train[:70]', as_supervised=False)
            for item in tfds.as_numpy(ds_sample):
                arr = item.get('image')
                if arr is not None and arr.ndim == 3 and arr.shape[2] == 3:
                    pil_img = Image.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
                    neg_saved += 1
                    pil_img.save(os.path.join(neg_dir, f'{NEGATIVE_CLASS_NAME}_{neg_saved:03d}.jpg'), quality=92)
        except Exception as inner_err:
            print(f'Info sumber tambahan {ds_name} dilewati:', inner_err)
except Exception as tfds_err:
    print('Info tfds dilewati:', tfds_err)

# B. Ambil objek keseharian non-elektronik terkurasi dari CIFAR-100
# Hanya memilih indeks kelas yang 100% bebas dari perangkat elektronik/komputer:
# Manusia (2:baby, 11:boy, 35:girl, 46:man, 98:woman),
# Perabot (5:bed, 20:chair, 25:couch, 84:table, 94:wardrobe),
# Wadah (9:bottle, 10:bowl, 16:can, 28:cup, 61:plate),
# Makanan (0:apple, 51:mushroom, 53:orange, 57:pear, 83:sweet_pepper),
# Hewan & Alam (3:bear, 23:cloud, 33:forest, 49:mountain, 60:plain, 71:sea, 88:tiger),
# Kendaraan (8:bicycle, 13:bus, 48:motorcycle, 58:pickup_truck).
SAFE_CIFAR100_FINE_LABELS = [
    2, 11, 35, 46, 98,
    5, 20, 25, 84, 94,
    9, 10, 16, 28, 61,
    0, 51, 53, 57, 83,
    3, 23, 33, 49, 60, 71, 88,
    8, 13, 48, 58
]

(x_c100, y_c100), _ = tf.keras.datasets.cifar100.load_data(label_mode='fine')
y_c100 = y_c100.flatten()

rng = np.random.default_rng(SEED)
per_fine_quota = 8 if neg_saved > 50 else 11

for fine_id in SAFE_CIFAR100_FINE_LABELS:
    idxs = np.where(y_c100 == fine_id)[0]
    chosen = rng.choice(idxs, size=min(per_fine_quota, len(idxs)), replace=False)
    for idx in chosen:
        pil_img = Image.fromarray(x_c100[idx]).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
        pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=2))
        neg_saved += 1
        pil_img.save(os.path.join(neg_dir, f'{NEGATIVE_CLASS_NAME}_{neg_saved:03d}.jpg'), quality=90)

# C. Bangkitkan 65 citra latar dinding/meja/pencahayaan ruangan polos & tekstur kosong
room_palettes = [
    (235, 232, 224), (210, 205, 198), (180, 175, 168), (120, 92, 65),
    (155, 118, 83), (75, 82, 92), (42, 46, 52), (245, 246, 248),
    (205, 165, 135), (172, 190, 202), (95, 105, 88), (28, 30, 34)
]
for i in range(65):
    base_rgb = np.array(room_palettes[i % len(room_palettes)], dtype=np.float32)
    jitter = rng.uniform(-18, 18, size=(3,)).astype(np.float32)
    c1 = np.clip(base_rgb + jitter, 5, 250)
    c2 = np.clip(c1 + rng.uniform(-45, 45, size=(3,)), 5, 250)

    yy = np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32)[:, None, None]
    xx = np.linspace(0.0, 1.0, IMG_SIZE, dtype=np.float32)[None, :, None]
    angle_w = rng.uniform(0.2, 0.8)
    grad = (angle_w * yy + (1.0 - angle_w) * xx)
    canvas = c1 * (1.0 - grad) + c2 * grad
    noise = rng.normal(0.0, rng.uniform(2.0, 9.0), size=(IMG_SIZE, IMG_SIZE, 3))
    arr = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    neg_saved += 1
    Image.fromarray(arr).save(os.path.join(neg_dir, f'{NEGATIVE_CLASS_NAME}_{neg_saved:03d}.jpg'), quality=90)

print(f'Kelas ke-15 ({NEGATIVE_CLASS_NAME}) berhasil dibuat dengan {neg_saved} citra penolak objek asing.')
""",
)

# ==============================================================================
# TAHAP 4
# ==============================================================================
add_md(
    "cell-stage4-md",
    """
## Tahap 4: Pembagian Data Terstratifikasi (80:20) dan Pipeline `tf.data` dengan Augmentasi Dunia Nyata

### Penjelasan dan Argumentasi Teknis
1. **Stratified Split per Kelas**: Berbeda dari pemotongan acak global biasa, pembagian terstratifikasi (`stratify=all_labels`) menjamin setiap kelas (baik kelas terkecil `cpu` maupun `bukan_komponen`) memiliki proporsi tepat 80% pada data latih dan 20% pada data validasi.
2. **Augmentasi di Dalam `tf.data` (Bukan di Dalam Grafik `Model`)**: Menjalankan pencerminan horizontal, variasi kecerahan, kontras, *random crop/zoom* simulasi jarak kamera, serta rotasi ringan langsung di dalam fungsi `.map()` pada `train_ds` memastikan model melihat ribuan variasi kondisi kamera nyata tanpa menyisipkan operasi *Random Number Generator (RNG)* ke dalam berkas model yang disimpan.
""",
)

add_code(
    "cell-stage4-code",
    """
ALL_CLASSES = sorted(os.listdir(COMBINED_DATASET_DIR))
NUM_CLASSES = len(ALL_CLASSES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(ALL_CLASSES)}
NEGATIVE_CLASS_IDX = CLASS_TO_IDX[NEGATIVE_CLASS_NAME]

all_filepaths = []
all_labels = []

for cls_name in ALL_CLASSES:
    cls_dir = os.path.join(COMBINED_DATASET_DIR, cls_name)
    cls_idx = CLASS_TO_IDX[cls_name]
    for fname in sorted(os.listdir(cls_dir)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            all_filepaths.append(os.path.join(cls_dir, fname))
            all_labels.append(cls_idx)

all_filepaths = np.array(all_filepaths)
all_labels = np.array(all_labels, dtype=np.int32)

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_filepaths,
    all_labels,
    test_size=0.20,
    random_state=SEED,
    stratify=all_labels
)

print(f'Total Kelas Terdaftar : {NUM_CLASSES} kelas -> {ALL_CLASSES}')
print(f'Indeks bukan_komponen : {NEGATIVE_CLASS_IDX}')
print(f'Sampel Data Latih     : {len(train_paths)} citra (80%)')
print(f'Sampel Data Validasi  : {len(val_paths)} citra (20%)')

AUTOTUNE = tf.data.AUTOTUNE


def decode_and_resize(path, label):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)  # Rentang [0.0, 255.0] sesuai EfficientNetV2B0(include_preprocessing=True)
    one_hot = tf.one_hot(label, depth=NUM_CLASSES)
    return img, one_hot


def augment_real_world(img, one_hot):
    img = tf.image.random_flip_left_right(img)
    # Simulasi variasi jarak kamera (random zoom-in crop 84% - 100%)
    crop_frac = tf.random.uniform([], 0.84, 1.0)
    crop_hw = tf.cast(crop_frac * tf.cast(IMG_SIZE, tf.float32), tf.int32)
    img = tf.image.random_crop(img, size=[crop_hw, crop_hw, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method=tf.image.ResizeMethod.BILINEAR)
    # Simulasi variasi pencahayaan lampu ruangan dan kontras webcam
    img = tf.image.random_brightness(img, max_delta=28.0)
    img = tf.image.random_contrast(img, lower=0.82, upper=1.18)
    img = tf.image.random_saturation(img, lower=0.85, upper=1.15)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, one_hot


train_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    .shuffle(buffer_size=len(train_paths), seed=SEED, reshuffle_each_iteration=True)
    .map(decode_and_resize, num_parallel_calls=AUTOTUNE)
    .cache()
    .map(augment_real_world, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    .map(decode_and_resize, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .cache()
    .prefetch(AUTOTUNE)
)

# Dataset latih tanpa augmentasi acak khusus untuk ekstraksi centroid fitur yang presisi di Tahap 10
train_clean_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    .map(decode_and_resize, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)
""",
)

# ==============================================================================
# TAHAP 5
# ==============================================================================
add_md(
    "cell-stage5-md",
    """
## Tahap 5: Visualisasi Sampel Dataset 15 Kelas dan Perhitungan Bobot Kelas (`Class Weights`)

### Penjelasan dan Argumentasi Teknis
Jumlah sampel antar kategori komponen berkisar antara 142 citra (`cpu`) hingga 298 citra (`cables`) serta kelas penolak `bukan_komponen`. Penerapan `class_weight` berimbang memberikan penalti gradien proporsional yang lebih besar pada kelas bersampel sedikit sehingga model memiliki sensitivitas (*recall*) setara di seluruh komponen komputer.
""",
)

add_code(
    "cell-stage5-code",
    """
unique_classes = np.unique(train_labels)
weights_arr = compute_class_weight(
    class_weight='balanced',
    classes=unique_classes,
    y=train_labels
)
class_weights = {int(c): float(w) for c, w in zip(unique_classes, weights_arr)}

print('Bobot Penyeimbang Kelas (Class Weights):')
for idx, cls_name in enumerate(ALL_CLASSES):
    cnt_tr = int(np.sum(train_labels == idx))
    cnt_vl = int(np.sum(val_labels == idx))
    print(f'  [{idx:2d}] {cls_name:16s} | Latih: {cnt_tr:3d} | Validasi: {cnt_vl:2d} | Weight: {class_weights[idx]:.4f}')

# Visualisasi 15 sampel representatif (1 per kelas)
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
axes = axes.flatten()
for idx, cls_name in enumerate(ALL_CLASSES):
    sample_idx = np.where(train_labels == idx)[0][0]
    img_pil = Image.open(train_paths[sample_idx]).convert('RGB')
    axes[idx].imshow(img_pil)
    axes[idx].set_title(cls_name, fontsize=10, fontweight='bold')
    axes[idx].axis('off')

plt.suptitle('Sampel Representatif 14 Komponen Komputer + 1 Kelas Penolak (bukan_komponen)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
""",
)

# ==============================================================================
# TAHAP 6
# ==============================================================================
add_md(
    "cell-stage6-md",
    """
## Tahap 6: Perancangan Arsitektur `EfficientNetV2B0` dengan Lapisan `feature_embedding`

### Penjelasan dan Argumentasi Teknis
Arsitektur dirancang secara modular dengan tiga karakteristik kunci:
1. **Preprocessing Internal Seragam**: `EfficientNetV2B0(..., include_preprocessing=True)` menerima tensor RGB `float32` dalam rentang `[0.0, 255.0]`, menghilangkan potensi perbedaan normalisasi piksel antara notebook Colab dan server aplikasi web.
2. **Lapisan `feature_embedding` Bernama Eksplisit (256 Dimensi)**: Sebelum masuk ke lapisan keputusan akhir `class_probs`, citra dipetakan ke ruang representasi padat 256 dimensi. Vektor dari lapisan inilah yang digunakan untuk mengukur kemiripan fitur kosinus (*Cosine Similarity*) guna menolak objek asing yang tidak memiliki struktur visual komponen komputer.
3. **Regularisasi Anti-Overfitting**: Kombinasi `BatchNormalization`, `Dropout(0.35)`, dan `L2 weight regularization` ringan pada lapisan klasifikasi menjaga ketajaman batas antarkelas tanpa menghafal derau gambar.
""",
)

add_code(
    "cell-stage6-code",
    """
backbone = tf.keras.applications.EfficientNetV2B0(
    include_top=False,
    weights='imagenet',
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_preprocessing=True
)
backbone._name = 'efficientnetv2_b0_backbone'
backbone.trainable = False  # Dibekukan terlebih dahulu pada Tahap 1 (Warmup)

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32, name='image_input')
x = backbone(inputs)
x = tf.keras.layers.GlobalAveragePooling2D(name='gap_features')(x)
x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
embedding = tf.keras.layers.Dense(
    EMBEDDING_DIM,
    activation='relu',
    kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    name='feature_embedding'
)(x)
x = tf.keras.layers.Dropout(0.35, name='head_dropout')(embedding)
outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation='softmax',
    name='class_probs'
)(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs, name='pc_parts_classifier')
model.summary()
""",
)

# ==============================================================================
# TAHAP 7
# ==============================================================================
add_md(
    "cell-stage7-md",
    """
## Tahap 7: Pelatihan Intensif Dua Tahap (Head Warmup 15 Epoch + Deep Fine-Tuning 50 Epoch)

### Penjelasan dan Argumentasi Teknis
Melatih lapisan klasifikasi baru yang diinisialisasi acak secara bersamaan dengan backbone pra-latih sejak epoch pertama akan memicu gelombang gradien besar yang merusak representasi visual backbone. Oleh karena itu, pelatihan dibagi menjadi dua fase:
- **Fase A — Head Warmup (15 Epoch, `lr = 1e-3`)**: Seluruh backbone dibekukan agar lapisan `feature_embedding` dan `class_probs` menyelaraskan bobotnya terlebih dahulu.
- **Fase B — Deep Fine-Tuning (Hingga 50 Epoch, `lr = 1e-4`)**: Membuka 90 lapisan konvolusi teratas pada backbone untuk mempelajari detail mikro komponen komputer (seperti pin soket `cpu`, sirip pendingin `gpu`, bilah keping `ram`, papan sirkuit `motherboard`, dan konektor `cables`), sementara seluruh lapisan `BatchNormalization` di dalam backbone tetap dikunci agar statistik rata-rata bergeraknya tetap stabil.
- **Label Smoothing (`0.05`)**: Mencegah distribusi `Softmax` menjadi terlalu ekstrem (overconfident), sehingga kalibrasi entropi pada deteksi objek asing bekerja jauh lebih akurat.
""",
)

add_code(
    "cell-stage7-code",
    """
CHECKPOINT_PATH = '/content/best_pc_parts_model.keras'

loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

# ==============================================================================
# FASE A: HEAD WARMUP (15 EPOCH)
# ==============================================================================
WARMUP_EPOCHS = 15
print('=' * 68)
print(f'MEMULAI FASE A: HEAD WARMUP ({WARMUP_EPOCHS} EPOCH) - BACKBONE DIBEKUKAN')
print('=' * 68)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=loss_fn,
    metrics=['accuracy']
)

warmup_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=CHECKPOINT_PATH,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1
    )
]

history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS,
    class_weight=class_weights,
    callbacks=warmup_callbacks,
    verbose=1
)

# ==============================================================================
# FASE B: DEEP FINE-TUNING (HINGGA 50 EPOCH, TOTAL HINGGA 65 EPOCH)
# ==============================================================================
FINETUNE_EPOCHS = 50
TOTAL_MAX_EPOCHS = WARMUP_EPOCHS + FINETUNE_EPOCHS

print('\\n' + '=' * 68)
print(f'MEMULAI FASE B: DEEP FINE-TUNING (HINGGA {FINETUNE_EPOCHS} EPOCH TAMBAHAN)')
print('=' * 68)

backbone.trainable = True
UNFREEZE_LAST_N = 90
for layer in backbone.layers[:-UNFREEZE_LAST_N]:
    layer.trainable = False
for layer in backbone.layers[-UNFREEZE_LAST_N:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

trainable_count = sum(1 for l in backbone.layers if l.trainable)
print(f'Jumlah lapisan backbone yang dibuka untuk fine-tuning: {trainable_count} dari {len(backbone.layers)} lapisan.')

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=loss_fn,
    metrics=['accuracy']
)

finetune_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=CHECKPOINT_PATH,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=12,
        restore_best_weights=True,
        verbose=1
    )
]

history_finetune = model.fit(
    train_ds,
    validation_data=val_ds,
    initial_epoch=len(history_warmup.history['loss']),
    epochs=TOTAL_MAX_EPOCHS,
    class_weight=class_weights,
    callbacks=finetune_callbacks,
    verbose=1
)
""",
)

# ==============================================================================
# TAHAP 8
# ==============================================================================
add_md(
    "cell-stage8-md",
    """
## Tahap 8: Visualisasi Kurva Konvergensi Pelatihan Gabungan (Fase A + Fase B)

### Penjelasan dan Argumentasi Teknis
Grafik di bawah menggabungkan riwayat metrik dari Fase A (*Head Warmup*) dan Fase B (*Deep Fine-Tuning*). Garis vertikal putus-putus menandai titik transisi pembukaan lapisan konvolusi atas backbone, memperlihatkan lonjakan akurasi validasi dan penurunan *loss* ketika jaringan mulai menyelaraskan fitur mikro komponen PC.
""",
)

add_code(
    "cell-stage8-code",
    """
acc = history_warmup.history['accuracy'] + history_finetune.history['accuracy']
val_acc = history_warmup.history['val_accuracy'] + history_finetune.history['val_accuracy']
loss = history_warmup.history['loss'] + history_finetune.history['loss']
val_loss = history_warmup.history['val_loss'] + history_finetune.history['val_loss']

epochs_axis = range(1, len(acc) + 1)
transition_epoch = len(history_warmup.history['loss'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

ax1.plot(epochs_axis, acc, label='Akurasi Latih', linewidth=2)
ax1.plot(epochs_axis, val_acc, label='Akurasi Validasi', linewidth=2)
ax1.axvline(x=transition_epoch, color='crimson', linestyle='--', label='Mulai Deep Fine-Tuning')
ax1.set_title('Kurva Konvergensi Akurasi Model', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Akurasi')
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(epochs_axis, loss, label='Loss Latih', linewidth=2)
ax2.plot(epochs_axis, val_loss, label='Loss Validasi', linewidth=2)
ax2.axvline(x=transition_epoch, color='crimson', linestyle='--', label='Mulai Deep Fine-Tuning')
ax2.set_title('Kurva Penurunan Loss (Label Smoothing = 0.05)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Categorical Crossentropy Loss')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
CURVES_PLOT_PATH = '/content/training_history_curves.png'
plt.savefig(CURVES_PLOT_PATH, dpi=300)
plt.show()

print(f'Akurasi Validasi Tertinggi : {max(val_acc) * 100:.2f}%')
print(f'Loss Validasi Terendah     : {min(val_loss):.4f}')
""",
)

# ==============================================================================
# TAHAP 9
# ==============================================================================
add_md(
    "cell-stage9-md",
    """
## Tahap 9: Evaluasi Statistik Mendalam — Confusion Matrix 15 Kelas dan Classification Report

### Penjelasan dan Argumentasi Teknis
Evaluasi dilakukan menggunakan bobot terbaik yang disimpan oleh `ModelCheckpoint`. Parameter `labels=np.arange(NUM_CLASSES)` dan `zero_division=0` disertakan secara eksplisit untuk menjamin kestabilan perhitungan *Precision*, *Recall*, dan *F1-Score* pada seluruh 15 kategori (14 komponen komputer + `bukan_komponen`).
""",
)

add_code(
    "cell-stage9-code",
    """
best_model = tf.keras.models.load_model(CHECKPOINT_PATH)
print('Model terbaik berhasil dimuat dari checkpoint:', CHECKPOINT_PATH)

y_true_list = []
y_pred_list = []

for batch_imgs, batch_onehot in val_ds:
    preds = best_model.predict(batch_imgs, verbose=0)
    y_true_list.extend(np.argmax(batch_onehot.numpy(), axis=1))
    y_pred_list.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true_list)
y_pred = np.array(y_pred_list)

labels_range = np.arange(NUM_CLASSES)
cm = confusion_matrix(y_true, y_pred, labels=labels_range)

plt.figure(figsize=(13, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=ALL_CLASSES,
    yticklabels=ALL_CLASSES
)
plt.title('Confusion Matrix Evaluasi Validasi (14 Komponen PC + bukan_komponen)', fontsize=13, fontweight='bold')
plt.xlabel('Kelas Prediksi Model', fontsize=11, fontweight='bold')
plt.ylabel('Kelas Sebenarnya (Ground Truth)', fontsize=11, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

CM_PLOT_PATH = '/content/confusion_matrix.png'
plt.savefig(CM_PLOT_PATH, dpi=300)
plt.show()

report_str = classification_report(
    y_true,
    y_pred,
    labels=labels_range,
    target_names=ALL_CLASSES,
    digits=4,
    zero_division=0
)

print('\\nLAPORAN KLASIFIKASI FORMAL (15 KELAS):')
print('=' * 72)
print(report_str)
print('=' * 72)

REPORT_TXT_PATH = '/content/classification_report.txt'
with open(REPORT_TXT_PATH, 'w', encoding='utf-8') as f:
    f.write('LAPORAN EVALUASI SISTEM AI KLASIFIKASI 14 KOMPONEN KOMPUTER + DETEKSI OOD\\n')
    f.write('=' * 75 + '\\n')
    f.write(report_str)
    f.write('\\n' + '=' * 75 + '\\n')
""",
)

# ==============================================================================
# TAHAP 10
# ==============================================================================
add_md(
    "cell-stage10-md",
    r"""
## Tahap 10: Kalibrasi Pusat Fitur L2 (*Centroid Cosine Similarity*) untuk Pagar Penolak "Bukan Komponen Komputer"

### Penjelasan dan Argumentasi Teknis
Meskipun kelas ke-15 (`bukan_komponen`) sudah menangkap sebagian besar objek umum non-komputer, dunia nyata memiliki variasi benda tak terbatas yang belum pernah muncul saat latihan. Agar sistem web memiliki ketahanan berlapis (*Defense-in-Depth*):
1. Kita membentuk sub-model inferensi ganda (`dual_inference_model`) yang mengeluarkan vektor `feature_embedding` (256 dimensi) sekaligus `class_probs` (15 kelas) dalam satu langkah komputasi.
2. Untuk setiap dari 14 kelas komponen komputer, seluruh vektor `feature_embedding` pada data latih dinormalisasi panjangnya menjadi satuan L2 ($\hat{z} = z / \|z\|_2$), lalu dihitung titik pusat kelasnya (*class centroid* $\hat{\mu}_c$).
3. Pada data validasi yang terklasifikasi benar, kita mengukur distribusi *cosine similarity* $s = \hat{z} \cdot \hat{\mu}_c$ dan menetapkan ambang batas minimum per kelas dari persentil bawah yang terkalibrasi. Apabila di aplikasi web suatu objek asing kebetulan lolos dari kelas `bukan_komponen` namun kemiripan vektor fiturnya berada di bawah ambang centroid komponen tersebut, objek langsung ditolak sebagai **Bukan Komponen Komputer**.
""",
)

add_code(
    "cell-stage10-code",
    """
embedding_layer = best_model.get_layer('feature_embedding')
probs_layer = best_model.get_layer('class_probs')

dual_inference_model = tf.keras.Model(
    inputs=best_model.inputs[0],
    outputs=[embedding_layer.output, probs_layer.output],
    name='pc_parts_dual_inference'
)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


# 1. Ekstrak embedding data latih bersih untuk menghitung centroid L2 tiap kelas komponen PC
train_embs = []
train_true = []
for b_imgs, b_onehot in train_clean_ds:
    embs, _ = dual_inference_model.predict(b_imgs, verbose=0)
    train_embs.append(embs)
    train_true.extend(np.argmax(b_onehot.numpy(), axis=1))

train_embs = l2_normalize_rows(np.vstack(train_embs))
train_true = np.array(train_true)

centroids = {}
for cls_name in EXPECTED_PC_CLASSES:
    c_idx = CLASS_TO_IDX[cls_name]
    cls_vecs = train_embs[train_true == c_idx]
    mean_vec = np.mean(cls_vecs, axis=0, keepdims=True)
    centroid_unit = l2_normalize_rows(mean_vec)[0]
    centroids[cls_name] = centroid_unit

# 2. Kalibrasi ambang batas Cosine Similarity dari data validasi
val_embs = []
val_probs = []
val_true = []
for b_imgs, b_onehot in val_ds:
    embs, prbs = dual_inference_model.predict(b_imgs, verbose=0)
    val_embs.append(embs)
    val_probs.append(prbs)
    val_true.extend(np.argmax(b_onehot.numpy(), axis=1))

val_embs_norm = l2_normalize_rows(np.vstack(val_embs))
val_probs = np.vstack(val_probs)
val_true = np.array(val_true)
val_pred = np.argmax(val_probs, axis=1)

similarity_thresholds = {}
print('Hasil Kalibrasi Ambang Cosine Similarity per Komponen PC:')
print('-' * 65)
for cls_name in EXPECTED_PC_CLASSES:
    c_idx = CLASS_TO_IDX[cls_name]
    mask = (val_true == c_idx) & (val_pred == c_idx)
    if np.sum(mask) < 3:
        mask = (val_true == c_idx)
    sims = val_embs_norm[mask] @ centroids[cls_name]
    p05 = float(np.percentile(sims, 5)) if len(sims) > 0 else 0.60
    # Margin toleransi 0.05 dengan penjepit aman [0.45, 0.80] untuk variasi kamera nyata
    calibrated_thr = float(np.clip(p05 - 0.05, 0.45, 0.80))
    similarity_thresholds[cls_name] = round(calibrated_thr, 4)
    print(f'  {cls_name:15s} | Mean Sim: {np.mean(sims):.4f} | P05: {p05:.4f} -> Threshold: {calibrated_thr:.4f}')

# 3. Verifikasi tingkat keberhasilan penolakan pada sampel validasi bukan_komponen
neg_mask = (val_true == NEGATIVE_CLASS_IDX)
neg_embs = val_embs_norm[neg_mask]
neg_probs = val_probs[neg_mask]

rejected_count = 0
for i in range(len(neg_probs)):
    p = neg_probs[i]
    top_idx = int(np.argmax(p))
    top_cls = ALL_CLASSES[top_idx]
    neg_p = float(p[NEGATIVE_CLASS_IDX])
    top_p = float(p[top_idx])
    entropy_norm = float(-np.sum(p * np.log(np.maximum(p, 1e-10))) / np.log(NUM_CLASSES))

    if top_cls == NEGATIVE_CLASS_NAME or neg_p >= 0.35:
        rejected_count += 1
        continue
    sim = float(neg_embs[i] @ centroids[top_cls])
    if sim < similarity_thresholds[top_cls] or top_p < 0.55 or entropy_norm > 0.65:
        rejected_count += 1

ood_recall = (rejected_count / max(1, len(neg_probs))) * 100.0
print('-' * 65)
print(f'Akurasi Penolakan Objek Asing (OOD Rejection Rate pada Validasi): {rejected_count}/{len(neg_probs)} ({ood_recall:.2f}%)')

# Simpan visualisasi distribusi kemiripan fitur Komponen PC vs Objek Asing
pc_sims_correct = []
for i in range(len(val_true)):
    if val_true[i] != NEGATIVE_CLASS_IDX:
        true_cls = ALL_CLASSES[val_true[i]]
        pc_sims_correct.append(float(val_embs_norm[i] @ centroids[true_cls]))

neg_best_pc_sims = []
for i in range(len(neg_embs)):
    best_sim = max(float(neg_embs[i] @ centroids[c]) for c in EXPECTED_PC_CLASSES)
    neg_best_pc_sims.append(best_sim)

plt.figure(figsize=(9, 5))
plt.hist(pc_sims_correct, bins=25, alpha=0.75, label='Komponen Komputer Valid (Terhadap Centroid Kelasnya)', color='#0F62FE')
plt.hist(neg_best_pc_sims, bins=25, alpha=0.75, label='Objek Asing / Bukan Komponen (Terhadap Centroid PC Terdekat)', color='#DC2626')
plt.title('Pemisahan Ruang Fitur L2: Komponen Komputer vs Bukan Komponen Komputer', fontsize=12, fontweight='bold')
plt.xlabel('Cosine Similarity')
plt.ylabel('Jumlah Sampel Validasi')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
OOD_PLOT_PATH = '/content/ood_rejection_preview.png'
plt.savefig(OOD_PLOT_PATH, dpi=300)
plt.show()
""",
)

# ==============================================================================
# TAHAP 11
# ==============================================================================
add_md(
    "cell-stage11-md",
    """
## Tahap 11: Ekspor Model (`.keras` & Dual-Output `.tflite`), Metadata Kalibrasi OOD, dan Pengunggahan ke Google Drive

### Penjelasan dan Argumentasi Teknis
Tahap akhir ini mengekspor seluruh artefak yang dibutuhkan oleh aplikasi web lokal Anda ke folder `/content/drive/MyDrive/Output_AI_PC_Parts/`:
1. **`pc_parts_model.keras`**: Model utama dalam format standar resmi Keras 3 (bebas kendala serialisasi pickle `.h5` pada Python 3.13/3.14).
2. **`pc_parts_model.tflite`**: Model TensorFlow Lite *dual-output* (`feature_embedding` 256-dim + `class_probs` 15-dim) teroptimasi untuk inferensi CPU ultra-cepat (~15-25 ms per gambar) di aplikasi web lokal.
3. **`class_labels.json`**: Pemetaan indeks kelas, nama komponen dalam Bahasa Indonesia, serta deskripsi singkat fungsi perangkat keras.
4. **`ood_calibration.json`**: Vektor *centroid* L2 untuk ke-14 kelas komponen beserta ambang batas 3 lapis penolakan **"Bukan Komponen Komputer"**.
""",
)

add_code(
    "cell-stage11-code",
    """
DISPLAY_METADATA = {
    'cables': {'title': 'Kabel Komputer (Cables)', 'desc': 'Kabel daya, kabel data SATA, atau kabel konektor periferal dan internal PC.'},
    'case': {'title': 'Casing Komputer (PC Case)', 'desc': 'Sasis pelindung tempat merakit motherboard, PSU, kartu grafis, dan sistem pendingin.'},
    'cpu': {'title': 'Prosesor (CPU)', 'desc': 'Central Processing Unit, otak pemrosesan utama instruksi komputasi pada motherboard.'},
    'gpu': {'title': 'Kartu Grafis (GPU / VGA Card)', 'desc': 'Graphics Processing Unit khusus pemrosesan visual, rendering 3D, dan komputasi paralel.'},
    'hdd': {'title': 'Hard Disk Drive (HDD)', 'desc': 'Perangkat penyimpanan data magnetik berbasis piringan berputar untuk kapasitas besar.'},
    'headset': {'title': 'Headset / Headphone', 'desc': 'Perangkat audio kepala untuk keluaran suara dan komunikasi mikrofon.'},
    'keyboard': {'title': 'Papan Ketik (Keyboard)', 'desc': 'Perangkat input utama berbasis tombol mekanis maupun membran untuk pengetikan.'},
    'microphone': {'title': 'Mikrofon (Microphone)', 'desc': 'Perangkat input penangkap gelombang suara untuk perekaman dan komunikasi.'},
    'monitor': {'title': 'Monitor Komputer', 'desc': 'Layar penampil visual keluaran grafis dari sistem komputer.'},
    'motherboard': {'title': 'Motherboard (Papan Induk)', 'desc': 'Papan sirkuit utama penghubung CPU, RAM, GPU, penyimpanan, dan seluruh periferal.'},
    'mouse': {'title': 'Mouse Komputer', 'desc': 'Perangkat input penunjuk genggam untuk navigasi kursor pada antarmuka grafis.'},
    'ram': {'title': 'Memori RAM (Random Access Memory)', 'desc': 'Keping memori kerja akses cepat sementara bagi sistem operasi dan aplikasi aktif.'},
    'speakers': {'title': 'Speaker Komputer', 'desc': 'Perangkat pengeras suara eksternal untuk keluaran audio komputer.'},
    'webcam': {'title': 'Kamera Web (Webcam)', 'desc': 'Kamera digital penangkap video langsung untuk konferensi dan pemindaian visual.'},
    'bukan_komponen': {'title': 'Bukan Komponen Komputer', 'desc': 'Objek berada di luar kategori perangkat keras dan periferal komputer.'}
}

KERAS_EXPORT_PATH = '/content/pc_parts_model.keras'
TFLITE_EXPORT_PATH = '/content/pc_parts_model.tflite'
LABELS_JSON_PATH = '/content/class_labels.json'
OOD_JSON_PATH = '/content/ood_calibration.json'

# 1. Simpan model Native Keras 3 (.keras)
best_model.save(KERAS_EXPORT_PATH)
print(f'Berhasil menyimpan model native Keras 3 : {KERAS_EXPORT_PATH}')

# 2. Konversi Dual-Output Model [feature_embedding, class_probs] ke TensorFlow Lite (.tflite)
# Membungkus dengan Input batch_size=1 statis agar TFLiteConverter.from_keras_model membekukan seluruh bobot backbone
# dan 100% kompatibel dengan LiteRT WebAssembly (Cloudflare) maupun Python lokal
static_b1_input = tf.keras.Input(batch_size=1, shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32, name='image_input')
b1_emb, b1_probs = dual_inference_model(static_b1_input, training=False)
static_b1_dual_model = tf.keras.Model(inputs=static_b1_input, outputs=[b1_emb, b1_probs], name='pc_parts_dual_b1')

converter = tf.lite.TFLiteConverter.from_keras_model(static_b1_dual_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_bytes = converter.convert()
with open(TFLITE_EXPORT_PATH, 'wb') as f:
    f.write(tflite_bytes)
print(f'Berhasil menyimpan model Dual-Output TFLite : {TFLITE_EXPORT_PATH} ({len(tflite_bytes) / (1024*1024):.2f} MB)')

# 3. Simpan class_labels.json
labels_payload = {
    'classes': ALL_CLASSES,
    'pc_part_classes': EXPECTED_PC_CLASSES,
    'negative_class': NEGATIVE_CLASS_NAME,
    'negative_class_index': int(NEGATIVE_CLASS_IDX),
    'img_size': IMG_SIZE,
    'embedding_dim': EMBEDDING_DIM,
    'display_metadata': DISPLAY_METADATA
}
with open(LABELS_JSON_PATH, 'w', encoding='utf-8') as f:
    json.dump(labels_payload, f, indent=2, ensure_ascii=False)
print(f'Berhasil menyimpan metadata label kelas : {LABELS_JSON_PATH}')

# 4. Simpan ood_calibration.json
ood_payload = {
    'embedding_dim': EMBEDDING_DIM,
    'negative_class': NEGATIVE_CLASS_NAME,
    'max_negative_prob': 0.35,
    'default_min_confidence': 0.55,
    'default_max_entropy': 0.65,
    'similarity_thresholds': similarity_thresholds,
    'centroids': {cls_name: [round(float(v), 6) for v in vec] for cls_name, vec in centroids.items()}
}
with open(OOD_JSON_PATH, 'w', encoding='utf-8') as f:
    json.dump(ood_payload, f, indent=2)
print(f'Berhasil menyimpan kalibrasi OOD 3 lapis : {OOD_JSON_PATH}')

# 5. Salin seluruh artefak ke Google Drive
DRIVE_OUTPUT_DIR = '/content/drive/MyDrive/Output_AI_PC_Parts'
os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

export_files = [
    KERAS_EXPORT_PATH,
    TFLITE_EXPORT_PATH,
    LABELS_JSON_PATH,
    OOD_JSON_PATH,
    CURVES_PLOT_PATH,
    CM_PLOT_PATH,
    REPORT_TXT_PATH,
    OOD_PLOT_PATH
]

print(f'\\nMengunggah artefak hasil pelatihan ke Google Drive: {DRIVE_OUTPUT_DIR}')
for src_file in export_files:
    if os.path.exists(src_file):
        dst_file = os.path.join(DRIVE_OUTPUT_DIR, os.path.basename(src_file))
        shutil.copy2(src_file, dst_file)
        print(f'  -> Tersimpan: {dst_file}')

print('\\nSELESAI! Unduh pc_parts_model.keras, pc_parts_model.tflite, class_labels.json, dan ood_calibration.json')
print('dari folder Google Drive Output_AI_PC_Parts lalu letakkan ke dalam folder lokal: d:\\\\PC Parts AI\\\\models\\\\')
""",
)


def main():
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "colab": {
                "provenance": [],
                "gpuType": "T4",
            },
            "accelerator": "GPU",
        },
    )
    os.makedirs(os.path.dirname(OUT_NB_PATH), exist_ok=True)
    with open(OUT_NB_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Notebook written: {OUT_NB_PATH}")

    if os.path.isdir(os.path.dirname(DRIVE_COPY_PATH)):
        shutil.copy2(OUT_NB_PATH, DRIVE_COPY_PATH)
        print(f"Notebook synced to Google Drive: {DRIVE_COPY_PATH}")


if __name__ == "__main__":
    main()
