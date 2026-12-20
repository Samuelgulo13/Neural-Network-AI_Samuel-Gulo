"""
Pengujian Terpadu Arsitektur Modular OOP, Format Model Resmi Keras (.keras),
Penolakan Model Transfer Learning, serta Rendering Antarmuka Streamlit (AppTest).
"""

import io
import json
import os
import re
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import PCPartsDiagnosticApp
from src.config import AppConfig
from src.image_processor import ImageProcessor
from src.model_manager import KerasModelManager
from src.ood_guard import OODSecurityGuard
from src.ui import (
    DiagnosticResultPanel,
    HeaderPanel,
    OpticalInputPanel,
    WorkbenchThemeStyler,
)

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)


def build_mini_custom_res_se_cnn(img_size: int = 192, num_classes: int = 15, emb_dim: int = 256):
    """Membangun replika ringan Custom Res-SE CNN From Scratch menggunakan lapisan bawaan Keras."""
    import tensorflow as tf
    from tensorflow.keras import initializers, layers

    he = initializers.HeNormal(seed=42)
    inp = layers.Input(shape=(img_size, img_size, 3), name="image_input")
    x = layers.Rescaling(1.0 / 255.0, name="pixel_rescaling_0_1")(inp)
    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False, kernel_initializer=he, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    shortcut = x
    h = layers.Conv2D(16, 3, padding="same", use_bias=False, kernel_initializer=he, name="s1_conv1")(x)
    h = layers.BatchNormalization(name="s1_bn1")(h)
    h = layers.Activation("relu", name="s1_relu1")(h)
    h = layers.Conv2D(16, 3, padding="same", use_bias=False, kernel_initializer=he, name="s1_conv2")(h)
    h = layers.BatchNormalization(name="s1_bn2")(h)

    se = layers.GlobalAveragePooling2D(keepdims=True, name="s1_se_squeeze")(h)
    se = layers.Conv2D(4, 1, activation="relu", kernel_initializer=he, name="s1_se_reduce")(se)
    se = layers.Conv2D(16, 1, activation="sigmoid", kernel_initializer=he, name="s1_se_expand")(se)
    h = layers.Multiply(name="s1_se_scale")([h, se])
    x = layers.Add(name="s1_res_add")([shortcut, h])
    x = layers.Activation("relu", name="s1_out_relu")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(emb_dim, use_bias=False, kernel_initializer=he, name="embedding_dense_raw")(x)
    x = layers.BatchNormalization(name="embedding_bn")(x)
    emb = layers.Activation("relu", name="feature_embedding")(x)
    out = layers.Dense(num_classes, activation="softmax", name="class_probs")(emb)
    return tf.keras.Model(inputs=inp, outputs=out, name="Custom_Res_SE_CNN_PC_Parts")


class TestModularOOPStreamlitAndKeras(unittest.TestCase):
    """Pengujian menyeluruh atas 9 kelas OOP, model .keras, dan antarmuka Streamlit."""

    def test_01_modular_oop_structure_and_zero_emoji_zero_tl(self):
        classes = [
            PCPartsDiagnosticApp,
            AppConfig,
            ImageProcessor,
            OODSecurityGuard,
            KerasModelManager,
            WorkbenchThemeStyler,
            HeaderPanel,
            OpticalInputPanel,
            DiagnosticResultPanel,
        ]
        self.assertEqual(len(classes), 9)

        py_files = [
            os.path.join(PROJECT_ROOT, "app.py"),
            os.path.join(PROJECT_ROOT, "src", "config.py"),
            os.path.join(PROJECT_ROOT, "src", "image_processor.py"),
            os.path.join(PROJECT_ROOT, "src", "ood_guard.py"),
            os.path.join(PROJECT_ROOT, "src", "model_manager.py"),
            os.path.join(PROJECT_ROOT, "src", "ui", "theme_styler.py"),
            os.path.join(PROJECT_ROOT, "src", "ui", "header_panel.py"),
            os.path.join(PROJECT_ROOT, "src", "ui", "input_panel.py"),
            os.path.join(PROJECT_ROOT, "src", "ui", "result_panel.py"),
        ]
        for path in py_files:
            self.assertTrue(os.path.isfile(path), f"Berkas hilang: {path}")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            line_count = len(content.splitlines())
            self.assertLessEqual(line_count, 240, f"Berkas terlalu panjang ({line_count} baris): {path}")
            self.assertIsNone(EMOJI_RE.search(content), f"Ditemukan emoji terlarang pada {path}")
            self.assertNotIn("keras.applications", content, f"Ditemukan Transfer Learning pada {path}")

        doc_files = [
            os.path.join(PROJECT_ROOT, "README.md"),
        ]
        for doc_path in doc_files:
            with open(doc_path, "r", encoding="utf-8") as f:
                doc_text = f.read()
            self.assertIsNone(EMOJI_RE.search(doc_text), f"Ditemukan emoji terlarang pada {doc_path}")

        cleaned = WorkbenchThemeStyler.clean_html("    <div class='x'>\n        <span>Uji</span>\n    </div>")
        for line in cleaned.splitlines():
            self.assertEqual(line, line.lstrip(), "Masih ada spasi awal pemicu blok kode Markdown")

    def test_02_image_processor_edge_cases(self):
        proc = ImageProcessor(target_size=192)

        rgba = Image.new("RGBA", (320, 200), (20, 120, 220, 128))
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        tensor, pil_img, res_str = proc.prepare_tensor(buf.getvalue())
        self.assertEqual(tensor.shape, (1, 192, 192, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(pil_img.mode, "RGB")
        self.assertEqual(res_str, "320x200")

        with self.assertRaises(ValueError):
            proc.prepare_tensor(b"bukan_berkas_gambar_valid")

    def test_03_ood_security_guard_three_layers(self):
        cfg = AppConfig()
        guard = OODSecurityGuard()
        all_classes = sorted(cfg.PC_PART_CLASSES + [cfg.NEGATIVE_CLASS])
        labels_meta = {
            "classes": all_classes,
            "pc_part_classes": cfg.PC_PART_CLASSES,
            "negative_class": cfg.NEGATIVE_CLASS,
            "display_metadata": cfg.DISPLAY_METADATA,
        }

        emb_valid = np.ones(256, dtype=np.float32)
        emb_valid /= np.linalg.norm(emb_valid)
        centroids = {c: emb_valid.tolist() for c in cfg.PC_PART_CLASSES}
        thresholds = {c: 0.75 for c in cfg.PC_PART_CLASSES}
        calibration = {"centroids": centroids, "cosine_thresholds": thresholds}

        # Kasus 1: Komponen valid (GPU) lolos ketiga lapis
        probs_gpu = np.full(15, 0.005, dtype=np.float32)
        gpu_idx = all_classes.index("gpu")
        probs_gpu[gpu_idx] = 0.93
        probs_gpu /= probs_gpu.sum()

        res_ok = guard.evaluate(probs_gpu, emb_valid, labels_meta, calibration, sensitivity="Seimbang")
        self.assertTrue(res_ok["is_pc_part"])
        self.assertEqual(res_ok["predicted_class"], "gpu")
        self.assertIsNone(res_ok["rejected_by"])

        # Kasus 2: Ditolak Lapis 1 (probabilitas bukan_komponen dominan)
        probs_neg = np.full(15, 0.01, dtype=np.float32)
        neg_idx = all_classes.index("bukan_komponen")
        probs_neg[neg_idx] = 0.86
        probs_neg /= probs_neg.sum()
        res_l1 = guard.evaluate(probs_neg, emb_valid, labels_meta, calibration, sensitivity="Seimbang")
        self.assertFalse(res_l1["is_pc_part"])
        self.assertIn("Lapis 1", res_l1["rejected_by"])

        # Kasus 3: Ditolak Lapis 2 (vektor fitur berlawanan arah / ortogonal dengan centroid)
        emb_ood = -emb_valid
        res_l2 = guard.evaluate(probs_gpu, emb_ood, labels_meta, calibration, sensitivity="Seimbang")
        self.assertFalse(res_l2["is_pc_part"])
        self.assertIn("Lapis 2", res_l2["rejected_by"])

        # Kasus 4: Ditolak Lapis 3 (14 kelas komponen merata ragu-ragu / entropi tinggi, bukan_komponen rendah)
        probs_flat = np.full(15, 1.0 / 14.0, dtype=np.float32)
        probs_flat[neg_idx] = 0.0
        probs_flat[gpu_idx] += 0.01
        probs_flat /= probs_flat.sum()
        res_l3 = guard.evaluate(probs_flat, emb_valid, labels_meta, calibration, sensitivity="Ketat")
        self.assertFalse(res_l3["is_pc_part"])
        self.assertIn("Lapis 3", res_l3["rejected_by"])

    def test_04_custom_cnn_keras_roundtrip_and_tl_rejection_and_apptest(self):
        import tensorflow as tf
        from streamlit.testing.v1 import AppTest

        cfg = AppConfig()
        all_classes = sorted(cfg.PC_PART_CLASSES + [cfg.NEGATIVE_CLASS])

        with tempfile.TemporaryDirectory() as tmp_custom, tempfile.TemporaryDirectory() as tmp_tl, tempfile.TemporaryDirectory() as tmp_empty:
            # 4A. Uji Penolakan Model Transfer Learning terlarang
            tl_inp = tf.keras.layers.Input(shape=(224, 224, 3))
            tl_mid = tf.keras.layers.Conv2D(8, 3, name="efficientnetv2-b0_conv")(tl_inp)
            tl_gap = tf.keras.layers.GlobalAveragePooling2D()(tl_mid)
            tl_out = tf.keras.layers.Dense(14, activation="softmax")(tl_gap)
            tl_model = tf.keras.Model(tl_inp, tl_out)
            tl_model.save(os.path.join(tmp_tl, "pc_parts_model.keras"))

            empty_cfg = AppConfig(base_dir=tmp_empty)
            mgr_tl = KerasModelManager(config=empty_cfg, extra_search_dirs=[tmp_tl])
            info_tl = mgr_tl.load_model()
            self.assertEqual(info_tl["status"], "waiting_for_model")
            self.assertIn("Mengabaikan", info_tl["message"])

            # 4B. Uji Simpan & Muat Model Custom Res-SE CNN (.keras) Asli
            custom_model = build_mini_custom_res_se_cnn(img_size=192, num_classes=15, emb_dim=256)
            keras_file = os.path.join(tmp_custom, "pc_parts_model.keras")
            custom_model.save(keras_file)

            with open(os.path.join(tmp_custom, "class_labels.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "architecture": "Custom_Res_SE_CNN_From_Scratch",
                        "transfer_learning": False,
                        "model_format": "keras",
                        "img_size": 192,
                        "embedding_dim": 256,
                        "classes": all_classes,
                        "pc_part_classes": cfg.PC_PART_CLASSES,
                        "negative_class": cfg.NEGATIVE_CLASS,
                    },
                    f,
                )

            unit_vec = (np.ones(256, dtype=np.float32) / np.sqrt(256.0)).tolist()
            with open(os.path.join(tmp_custom, "ood_calibration.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "centroids": {c: unit_vec for c in cfg.PC_PART_CLASSES},
                        "cosine_thresholds": {c: 0.65 for c in cfg.PC_PART_CLASSES},
                    },
                    f,
                )

            mgr = KerasModelManager(config=empty_cfg, extra_search_dirs=[tmp_custom])
            status_info = mgr.load_model()
            self.assertEqual(status_info["status"], "ready")
            self.assertEqual(status_info["model_format"], "keras")
            self.assertTrue(status_info["has_ood_centroids"])

            gpu_sample = os.path.join(PROJECT_ROOT, "Dataset Komponen Komputer", "gpu", "gpu_001.jpg")
            with open(gpu_sample, "rb") as img_f:
                raw_gpu = img_f.read()

            pred = mgr.predict_from_bytes(raw_gpu, sensitivity="Seimbang")
            self.assertEqual(pred["model_format"], "keras")
            self.assertIsNotNone(pred["cosine_similarity"])
            self.assertEqual(len(pred["top_predictions"]), 5)

            # 4C. Uji Penuh Antarmuka Streamlit (AppTest) dengan Model .keras Aktif
            old_env = os.environ.get("PC_PARTS_EXTRA_MODELS_DIR")
            try:
                os.environ["PC_PARTS_EXTRA_MODELS_DIR"] = tmp_custom
                at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=90)
                at.run(timeout=90)
                self.assertEqual(len(at.exception), 0, f"Streamlit AppTest exception: {at.exception}")
                rendered_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("Inspeksi Visual Komponen Komputer", rendered_md)
                self.assertIn("Filter 3 Lapis Aktif (.keras)", rendered_md)
                self.assertIn("Kamera dalam keadaan mati", rendered_md)
                self.assertFalse(bool(at.session_state["camera_active"]))
                btn_labels = [b.label for b in at.button]
                self.assertIn("Aktifkan kamera", btn_labels)
            finally:
                if old_env is None:
                    os.environ.pop("PC_PARTS_EXTRA_MODELS_DIR", None)
                else:
                    os.environ["PC_PARTS_EXTRA_MODELS_DIR"] = old_env


if __name__ == "__main__":
    unittest.main()
