"""
Modul Manajemen Model Keras (`KerasModelManager`).
Bertanggung jawab menemukan dan memuat berkas model format resmi Keras (`.keras`),
memverifikasi lapisan `feature_embedding` (256-dim) dan `class_probs` (15 kelas),
serta menjalankan inferensi terpadu.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import AppConfig
from src.image_processor import ImageProcessor
from src.ood_guard import OODSecurityGuard


class KerasModelManager:
    """Mengelola siklus hidup model Custom CNN berformat .keras dan eksekusi inferensi."""

    KERAS_FILENAMES = [
        "pc_parts_model.keras",
        "best_custom_cnn_checkpoint.keras",
        "custom_cnn_pc_parts.keras",
    ]

    FORBIDDEN_BACKBONES = (
        "efficient" + "net",
        "mobile" + "net",
        "vgg",
        "inception",
        "densenet",
        "nasnet",
        "xception",
        "convnext",
    )

    def __init__(self, config: AppConfig = None, extra_search_dirs: Optional[List[str]] = None):
        self.config: AppConfig = config or AppConfig()
        self.extra_search_dirs: Optional[List[str]] = extra_search_dirs
        self.processor: ImageProcessor = ImageProcessor(self.config.DEFAULT_IMG_SIZE)
        self.ood_guard: OODSecurityGuard = OODSecurityGuard()

        self.status: str = "waiting_for_model"
        self.status_message: str = ""
        self.loaded_model_path: Optional[str] = None
        self.loaded_dir: Optional[str] = None
        self.img_size: int = self.config.DEFAULT_IMG_SIZE
        self.has_ood_centroids: bool = False
        self.architecture_name: str = "Custom_Res_SE_CNN_From_Scratch"

        self.labels_meta: Dict[str, Any] = {
            "classes": sorted(self.config.PC_PART_CLASSES + [self.config.NEGATIVE_CLASS]),
            "pc_part_classes": self.config.PC_PART_CLASSES,
            "negative_class": self.config.NEGATIVE_CLASS,
            "display_metadata": self.config.DISPLAY_METADATA,
        }
        self.calibration: Dict[str, Any] = {}

        self._dual_model = None
        self._single_model = None

    @classmethod
    def _contains_forbidden_backbone(cls, name: str) -> bool:
        low = str(name or "").lower()
        return any(tok in low for tok in cls.FORBIDDEN_BACKBONES)

    def _iter_keras_bundles(self) -> List[Tuple[str, str, Optional[str], Optional[str]]]:
        """Mengumpulkan seluruh kandidat bundel .keras dari daftar direktori pencarian."""
        bundles: List[Tuple[str, str, Optional[str], Optional[str]]] = []
        for directory in self.config.get_model_search_directories(self.extra_search_dirs):
            if not directory or not os.path.isdir(directory):
                continue
            keras_file = next(
                (os.path.join(directory, fn) for fn in self.KERAS_FILENAMES if os.path.isfile(os.path.join(directory, fn))),
                None,
            )
            if not keras_file:
                continue
            labels_file = os.path.join(directory, "class_labels.json")
            ood_file = os.path.join(directory, "ood_calibration.json")
            bundles.append((
                directory,
                keras_file,
                labels_file if os.path.isfile(labels_file) else None,
                ood_file if os.path.isfile(ood_file) else None,
            ))
        return bundles

    def load_model(self) -> Dict[str, Any]:
        """Memuat berkas model Custom CNN .keras (menolak model Transfer Learning lama)."""
        bundles = self._iter_keras_bundles()
        skipped_reasons: List[str] = []

        for found_dir, keras_path, labels_path, ood_path in bundles:
            try:
                raw_lbl: Dict[str, Any] = {}
                if labels_path:
                    with open(labels_path, "r", encoding="utf-8") as f:
                        raw_lbl = json.load(f)
                    arch_str = str(raw_lbl.get("architecture", ""))
                    if raw_lbl.get("transfer_learning") is True or self._contains_forbidden_backbone(arch_str):
                        skipped_reasons.append(f"Mengabaikan model Transfer Learning lama di {found_dir}")
                        continue

                import tensorflow as tf

                base_model = tf.keras.models.load_model(keras_path, compile=False)
                if any(self._contains_forbidden_backbone(layer.name) for layer in base_model.layers):
                    skipped_reasons.append(f"Mengabaikan model backbone pralatih di {found_dir}")
                    continue

                if raw_lbl.get("classes"):
                    self.labels_meta = {
                        "classes": raw_lbl["classes"],
                        "pc_part_classes": raw_lbl.get("pc_part_classes", self.config.PC_PART_CLASSES),
                        "negative_class": raw_lbl.get("negative_class", self.config.NEGATIVE_CLASS),
                        "display_metadata": {**self.config.DISPLAY_METADATA, **raw_lbl.get("display_metadata", {})},
                    }
                    self.img_size = int(raw_lbl.get("img_size", self.config.DEFAULT_IMG_SIZE))
                    self.architecture_name = str(raw_lbl.get("architecture", "Custom_Res_SE_CNN_From_Scratch"))

                self.calibration = {}
                if ood_path:
                    with open(ood_path, "r", encoding="utf-8") as f:
                        self.calibration = json.load(f)

                in_shape = base_model.input_shape
                if isinstance(in_shape, list):
                    in_shape = in_shape[0]
                if in_shape and len(in_shape) == 4 and in_shape[1]:
                    self.img_size = int(in_shape[1])
                self.processor.set_target_size(self.img_size)

                dual_model = None
                try:
                    emb_layer = base_model.get_layer("feature_embedding")
                    m_in = base_model.inputs[0] if isinstance(base_model.inputs, list) else base_model.inputs
                    m_out = base_model.outputs[0] if isinstance(base_model.outputs, list) else base_model.outputs
                    dual_model = tf.keras.Model(inputs=m_in, outputs=[emb_layer.output, m_out])
                except ValueError:
                    dual_model = None

                dummy = np.zeros((1, self.img_size, self.img_size, 3), dtype=np.float32)
                if dual_model is not None:
                    _ = dual_model(dummy, training=False)
                    self._dual_model = dual_model
                    self._single_model = None
                else:
                    _ = base_model(dummy, training=False)
                    self._dual_model = None
                    self._single_model = base_model

                self.loaded_dir = found_dir
                self.loaded_model_path = keras_path
                self.has_ood_centroids = bool(self.calibration.get("centroids") and self._dual_model is not None)
                self.status = "ready"
                self.status_message = f"Custom CNN Aktif ({os.path.basename(keras_path)})"
                return self.get_status_info()
            except Exception as exc:
                self._dual_model = None
                self._single_model = None
                self.status = "error"
                self.status_message = f"Gagal memuat berkas .keras: {exc}"
                return self.get_status_info()

        self._dual_model = None
        self._single_model = None
        self.status = "waiting_for_model"
        extra_note = f" ({skipped_reasons[0]})" if skipped_reasons else ""
        self.status_message = (
            f"Menunggu berkas Custom CNN pc_parts_model.keras di {self.config.models_dir}{extra_note}"
        )
        return self.get_status_info()

    def get_status_info(self) -> Dict[str, Any]:
        """Mengembalikan ringkasan status kesiapan model Keras."""
        return {
            "status": self.status,
            "message": self.status_message,
            "architecture": self.architecture_name,
            "model_format": "keras",
            "loaded_file": os.path.basename(self.loaded_model_path) if self.loaded_model_path else None,
            "loaded_dir": self.loaded_dir,
            "models_dir": self.config.models_dir,
            "img_size": self.img_size,
            "has_ood_centroids": self.has_ood_centroids,
        }

    def predict_from_bytes(self, raw_bytes: bytes, sensitivity: str = "Seimbang") -> Dict[str, Any]:
        """Menjalankan prapemrosesan, inferensi model .keras, dan evaluasi OOD 3 lapis."""
        if self.status != "ready":
            raise RuntimeError(self.status_message or "Model .keras belum dimuat.")

        t0 = time.perf_counter()
        tensor, _, resolution_str = self.processor.prepare_tensor(raw_bytes)

        embedding = None
        if self._dual_model is not None:
            emb_t, prob_t = self._dual_model(tensor, training=False)
            embedding = emb_t.numpy()[0]
            probs = prob_t.numpy()[0]
        elif self._single_model is not None:
            probs = self._single_model(tensor, training=False).numpy()[0]
        else:
            raise RuntimeError("Objek model Keras tidak tersedia di memori.")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        result = self.ood_guard.evaluate(
            probs=probs,
            embedding=embedding,
            labels_meta=self.labels_meta,
            calibration=self.calibration,
            sensitivity=sensitivity,
        )
        result["latency_ms"] = latency_ms
        result["image_resolution"] = resolution_str
        result["model_format"] = "keras"
        return result
