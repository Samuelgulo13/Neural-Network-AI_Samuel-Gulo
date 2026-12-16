"""
3-Layer Out-of-Distribution (OOD) Rejection Engine & Dual-Output Inference Service
for the 14 PC Components Classifier Web Application.
"""

import io
import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

DEFAULT_PC_CLASSES = [
    "cables",
    "case",
    "cpu",
    "gpu",
    "hdd",
    "headset",
    "keyboard",
    "microphone",
    "monitor",
    "motherboard",
    "mouse",
    "ram",
    "speakers",
    "webcam",
]

DEFAULT_DISPLAY_METADATA: Dict[str, Dict[str, str]] = {
    "cables": {
        "title": "Kabel Komputer (Cables)",
        "desc": "Kabel daya PSU, kabel data SATA, atau kabel konektor periferal dan internal PC.",
    },
    "case": {
        "title": "Casing Komputer (PC Case)",
        "desc": "Sasis pelindung tempat merakit motherboard, PSU, kartu grafis, dan sistem pendingin.",
    },
    "cpu": {
        "title": "Prosesor (CPU)",
        "desc": "Central Processing Unit, unit pemrosesan utama instruksi komputasi pada motherboard.",
    },
    "gpu": {
        "title": "Kartu Grafis (GPU / VGA Card)",
        "desc": "Graphics Processing Unit khusus pemrosesan visual, rendering 3D, dan komputasi paralel.",
    },
    "hdd": {
        "title": "Hard Disk Drive (HDD)",
        "desc": "Perangkat penyimpanan data magnetik berbasis piringan berputar berkapasitas besar.",
    },
    "headset": {
        "title": "Headset / Headphone",
        "desc": "Perangkat audio kepala untuk keluaran suara dan komunikasi mikrofon.",
    },
    "keyboard": {
        "title": "Papan Ketik (Keyboard)",
        "desc": "Perangkat input utama berbasis tombol mekanis maupun membran untuk pengetikan.",
    },
    "microphone": {
        "title": "Mikrofon (Microphone)",
        "desc": "Perangkat input penangkap gelombang suara untuk perekaman dan komunikasi.",
    },
    "monitor": {
        "title": "Monitor Komputer",
        "desc": "Layar penampil visual keluaran grafis dari sistem komputer.",
    },
    "motherboard": {
        "title": "Motherboard (Papan Induk)",
        "desc": "Papan sirkuit utama penghubung CPU, RAM, GPU, penyimpanan, dan seluruh periferal.",
    },
    "mouse": {
        "title": "Mouse Komputer",
        "desc": "Perangkat input penunjuk genggam untuk navigasi kursor pada antarmuka grafis.",
    },
    "ram": {
        "title": "Memori RAM (Random Access Memory)",
        "desc": "Keping memori kerja akses cepat sementara bagi sistem operasi dan aplikasi aktif.",
    },
    "speakers": {
        "title": "Speaker Komputer",
        "desc": "Perangkat pengeras suara eksternal untuk keluaran audio komputer.",
    },
    "webcam": {
        "title": "Kamera Web (Webcam)",
        "desc": "Kamera digital penangkap video langsung untuk konferensi dan pemindaian visual.",
    },
    "bukan_komponen": {
        "title": "Bukan Komponen Komputer",
        "desc": "Objek berada di luar kategori perangkat keras dan periferal komputer.",
    },
}


def l2_unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return arr
    return arr / norm


def evaluate_ood_decision(
    probs: np.ndarray,
    embedding: Optional[np.ndarray],
    labels_meta: Dict[str, Any],
    calibration: Optional[Dict[str, Any]] = None,
    sensitivity: str = "balanced",
) -> Dict[str, Any]:
    """
    Evaluates the 3-layer Out-of-Distribution guard to decide whether an input image
    is a genuine PC component or 'Bukan Komponen Komputer'.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p = np.clip(p, 0.0, None)
    p_sum = float(np.sum(p))
    if p_sum <= 0.0:
        p = np.ones_like(p) / max(1, len(p))
    else:
        p = p / p_sum

    classes: List[str] = list(labels_meta["classes"])
    neg_class: Optional[str] = labels_meta.get("negative_class", "bukan_komponen")
    display_meta: Dict[str, Dict[str, str]] = {
        **DEFAULT_DISPLAY_METADATA,
        **labels_meta.get("display_metadata", {}),
    }

    neg_idx: Optional[int] = classes.index(neg_class) if (neg_class and neg_class in classes) else None
    pc_indices: List[int] = [i for i in range(len(classes)) if i != neg_idx]

    cal = calibration or {}
    base_neg_max = float(cal.get("max_negative_prob", 0.35))
    base_min_conf = float(cal.get("default_min_confidence", 0.55))
    base_max_ent = float(cal.get("default_max_entropy", 0.65))

    mode = (sensitivity or "balanced").lower()
    if mode == "strict":
        max_neg_prob = max(0.18, base_neg_max - 0.10)
        min_confidence = min(0.88, base_min_conf + 0.12)
        max_entropy = max(0.32, base_max_ent - 0.12)
        sim_offset = 0.06
    elif mode == "relaxed":
        max_neg_prob = min(0.65, base_neg_max + 0.15)
        min_confidence = max(0.32, base_min_conf - 0.13)
        max_entropy = min(0.84, base_max_ent + 0.12)
        sim_offset = -0.07
    else:
        mode = "balanced"
        max_neg_prob = base_neg_max
        min_confidence = base_min_conf
        max_entropy = base_max_ent
        sim_offset = 0.0

    overall_top_idx = int(np.argmax(p))
    overall_top_class = classes[overall_top_idx]
    negative_prob = float(p[neg_idx]) if neg_idx is not None else 0.0

    best_pc_idx = max(pc_indices, key=lambda idx: float(p[idx]))
    best_pc_class = classes[best_pc_idx]
    best_pc_prob = float(p[best_pc_idx])

    # Normalized Shannon entropy in [0.0, 1.0]
    denom = math.log(max(2, len(p)))
    entropy_val = -float(np.sum(p * np.log(np.maximum(p, 1e-12)))) / denom
    entropy_val = float(np.clip(entropy_val, 0.0, 1.0))

    # Layer 1: Explicit Negative Class Detector
    if neg_idx is not None:
        layer1_passed = (overall_top_class != neg_class) and (negative_prob < max_neg_prob)
    else:
        layer1_passed = True

    # Layer 2: L2 Feature Embedding Cosine Similarity against Class Centroid
    centroids = cal.get("centroids") or {}
    sim_thresholds = cal.get("similarity_thresholds") or {}
    cosine_sim: Optional[float] = None
    sim_threshold: Optional[float] = None

    if embedding is not None and best_pc_class in centroids:
        emb_u = l2_unit(embedding)
        cent_u = l2_unit(np.asarray(centroids[best_pc_class], dtype=np.float32))
        if len(emb_u) == len(cent_u) and len(emb_u) > 0:
            cosine_sim = float(np.dot(emb_u, cent_u))
            raw_thr = float(sim_thresholds.get(best_pc_class, 0.58))
            sim_threshold = float(np.clip(raw_thr + sim_offset, 0.25, 0.92))
            layer2_passed = cosine_sim >= sim_threshold
        else:
            layer2_passed = True
    else:
        layer2_passed = True

    # Layer 3: Minimum Confidence & Maximum Entropy Gate
    conf_passed = best_pc_prob >= min_confidence
    entropy_passed = entropy_val <= max_entropy
    layer3_passed = conf_passed and entropy_passed

    is_pc_part = bool(layer1_passed and layer2_passed and layer3_passed)

    # Top-5 PC component candidates (excluding negative class for clean component ranking, plus raw probs)
    ranked_pc = sorted(pc_indices, key=lambda idx: float(p[idx]), reverse=True)[:5]
    top_predictions = [
        {
            "class_key": classes[idx],
            "title": display_meta.get(classes[idx], {"title": classes[idx]})["title"],
            "probability": round(float(p[idx]), 5),
        }
        for idx in ranked_pc
    ]

    ood_checks = {
        "layer1_negative_class": {
            "passed": layer1_passed,
            "negative_probability": round(negative_prob, 4),
            "max_allowed": round(max_neg_prob, 4),
            "label": "Filter Kelas Penolak (bukan_komponen)",
        },
        "layer2_embedding_similarity": {
            "passed": layer2_passed,
            "cosine_similarity": round(cosine_sim, 4) if cosine_sim is not None else None,
            "min_required": round(sim_threshold, 4) if sim_threshold is not None else None,
            "label": "Kemiripan Fitur Visual (Cosine Similarity)",
        },
        "layer3_confidence_entropy": {
            "passed": layer3_passed,
            "confidence": round(best_pc_prob, 4),
            "min_confidence": round(min_confidence, 4),
            "normalized_entropy": round(entropy_val, 4),
            "max_entropy": round(max_entropy, 4),
            "label": "Ambang Keyakinan & Kepastian Distribusi",
        },
    }

    if not is_pc_part:
        if not layer1_passed:
            reason = (
                f"Objek terdeteksi berada di luar perangkat keras komputer "
                f"(skor bukan_komponen {negative_prob * 100:.1f}% melewati batas {max_neg_prob * 100:.1f}%)."
            )
            rejected_by = "Lapis 1: Kelas Penolak Objek Umum"
        elif not layer2_passed and cosine_sim is not None and sim_threshold is not None:
            reason = (
                f"Ciri struktur visual objek tidak cocok dengan profil komponen komputer "
                f"(kemiripan fitur {cosine_sim * 100:.1f}%, di bawah ambang {sim_threshold * 100:.1f}%)."
            )
            rejected_by = "Lapis 2: Ketidakcocokan Vektor Fitur Visual"
        elif not conf_passed:
            reason = (
                f"Tingkat keyakinan deteksi terlalu rendah ({best_pc_prob * 100:.1f}%, "
                f"minimal {min_confidence * 100:.1f}%) sehingga ditolak sebagai komponen komputer."
            )
            rejected_by = "Lapis 3: Keyakinan di Bawah Ambang Minimum"
        else:
            reason = (
                f"Pola gambar terlalu ambigu di antara banyak kelas "
                f"(entropi distribusi {entropy_val * 100:.1f}% melebihi batas {max_entropy * 100:.1f}%)."
            )
            rejected_by = "Lapis 3: Ketidakpastian Entropi Tinggi"

        return {
            "is_pc_part": False,
            "sensitivity": mode,
            "verdict_title": "Bukan Komponen Komputer",
            "verdict_reason": reason,
            "rejected_by": rejected_by,
            "predicted_class": None,
            "closest_candidate": best_pc_class,
            "display_name": "Bukan Komponen Komputer",
            "description": "Gambar atau objek di depan kamera tidak dikenali sebagai salah satu dari 14 komponen komputer.",
            "confidence": round(best_pc_prob, 5),
            "negative_probability": round(negative_prob, 5),
            "cosine_similarity": round(cosine_sim, 5) if cosine_sim is not None else None,
            "similarity_threshold": round(sim_threshold, 5) if sim_threshold is not None else None,
            "normalized_entropy": round(entropy_val, 5),
            "ood_checks": ood_checks,
            "top_predictions": top_predictions,
        }

    meta_entry = display_meta.get(
        best_pc_class,
        {"title": best_pc_class.upper(), "desc": "Komponen perangkat keras komputer."},
    )
    return {
        "is_pc_part": True,
        "sensitivity": mode,
        "verdict_title": meta_entry["title"],
        "verdict_reason": "Objek terverifikasi lolos seluruh 3 lapis pemeriksaan fitur perangkat keras komputer.",
        "rejected_by": None,
        "predicted_class": best_pc_class,
        "closest_candidate": best_pc_class,
        "display_name": meta_entry["title"],
        "description": meta_entry["desc"],
        "confidence": round(best_pc_prob, 5),
        "negative_probability": round(negative_prob, 5),
        "cosine_similarity": round(cosine_sim, 5) if cosine_sim is not None else None,
        "similarity_threshold": round(sim_threshold, 5) if sim_threshold is not None else None,
        "normalized_entropy": round(entropy_val, 5),
        "ood_checks": ood_checks,
        "top_predictions": top_predictions,
    }


class PCComponentInferenceService:
    """
    Manages model discovery, asynchronous TensorFlow/TFLite warmup, hot-reloading,
    image decoding/preprocessing, and 3-layer OOD evaluation.
    """

    def __init__(
        self,
        base_dir: str,
        extra_search_dirs: Optional[List[str]] = None,
        async_load: bool = True,
    ):
        self.base_dir = os.path.abspath(base_dir)
        self.models_dir = os.path.join(self.base_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)

        default_dirs = [
            self.models_dir,
            os.path.join(self.models_dir, "Output_AI_PC_Parts"),
            os.path.join(self.base_dir, "Output_AI_PC_Parts"),
            self.base_dir,
        ]
        if extra_search_dirs is None:
            drive_sync_dir = r"G:\My Drive\Output_AI_PC_Parts"
            default_dirs.append(drive_sync_dir)
        else:
            default_dirs.extend(extra_search_dirs)

        self.search_dirs = default_dirs
        self._lock = threading.Lock()

        self.status: str = "loading"
        self.status_message: str = "Memulai pemindaian berkas model..."
        self.engine_type: Optional[str] = None
        self.loaded_dir: Optional[str] = None
        self.loaded_model_file: Optional[str] = None
        self.has_ood_centroids: bool = False
        self.img_size: int = 224
        self.embedding_dim: int = 256
        self.labels_meta: Dict[str, Any] = {
            "classes": sorted(DEFAULT_PC_CLASSES + ["bukan_komponen"]),
            "pc_part_classes": DEFAULT_PC_CLASSES,
            "negative_class": "bukan_komponen",
            "display_metadata": DEFAULT_DISPLAY_METADATA,
        }
        self.calibration: Dict[str, Any] = {}

        # Runtime handles
        self._tflite_interpreter = None
        self._tflite_input_idx: Optional[int] = None
        self._tflite_probs_idx: Optional[int] = None
        self._tflite_emb_idx: Optional[int] = None
        self._keras_dual_model = None
        self._keras_single_model = None

        if async_load:
            t = threading.Thread(target=self.reload_models, daemon=True)
            t.start()
        else:
            self.reload_models()

    def _find_artifact_bundle(self) -> Optional[Tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]]:
        tflite_names = ["pc_parts_model.tflite", "model.tflite"]
        keras_names = ["pc_parts_model.keras", "best_pc_parts_model.keras", "best_model.keras"]
        label_names = ["class_labels.json", "class_indices.json"]
        ood_names = ["ood_calibration.json"]

        for d in self.search_dirs:
            if not d or not os.path.isdir(d):
                continue
            tf_path = next((os.path.join(d, n) for n in tflite_names if os.path.isfile(os.path.join(d, n))), None)
            kr_path = next((os.path.join(d, n) for n in keras_names if os.path.isfile(os.path.join(d, n))), None)
            if not tf_path and not kr_path:
                continue
            lb_path = next((os.path.join(d, n) for n in label_names if os.path.isfile(os.path.join(d, n))), None)
            od_path = next((os.path.join(d, n) for n in ood_names if os.path.isfile(os.path.join(d, n))), None)
            return (d, tf_path, kr_path, lb_path, od_path)
        return None

    @staticmethod
    def _parse_labels_file(lb_path: Optional[str]) -> Dict[str, Any]:
        if not lb_path or not os.path.isfile(lb_path):
            return {
                "classes": sorted(DEFAULT_PC_CLASSES + ["bukan_komponen"]),
                "pc_part_classes": DEFAULT_PC_CLASSES,
                "negative_class": "bukan_komponen",
                "img_size": 224,
                "embedding_dim": 256,
                "display_metadata": DEFAULT_DISPLAY_METADATA,
            }
        with open(lb_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if "classes" in raw and isinstance(raw["classes"], list):
            classes = list(raw["classes"])
            neg_cls = raw.get("negative_class", "bukan_komponen" if "bukan_komponen" in classes else None)
            return {
                "classes": classes,
                "pc_part_classes": raw.get("pc_part_classes", [c for c in classes if c != neg_cls]),
                "negative_class": neg_cls,
                "img_size": int(raw.get("img_size", 224)),
                "embedding_dim": int(raw.get("embedding_dim", 256)),
                "display_metadata": {**DEFAULT_DISPLAY_METADATA, **raw.get("display_metadata", {})},
            }

        # Fallback dictionary format {"cables": 0, ...} or {"0": "cables", ...}
        first_val = next(iter(raw.values()))
        if isinstance(first_val, int):
            idx_to_cls = {int(v): str(k) for k, v in raw.items()}
        else:
            idx_to_cls = {int(k): str(v) for k, v in raw.items()}
        classes = [idx_to_cls[i] for i in range(len(idx_to_cls))]
        neg_cls = "bukan_komponen" if "bukan_komponen" in classes else None
        return {
            "classes": classes,
            "pc_part_classes": [c for c in classes if c != neg_cls],
            "negative_class": neg_cls,
            "img_size": 224,
            "embedding_dim": 256,
            "display_metadata": DEFAULT_DISPLAY_METADATA,
        }

    def reload_models(self) -> Dict[str, Any]:
        self.status = "loading"
        self.status_message = "Memindai dan memuat model AI..."

        bundle = self._find_artifact_bundle()
        if bundle is None:
            with self._lock:
                self._tflite_interpreter = None
                self._keras_dual_model = None
                self._keras_single_model = None
                self.engine_type = None
                self.loaded_dir = None
                self.loaded_model_file = None
                self.has_ood_centroids = False
                self.status = "waiting_for_model"
                self.status_message = (
                    f"Menunggu berkas model hasil Google Colab diletakkan di folder: {self.models_dir}"
                )
            return self.get_health()

        found_dir, tf_path, kr_path, lb_path, od_path = bundle
        labels_meta = self._parse_labels_file(lb_path)
        calibration: Dict[str, Any] = {}
        if od_path and os.path.isfile(od_path):
            with open(od_path, "r", encoding="utf-8") as f:
                calibration = json.load(f)

        img_size = int(labels_meta.get("img_size", 224))
        emb_dim = int(calibration.get("embedding_dim", labels_meta.get("embedding_dim", 256)))
        num_classes = len(labels_meta["classes"])

        import tensorflow as tf

        # Try TFLite first for ~15ms fast inference if dual-output (or if no keras file exists)
        loaded_ok = False
        last_err = None

        if tf_path:
            try:
                with open(tf_path, "rb") as f:
                    tflite_content = f.read()
                interp = tf.lite.Interpreter(model_content=tflite_content)
                interp.allocate_tensors()
                in_details = interp.get_input_details()
                out_details = interp.get_output_details()

                in_idx = in_details[0]["index"]
                in_shape = in_details[0]["shape"]
                if len(in_shape) == 4 and int(in_shape[1]) > 0:
                    img_size = int(in_shape[1])

                probs_idx = None
                emb_idx = None
                for od in out_details:
                    last_dim = int(od["shape"][-1])
                    if last_dim == num_classes and probs_idx is None:
                        probs_idx = od["index"]
                    elif last_dim == emb_dim and emb_idx is None:
                        emb_idx = od["index"]

                if probs_idx is None and len(out_details) == 1:
                    probs_idx = out_details[0]["index"]

                # If calibration requires embedding centroids, ensure TFLite has emb_idx or prefer Keras if Keras has it
                if probs_idx is not None and (emb_idx is not None or not calibration.get("centroids") or not kr_path):
                    dummy = np.zeros((1, img_size, img_size, 3), dtype=np.float32)
                    interp.set_tensor(in_idx, dummy)
                    interp.invoke()
                    _ = interp.get_tensor(probs_idx)

                    with self._lock:
                        self._tflite_interpreter = interp
                        self._tflite_input_idx = in_idx
                        self._tflite_probs_idx = probs_idx
                        self._tflite_emb_idx = emb_idx
                        self._keras_dual_model = None
                        self._keras_single_model = None
                        self.labels_meta = labels_meta
                        self.calibration = calibration
                        self.img_size = img_size
                        self.embedding_dim = emb_dim
                        self.engine_type = "tflite_dual" if emb_idx is not None else "tflite"
                        self.loaded_dir = found_dir
                        self.loaded_model_file = os.path.basename(tf_path)
                        self.has_ood_centroids = bool(calibration.get("centroids") and emb_idx is not None)
                        self.status = "ready"
                        self.status_message = f"Model TFLite aktif ({self.loaded_model_file})"
                    loaded_ok = True
            except Exception as exc:
                last_err = str(exc)

        if not loaded_ok and kr_path:
            try:
                base_model = tf.keras.models.load_model(kr_path, compile=False)
                in_shape = base_model.input_shape
                if isinstance(in_shape, list):
                    in_shape = in_shape[0]
                if in_shape and len(in_shape) == 4 and in_shape[1]:
                    img_size = int(in_shape[1])

                dual_model = None
                try:
                    emb_layer = base_model.get_layer("feature_embedding")
                    m_in = base_model.inputs[0] if isinstance(base_model.inputs, list) else base_model.inputs
                    m_out = base_model.outputs[0] if isinstance(base_model.outputs, list) else base_model.outputs
                    dual_model = tf.keras.Model(
                        inputs=m_in,
                        outputs=[emb_layer.output, m_out],
                    )
                except ValueError:
                    dual_model = None

                dummy = np.zeros((1, img_size, img_size, 3), dtype=np.float32)
                if dual_model is not None:
                    _ = dual_model(dummy, training=False)
                else:
                    _ = base_model(dummy, training=False)

                with self._lock:
                    self._tflite_interpreter = None
                    self._keras_dual_model = dual_model
                    self._keras_single_model = None if dual_model is not None else base_model
                    self.labels_meta = labels_meta
                    self.calibration = calibration
                    self.img_size = img_size
                    self.embedding_dim = emb_dim
                    self.engine_type = "keras_dual" if dual_model is not None else "keras"
                    self.loaded_dir = found_dir
                    self.loaded_model_file = os.path.basename(kr_path)
                    self.has_ood_centroids = bool(calibration.get("centroids") and dual_model is not None)
                    self.status = "ready"
                    self.status_message = f"Model Keras 3 aktif ({self.loaded_model_file})"
                loaded_ok = True
            except Exception as exc:
                last_err = str(exc)

        if not loaded_ok:
            with self._lock:
                self.status = "error"
                self.status_message = f"Gagal memuat berkas model: {last_err}"

        return self.get_health()

    def get_health(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "message": self.status_message,
            "engine": self.engine_type,
            "loaded_model_file": self.loaded_model_file,
            "loaded_dir": self.loaded_dir,
            "models_dir": self.models_dir,
            "img_size": self.img_size,
            "has_ood_centroids": self.has_ood_centroids,
            "pc_part_classes": self.labels_meta.get("pc_part_classes", DEFAULT_PC_CLASSES),
            "negative_class": self.labels_meta.get("negative_class"),
        }

    def predict_image_bytes(self, raw_bytes: bytes, sensitivity: str = "balanced") -> Dict[str, Any]:
        if not raw_bytes:
            raise ValueError("Data gambar kosong.")

        try:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img.load()
        except Exception as exc:
            raise ValueError(f"Berkas bukan format gambar yang valid atau rusak: {exc}") from exc

        if self.status == "loading":
            raise RuntimeError("Mesin AI masih dalam proses inisialisasi. Tunggu beberapa detik lalu coba lagi.")
        if self.status != "ready":
            raise RuntimeError(
                f"Model AI belum tersedia ({self.status_message}). "
                f"Unduh pc_parts_model.keras / pc_parts_model.tflite, class_labels.json, dan ood_calibration.json "
                f"dari Google Colab lalu letakkan di {self.models_dir}."
            )

        t0 = time.perf_counter()
        img_rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
        orig_w, orig_h = img_rgb.size

        with self._lock:
            target_sz = self.img_size
            img_resized = img_rgb.resize((target_sz, target_sz), Image.Resampling.BILINEAR)
            tensor = np.expand_dims(np.asarray(img_resized, dtype=np.float32), axis=0)

            embedding: Optional[np.ndarray] = None
            if self._tflite_interpreter is not None:
                self._tflite_interpreter.set_tensor(self._tflite_input_idx, tensor)
                self._tflite_interpreter.invoke()
                probs = np.asarray(self._tflite_interpreter.get_tensor(self._tflite_probs_idx)[0], dtype=np.float32)
                if self._tflite_emb_idx is not None:
                    embedding = np.asarray(self._tflite_interpreter.get_tensor(self._tflite_emb_idx)[0], dtype=np.float32)
            elif self._keras_dual_model is not None:
                emb_t, prob_t = self._keras_dual_model(tensor, training=False)
                embedding = emb_t.numpy()[0]
                probs = prob_t.numpy()[0]
            elif self._keras_single_model is not None:
                probs = self._keras_single_model(tensor, training=False).numpy()[0]
            else:
                raise RuntimeError("Tidak ada model aktif di memori.")

            labels_meta = self.labels_meta
            calibration = self.calibration
            engine_name = self.engine_type

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        decision = evaluate_ood_decision(
            probs=probs,
            embedding=embedding,
            labels_meta=labels_meta,
            calibration=calibration,
            sensitivity=sensitivity,
        )
        decision["latency_ms"] = latency_ms
        decision["engine"] = engine_name
        decision["image_resolution"] = f"{orig_w}x{orig_h}"
        return decision
