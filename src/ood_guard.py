"""
Modul Pertahanan Penolak Objek Asing 3 Lapis (`OODSecurityGuard`).
Mengevaluasi keluaran probabilitas dan vektor fitur 256 dimensi dari model Keras
untuk memisahkan 14 komponen komputer dari objek asing ('Bukan Komponen Komputer').
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import AppConfig


class OODSecurityGuard:
    """Melaksanakan audit 3 lapis Out-of-Distribution (OOD) pada hasil inferensi AI."""

    SENSITIVITY_MAP = {
        "Ketat": "strict",
        "Seimbang": "balanced",
        "Longgar": "relaxed",
        "strict": "strict",
        "balanced": "balanced",
        "relaxed": "relaxed",
    }

    @staticmethod
    def normalize_l2(vec: np.ndarray) -> np.ndarray:
        """Menormalisasi vektor fitur ke panjang satuan L2."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        return arr if norm < 1e-8 else (arr / norm)

    def _resolve_thresholds(self, calibration: Dict[str, Any], sensitivity: str) -> Dict[str, float]:
        base_neg = float(calibration.get("max_negative_prob", 0.35))
        base_conf = float(calibration.get("default_min_confidence", 0.55))
        base_ent = float(calibration.get("default_max_entropy", 0.65))

        mode = self.SENSITIVITY_MAP.get(sensitivity, "balanced")
        if mode == "strict":
            return {
                "mode": mode,
                "max_neg": max(0.18, base_neg - 0.10),
                "min_conf": min(0.88, base_conf + 0.12),
                "max_ent": max(0.32, base_ent - 0.12),
                "sim_offset": 0.06,
            }
        if mode == "relaxed":
            return {
                "mode": mode,
                "max_neg": min(0.65, base_neg + 0.15),
                "min_conf": max(0.32, base_conf - 0.13),
                "max_ent": min(0.84, base_ent + 0.12),
                "sim_offset": -0.07,
            }
        return {
            "mode": "balanced",
            "max_neg": base_neg,
            "min_conf": base_conf,
            "max_ent": base_ent,
            "sim_offset": 0.0,
        }

    def evaluate(
        self,
        probs: np.ndarray,
        embedding: Optional[np.ndarray],
        labels_meta: Dict[str, Any],
        calibration: Optional[Dict[str, Any]] = None,
        sensitivity: str = "balanced",
    ) -> Dict[str, Any]:
        """Menjalankan keputusan 3 lapis untuk menentukan status komponen vs Bukan Komponen."""
        p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, None)
        p_sum = float(np.sum(p))
        p = (np.ones_like(p) / max(1, len(p))) if p_sum <= 0.0 else (p / p_sum)

        classes: List[str] = list(labels_meta["classes"])
        neg_cls: Optional[str] = labels_meta.get("negative_class", AppConfig.NEGATIVE_CLASS)
        display_meta = {**AppConfig.DISPLAY_METADATA, **labels_meta.get("display_metadata", {})}

        neg_idx = classes.index(neg_cls) if (neg_cls and neg_cls in classes) else None
        pc_indices = [i for i in range(len(classes)) if i != neg_idx]

        cal = calibration or {}
        thr = self._resolve_thresholds(cal, sensitivity)

        overall_top_class = classes[int(np.argmax(p))]
        neg_prob = float(p[neg_idx]) if neg_idx is not None else 0.0

        best_pc_idx = max(pc_indices, key=lambda idx: float(p[idx]))
        best_pc_class = classes[best_pc_idx]
        best_pc_prob = float(p[best_pc_idx])

        entropy_val = -float(np.sum(p * np.log(np.maximum(p, 1e-12)))) / math.log(max(2, len(p)))
        entropy_val = float(np.clip(entropy_val, 0.0, 1.0))

        # Lapis 1: Kelas pembatas bukan_komponen
        layer1_ok = True if neg_idx is None else (
            overall_top_class != neg_cls and neg_prob < thr["max_neg"]
        )

        # Lapis 2: Cosine Similarity terhadap centroid L2 kelas komponen
        centroids = cal.get("centroids") or {}
        sim_map = cal.get("similarity_thresholds") or {}
        cos_sim: Optional[float] = None
        sim_req: Optional[float] = None
        layer2_ok = True

        if embedding is not None and best_pc_class in centroids:
            emb_u = self.normalize_l2(embedding)
            cen_u = self.normalize_l2(np.asarray(centroids[best_pc_class], dtype=np.float32))
            if len(emb_u) == len(cen_u) and len(emb_u) > 0:
                cos_sim = float(np.dot(emb_u, cen_u))
                sim_req = float(np.clip(float(sim_map.get(best_pc_class, 0.52)) + thr["sim_offset"], 0.25, 0.92))
                layer2_ok = cos_sim >= sim_req

        # Lapis 3: Ambang keyakinan & sebaran entropi
        conf_ok = best_pc_prob >= thr["min_conf"]
        ent_ok = entropy_val <= thr["max_ent"]
        layer3_ok = conf_ok and ent_ok

        is_pc_part = bool(layer1_ok and layer2_ok and layer3_ok)

        ranked_pc = sorted(pc_indices, key=lambda idx: float(p[idx]), reverse=True)[:5]
        top_predictions = [
            {
                "class_key": classes[i],
                "title": display_meta.get(classes[i], {"title": classes[i]})["title"],
                "probability": round(float(p[i]), 5),
            }
            for i in ranked_pc
        ]

        ood_checks = {
            "layer1": {
                "passed": layer1_ok,
                "neg_prob": round(neg_prob, 4),
                "max_neg": round(thr["max_neg"], 4),
                "title": "Lapis 1: Detektor Kelas Pembatas (bukan_komponen)",
            },
            "layer2": {
                "passed": layer2_ok,
                "cos_sim": round(cos_sim, 4) if cos_sim is not None else None,
                "min_sim": round(sim_req, 4) if sim_req is not None else None,
                "title": "Lapis 2: Kemiripan Struktur Fitur (Cosine Similarity)",
            },
            "layer3": {
                "passed": layer3_ok,
                "conf": round(best_pc_prob, 4),
                "min_conf": round(thr["min_conf"], 4),
                "entropy": round(entropy_val, 4),
                "max_entropy": round(thr["max_ent"], 4),
                "title": "Lapis 3: Ambang Keyakinan & Kepastian Entropi",
            },
        }

        if not is_pc_part:
            reason, rejected_by = self._build_rejection_message(
                layer1_ok, layer2_ok, conf_ok, neg_prob, cos_sim, sim_req, best_pc_prob, entropy_val, thr
            )
            return {
                "is_pc_part": False,
                "sensitivity": thr["mode"],
                "verdict_title": "Bukan Komponen Komputer",
                "verdict_reason": reason,
                "rejected_by": rejected_by,
                "predicted_class": None,
                "display_name": "Bukan Komponen Komputer",
                "description": "Gambar atau objek di depan kamera tidak dikenali sebagai salah satu dari 14 komponen komputer.",
                "confidence": round(best_pc_prob, 5),
                "negative_probability": round(neg_prob, 5),
                "cosine_similarity": round(cos_sim, 5) if cos_sim is not None else None,
                "similarity_threshold": round(sim_req, 5) if sim_req is not None else None,
                "normalized_entropy": round(entropy_val, 5),
                "ood_checks": ood_checks,
                "top_predictions": top_predictions,
            }

        info = display_meta.get(best_pc_class, {"title": best_pc_class.upper(), "desc": "Komponen komputer."})
        return {
            "is_pc_part": True,
            "sensitivity": thr["mode"],
            "verdict_title": info["title"],
            "verdict_reason": "Objek terverifikasi lolos seluruh 3 lapis pemeriksaan fitur perangkat keras komputer.",
            "rejected_by": None,
            "predicted_class": best_pc_class,
            "display_name": info["title"],
            "description": info["desc"],
            "confidence": round(best_pc_prob, 5),
            "negative_probability": round(neg_prob, 5),
            "cosine_similarity": round(cos_sim, 5) if cos_sim is not None else None,
            "similarity_threshold": round(sim_req, 5) if sim_req is not None else None,
            "normalized_entropy": round(entropy_val, 5),
            "ood_checks": ood_checks,
            "top_predictions": top_predictions,
        }

    @staticmethod
    def _build_rejection_message(l1_ok, l2_ok, conf_ok, neg_p, cos_s, sim_r, best_p, ent_v, thr):
        if not l1_ok:
            return (
                f"Objek terdeteksi berada di luar perangkat keras komputer "
                f"(skor bukan_komponen {neg_p * 100:.1f}% melewati batas {thr['max_neg'] * 100:.1f}%).",
                "Lapis 1: Kelas Pembatas Bukan Komponen",
            )
        if not l2_ok and cos_s is not None and sim_r is not None:
            return (
                f"Ciri struktur visual objek tidak cocok dengan profil komponen komputer "
                f"(kemiripan fitur {cos_s * 100:.1f}%, di bawah ambang {sim_r * 100:.1f}%).",
                "Lapis 2: Ketidakcocokan Vektor Fitur Visual",
            )
        if not conf_ok:
            return (
                f"Tingkat keyakinan deteksi terlalu rendah ({best_p * 100:.1f}%, "
                f"minimal {thr['min_conf'] * 100:.1f}%) sehingga ditolak sebagai komponen komputer.",
                "Lapis 3: Keyakinan di Bawah Ambang Minimum",
            )
        return (
            f"Pola gambar terlalu ambigu di antara banyak kelas "
            f"(entropi distribusi {ent_v * 100:.1f}% melebihi batas {thr['max_ent'] * 100:.1f}%).",
            "Lapis 3: Ketidakpastian Entropi Tinggi",
        )
