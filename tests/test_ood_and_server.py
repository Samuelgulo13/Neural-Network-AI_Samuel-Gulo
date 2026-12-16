"""
Unit & Integration Tests for 3-Layer OOD Decision Logic, Keras 3 / TFLite Dual-Output Loading,
and HTTP REST API Endpoints (GET /api/health, POST /api/predict, POST /api/reload).
"""

import base64
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

sys.path.insert(0, r"d:\PC Parts AI")
from ood_engine import (
    DEFAULT_DISPLAY_METADATA,
    DEFAULT_PC_CLASSES,
    PCComponentInferenceService,
    evaluate_ood_decision,
    l2_unit,
)
from server import create_request_handler


def make_test_labels_meta():
    classes = sorted(DEFAULT_PC_CLASSES + ["bukan_komponen"])
    return {
        "classes": classes,
        "pc_part_classes": DEFAULT_PC_CLASSES,
        "negative_class": "bukan_komponen",
        "img_size": 224,
        "embedding_dim": 256,
        "display_metadata": DEFAULT_DISPLAY_METADATA,
    }


def make_test_calibration(classes):
    rng = np.random.default_rng(123)
    centroids = {}
    thresholds = {}
    for idx, cls_name in enumerate(DEFAULT_PC_CLASSES):
        vec = np.zeros(256, dtype=np.float32)
        vec[idx * 10 : (idx + 1) * 10] = 1.0
        vec += rng.normal(0, 0.02, size=256).astype(np.float32)
        centroids[cls_name] = l2_unit(vec).tolist()
        thresholds[cls_name] = 0.65
    return {
        "embedding_dim": 256,
        "negative_class": "bukan_komponen",
        "max_negative_prob": 0.35,
        "default_min_confidence": 0.55,
        "default_max_entropy": 0.65,
        "centroids": centroids,
        "similarity_thresholds": thresholds,
    }


class TestOODDecisionLogic(unittest.TestCase):
    def setUp(self):
        self.meta = make_test_labels_meta()
        self.classes = self.meta["classes"]
        self.cal = make_test_calibration(self.classes)

    def test_valid_pc_component_passes_all_three_layers(self):
        gpu_idx = self.classes.index("gpu")
        probs = np.full(len(self.classes), 0.01, dtype=np.float32)
        probs[gpu_idx] = 0.86
        emb = np.array(self.cal["centroids"]["gpu"], dtype=np.float32)

        res = evaluate_ood_decision(probs, emb, self.meta, self.cal, sensitivity="balanced")
        self.assertTrue(res["is_pc_part"])
        self.assertEqual(res["predicted_class"], "gpu")
        self.assertIn("GPU", res["display_name"])
        self.assertTrue(res["ood_checks"]["layer1_negative_class"]["passed"])
        self.assertTrue(res["ood_checks"]["layer2_embedding_similarity"]["passed"])
        self.assertTrue(res["ood_checks"]["layer3_confidence_entropy"]["passed"])

    def test_layer1_rejects_when_bukan_komponen_wins_or_exceeds_threshold(self):
        neg_idx = self.classes.index("bukan_komponen")
        cpu_idx = self.classes.index("cpu")
        probs = np.full(len(self.classes), 0.01, dtype=np.float32)
        probs[cpu_idx] = 0.52
        probs[neg_idx] = 0.38  # exceeds 0.35 threshold even though cpu is 0.52
        emb = np.array(self.cal["centroids"]["cpu"], dtype=np.float32)

        res = evaluate_ood_decision(probs, emb, self.meta, self.cal, sensitivity="balanced")
        self.assertFalse(res["is_pc_part"])
        self.assertEqual(res["verdict_title"], "Bukan Komponen Komputer")
        self.assertIsNone(res["predicted_class"])
        self.assertFalse(res["ood_checks"]["layer1_negative_class"]["passed"])

    def test_layer2_rejects_high_softmax_foreign_object_with_mismatched_embedding(self):
        # Simulates classic Softmax overconfidence on a random mug/face whose embedding is orthogonal to 'case'
        case_idx = self.classes.index("case")
        probs = np.full(len(self.classes), 0.005, dtype=np.float32)
        probs[case_idx] = 0.92
        orthogonal_emb = np.zeros(256, dtype=np.float32)
        orthogonal_emb[245:255] = 1.0

        res = evaluate_ood_decision(probs, orthogonal_emb, self.meta, self.cal, sensitivity="balanced")
        self.assertFalse(res["is_pc_part"])
        self.assertEqual(res["verdict_title"], "Bukan Komponen Komputer")
        self.assertTrue(res["ood_checks"]["layer1_negative_class"]["passed"])
        self.assertFalse(res["ood_checks"]["layer2_embedding_similarity"]["passed"])

    def test_layer3_rejects_high_entropy_ambiguous_prediction(self):
        # Uniform-ish distribution across all classes -> high entropy & low confidence
        probs = np.ones(len(self.classes), dtype=np.float32) / len(self.classes)
        ram_emb = np.array(self.cal["centroids"]["ram"], dtype=np.float32)

        res = evaluate_ood_decision(probs, ram_emb, self.meta, self.cal, sensitivity="balanced")
        self.assertFalse(res["is_pc_part"])
        self.assertEqual(res["verdict_title"], "Bukan Komponen Komputer")
        self.assertFalse(res["ood_checks"]["layer3_confidence_entropy"]["passed"])

    def test_sensitivity_modes_shift_thresholds_consistently(self):
        mouse_idx = self.classes.index("mouse")
        rem_prob = (1.0 - 0.50) / (len(self.classes) - 1)
        probs = np.full(len(self.classes), rem_prob, dtype=np.float32)
        probs[mouse_idx] = 0.50  # Exact normalized probability 0.50 (< balanced 0.55, >= relaxed 0.42)
        emb = np.array(self.cal["centroids"]["mouse"], dtype=np.float32)

        res_strict = evaluate_ood_decision(probs, emb, self.meta, self.cal, sensitivity="strict")
        res_balanced = evaluate_ood_decision(probs, emb, self.meta, self.cal, sensitivity="balanced")
        res_relaxed = evaluate_ood_decision(probs, emb, self.meta, self.cal, sensitivity="relaxed")

        self.assertFalse(res_strict["is_pc_part"])
        self.assertFalse(res_balanced["is_pc_part"])
        self.assertTrue(res_relaxed["is_pc_part"])


class TestServerAndRealKerasTFLiteIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="pc_parts_server_test_")
        cls.models_dir = os.path.join(cls.tmpdir, "models")
        os.makedirs(cls.models_dir, exist_ok=True)

        # Start server initially WITHOUT models to verify graceful 'waiting_for_model' state
        cls.service = PCComponentInferenceService(
            base_dir=cls.tmpdir,
            extra_search_dirs=[],
            async_load=False,
        )
        handler = create_request_handler(cls.service)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _http_json(self, method: str, path: str, payload: dict = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            try:
                body = json.loads(err.read().decode("utf-8"))
                return err.code, body
            finally:
                err.close()

    def test_01_waiting_for_model_before_artifacts_exist(self):
        code, health = self._http_json("GET", "/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "waiting_for_model")

        # Sending an image while waiting_for_model returns clean HTTP 503 JSON (no server crash!)
        img_buf = io.BytesIO()
        Image.new("RGB", (100, 100), (120, 130, 140)).save(img_buf, format="JPEG")
        b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
        p_code, p_body = self._http_json("POST", "/api/predict", {"image": f"data:image/jpeg;base64,{b64}"})
        self.assertEqual(p_code, 503)
        self.assertIn("error", p_body)

    def test_02_real_keras3_and_dual_tflite_export_hot_reload_and_predict(self):
        import tensorflow as tf

        meta = make_test_labels_meta()
        classes = meta["classes"]
        num_classes = len(classes)

        # Build exact same functional output signature as Colab Stage 6 & 11
        inp = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32, name="image_input")
        x = tf.keras.layers.Rescaling(1.0 / 255.0)(inp)
        x = tf.keras.layers.Conv2D(16, 3, strides=2, activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D(name="gap_features")(x)
        emb = tf.keras.layers.Dense(256, activation="relu", name="feature_embedding")(x)
        out = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(emb)
        keras_model = tf.keras.Model(inputs=inp, outputs=out, name="pc_parts_test_model")

        keras_path = os.path.join(self.models_dir, "pc_parts_model.keras")
        keras_model.save(keras_path)

        dual_model = tf.keras.Model(
            inputs=keras_model.inputs,
            outputs=[
                keras_model.get_layer("feature_embedding").output,
                keras_model.get_layer("class_probs").output,
            ],
        )
        converter = tf.lite.TFLiteConverter.from_keras_model(dual_model)
        tflite_bytes = converter.convert()
        tflite_path = os.path.join(self.models_dir, "pc_parts_model.tflite")
        with open(tflite_path, "wb") as f:
            f.write(tflite_bytes)

        with open(os.path.join(self.models_dir, "class_labels.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        cal = make_test_calibration(classes)
        with open(os.path.join(self.models_dir, "ood_calibration.json"), "w", encoding="utf-8") as f:
            json.dump(cal, f)

        # Hot-reload via POST /api/reload (tests TFLite dual-output loading)
        r_code, r_health = self._http_json("POST", "/api/reload")
        self.assertEqual(r_code, 200)
        self.assertEqual(r_health["status"], "ready")
        self.assertEqual(r_health["engine"], "tflite_dual")
        self.assertTrue(r_health["has_ood_centroids"])

        # Test RGBA PNG image prediction (edge case: transparent PNG from clipboard paste)
        rgba_buf = io.BytesIO()
        Image.new("RGBA", (300, 200), (80, 120, 200, 128)).save(rgba_buf, format="PNG")
        rgba_b64 = base64.b64encode(rgba_buf.getvalue()).decode("ascii")
        p_code, p_res = self._http_json(
            "POST",
            "/api/predict",
            {"image": f"data:image/png;base64,{rgba_b64}", "sensitivity": "balanced"},
        )
        self.assertEqual(p_code, 200)
        self.assertIn("is_pc_part", p_res)
        self.assertIn("ood_checks", p_res)
        self.assertIsNotNone(p_res["cosine_similarity"])
        self.assertEqual(p_res["image_resolution"], "300x200")

        # Test corrupt image bytes -> clean HTTP 400
        bad_b64 = base64.b64encode(b"not_an_image_12345").decode("ascii")
        b_code, b_res = self._http_json("POST", "/api/predict", {"image": bad_b64})
        self.assertEqual(b_code, 400)
        self.assertIn("error", b_res)

        # Also remove .tflite and reload to verify Keras 3 dual-output fallback works identically!
        os.remove(tflite_path)
        k_code, k_health = self._http_json("POST", "/api/reload")
        self.assertEqual(k_code, 200)
        self.assertEqual(k_health["status"], "ready")
        self.assertEqual(k_health["engine"], "keras_dual")
        self.assertTrue(k_health["has_ood_centroids"])

        p2_code, p2_res = self._http_json("POST", "/api/predict", {"image": rgba_b64})
        self.assertEqual(p2_code, 200)
        self.assertEqual(p2_res["engine"], "keras_dual")
        self.assertIsNotNone(p2_res["cosine_similarity"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
