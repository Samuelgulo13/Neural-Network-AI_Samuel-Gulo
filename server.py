"""
Local Web Server & REST API for Testing the 14 PC Components AI Classifier
with 3-Layer Out-of-Distribution ("Bukan Komponen Komputer") Protection.

Usage:
    python server.py
"""

import argparse
import base64
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from ood_engine import PCComponentInferenceService

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/script.js": ("script.js", "application/javascript; charset=utf-8"),
}


def decode_base64_image(data_str: str) -> bytes:
    if not data_str or not isinstance(data_str, str):
        raise ValueError("Payload gambar tidak ditemukan.")
    cleaned = data_str.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        return base64.b64decode(cleaned, validate=False)
    except Exception as exc:
        raise ValueError(f"Format Base64 gambar tidak valid: {exc}") from exc


def create_request_handler(service: PCComponentInferenceService):
    class PCClassifierHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Clean concise request logs
            sys.stdout.write(f"[HTTP] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status_code: int, payload: dict):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def _send_static(self, rel_name: str, content_type: str, head_only: bool = False):
            fpath = os.path.join(BASE_DIR, rel_name)
            if not os.path.isfile(fpath):
                self._send_json(404, {"error": f"Berkas statis tidak ditemukan: {rel_name}"})
                return
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if not head_only:
                self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_HEAD(self):
            path = self.path.split("?", 1)[0]
            if path in STATIC_FILES:
                rel_name, ctype = STATIC_FILES[path]
                self._send_static(rel_name, ctype, head_only=True)
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in STATIC_FILES:
                rel_name, ctype = STATIC_FILES[path]
                self._send_static(rel_name, ctype)
                return
            if path == "/api/health":
                self._send_json(200, service.get_health())
                return
            self._send_json(404, {"error": f"Endpoint tidak ditemukan: {path}"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]

            if path == "/api/reload":
                health = service.reload_models()
                self._send_json(200, health)
                return

            if path == "/api/predict":
                content_len = int(self.headers.get("Content-Length", "0") or "0")
                if content_len <= 0 or content_len > 30 * 1024 * 1024:
                    self._send_json(400, {"error": "Ukuran payload gambar tidak valid (maksimal 30 MB)."})
                    return

                body = self.rfile.read(content_len)
                try:
                    req = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"error": "Format JSON request tidak valid."})
                    return

                img_b64 = req.get("image")
                sensitivity = req.get("sensitivity", "balanced")

                try:
                    raw_img = decode_base64_image(img_b64)
                    result = service.predict_image_bytes(raw_img, sensitivity=sensitivity)
                    self._send_json(200, result)
                except ValueError as val_err:
                    self._send_json(400, {"error": str(val_err)})
                except RuntimeError as rt_err:
                    self._send_json(503, {"error": str(rt_err), "health": service.get_health()})
                except Exception as exc:
                    self._send_json(500, {"error": f"Kesalahan internal server inferensi: {exc}"})
                return

            self._send_json(404, {"error": f"Endpoint POST tidak ditemukan: {path}"})

    return PCClassifierHTTPHandler


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    extra_search_dirs: Optional[list] = None,
):
    service = PCComponentInferenceService(
        base_dir=BASE_DIR,
        extra_search_dirs=extra_search_dirs,
        async_load=True,
    )
    handler_cls = create_request_handler(service)
    httpd = ThreadingHTTPServer((host, port), handler_cls)

    url = f"http://localhost:{port}"
    print("=" * 68)
    print("SERVER PENGUJIAN AI KLASIFIKASI 14 KOMPONEN KOMPUTER AKTIF")
    print(f"Alamat Web Lokal : {url}")
    print(f"Folder Model     : {service.models_dir}")
    print("Tekan Ctrl+C pada terminal ini untuk menghentikan server.")
    print("=" * 68, flush=True)

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nMenghentikan server web...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server Web Pengujian AI Klasifikasi 14 Komponen Komputer")
    parser.add_argument("--host", default="0.0.0.0", help="Host bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port HTTP (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Jangan buka browser secara otomatis")
    parser.add_argument("--extra-models-dir", default=None, help="Direktori tambahan pencarian berkas model")
    args = parser.parse_args()

    extras = [args.extra_models_dir] if args.extra_models_dir else None
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser, extra_search_dirs=extras)
