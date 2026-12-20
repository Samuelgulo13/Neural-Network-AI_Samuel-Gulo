"""
Modul Konfigurasi Terpusat (`AppConfig`).
Menyimpan konstanta arsitektur Custom CNN, lokasi pencarian berkas model `.keras`,
serta kamus informasi edukatif untuk 14 komponen komputer dan kelas pembatas.
"""

import os
from typing import Dict, List


class AppConfig:
    """Mengelola seluruh parameter konfigurasi aplikasi dan metadata kelas komponen."""

    APP_TITLE: str = "Inspeksi Visual Komponen Komputer"
    APP_SUBTITLE: str = (
        "Pengujian Custom CNN (Tanpa Transfer Learning) 14 kategori perangkat keras "
        "dengan pembatas objek asing 3 lapis"
    )

    DEFAULT_IMG_SIZE: int = 192
    DEFAULT_EMBEDDING_DIM: int = 256
    NEGATIVE_CLASS: str = "bukan_komponen"

    PC_PART_CLASSES: List[str] = [
        "cables", "case", "cpu", "gpu", "hdd", "headset", "keyboard",
        "microphone", "monitor", "motherboard", "mouse", "ram", "speakers", "webcam",
    ]

    CATALOG_LABELS: Dict[str, str] = {
        "cables": "Cables (Kabel)",
        "case": "PC Case (Casing)",
        "cpu": "CPU (Prosesor)",
        "gpu": "GPU (Kartu Grafis)",
        "hdd": "HDD (Hard Disk)",
        "headset": "Headset",
        "keyboard": "Keyboard",
        "microphone": "Microphone",
        "monitor": "Monitor",
        "motherboard": "Motherboard",
        "mouse": "Mouse",
        "ram": "RAM",
        "speakers": "Speakers",
        "webcam": "Webcam",
    }

    DISPLAY_METADATA: Dict[str, Dict[str, str]] = {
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

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.base_dir: str = os.path.abspath(base_dir)
        self.models_dir: str = os.path.join(self.base_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)

    def get_model_search_directories(self, extra_dirs: List[str] = None) -> List[str]:
        """Mengembalikan urutan direktori pencarian berkas pc_parts_model.keras."""
        dirs = [
            self.models_dir,
            os.path.join(self.base_dir, "Output_AI_PC_Parts"),
            self.base_dir,
        ]
        if extra_dirs:
            dirs = list(extra_dirs) + dirs
        else:
            drive_sync = r"G:\My Drive\Output_AI_PC_Parts"
            dirs.append(drive_sync)
        return dirs
