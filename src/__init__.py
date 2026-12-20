"""
Paket Inti Sistem Klasifikasi 14 Komponen Komputer & Pembatas Objek Asing (OOP Modular).
Mendukung pemuatan sebagai paket (`import src`) sekaligus pengaman fallback apabila
`src/__init__.py` dipilih sebagai berkas utama pada Streamlit Community Cloud.
"""

import os
import sys

_OUR_SRC_INIT = os.path.abspath(__file__)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_OUR_SRC_INIT))
if _PROJECT_ROOT in sys.path:
    sys.path.remove(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

if __name__ == "__main__":
    for _mod_key in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
        sys.modules.pop(_mod_key, None)
    from app import PCPartsDiagnosticApp

    PCPartsDiagnosticApp().run()
else:
    from .config import AppConfig
    from .image_processor import ImageProcessor
    from .model_manager import KerasModelManager
    from .ood_guard import OODSecurityGuard

    __all__ = [
        "AppConfig",
        "ImageProcessor",
        "KerasModelManager",
        "OODSecurityGuard",
    ]
