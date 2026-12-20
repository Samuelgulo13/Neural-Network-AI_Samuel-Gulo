"""
Entrypoint Utama Aplikasi Web Python Streamlit (`PCPartsDiagnosticApp`).
Mengoordinasikan seluruh kelas modular (AppConfig, KerasModelManager, ImageProcessor,
OODSecurityGuard, serta kelas-kelas UI Panel) untuk pengujian AI Custom CNN (.keras).

Jalankan dengan perintah:
    streamlit run app.py
"""

import os
import sys
from typing import List, Optional

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT in sys.path:
    sys.path.remove(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

_OUR_SRC_INIT = os.path.abspath(os.path.join(_PROJECT_ROOT, "src", "__init__.py"))
_cached_src = sys.modules.get("src")
if _cached_src is not None and os.path.abspath(getattr(_cached_src, "__file__", "") or "") != _OUR_SRC_INIT:
    for _mod_key in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
        sys.modules.pop(_mod_key, None)

import streamlit as st

from src.config import AppConfig
from src.model_manager import KerasModelManager
from src.ui import (
    DiagnosticResultPanel,
    HeaderPanel,
    OpticalInputPanel,
    WorkbenchThemeStyler,
)


@st.cache_resource(show_spinner="Memuat model Custom CNN (.keras) ke memori...")
def get_cached_model_manager(extra_dirs_env: str = "") -> KerasModelManager:
    """Memuat dan menyimpan instance KerasModelManager di cache memori Streamlit."""
    extras: Optional[List[str]] = [extra_dirs_env] if extra_dirs_env else None
    manager = KerasModelManager(config=AppConfig(), extra_search_dirs=extras)
    manager.load_model()
    return manager


class PCPartsDiagnosticApp:
    """Kelas pengarah tingkat atas untuk aplikasi Streamlit Inspeksi Visual Komponen Komputer."""

    def __init__(self):
        self.config = AppConfig()
        self.header_panel = HeaderPanel(self.config)
        self.result_panel = DiagnosticResultPanel(self.config)

    def run(self) -> None:
        """Menjalankan siklus render halaman utama Streamlit."""
        WorkbenchThemeStyler.apply_page_config_and_css(self.config.APP_TITLE)

        extra_env = os.environ.get("PC_PARTS_EXTRA_MODELS_DIR", "").strip()
        manager = get_cached_model_manager(extra_env)

        sensitivity, reload_requested = self.header_panel.render(manager.get_status_info())
        if reload_requested:
            st.cache_resource.clear()
            st.rerun()

        input_panel = OpticalInputPanel(manager.processor)
        col_left, col_right = st.columns([1.02, 0.98], gap="medium")

        with col_left:
            image_bytes, _ = input_panel.render(model_ready=(manager.status == "ready"))

        prediction_result = None
        if image_bytes is not None and manager.status == "ready":
            try:
                prediction_result = manager.predict_from_bytes(image_bytes, sensitivity=sensitivity)
            except Exception as exc:
                with col_left:
                    st.error(f"Gagal menganalisis citra: {exc}")

        with col_right:
            self.result_panel.render_decision_column(prediction_result)

        active_cls = (
            prediction_result.get("predicted_class")
            if (prediction_result and prediction_result.get("is_pc_part"))
            else None
        )
        self.result_panel.render_catalog_footer(active_cls)


if __name__ == "__main__":
    PCPartsDiagnosticApp().run()
