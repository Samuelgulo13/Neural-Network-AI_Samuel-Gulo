"""
Modul Panel Navigasi Atas (`HeaderPanel`).
Merender identitas aplikasi, indikator status model `.keras`, pengatur sensitivitas
pembatas non-komponen (Ketat / Seimbang / Longgar), serta tombol muat ulang model.
"""

from typing import Any, Dict, Tuple

import streamlit as st

from src.config import AppConfig
from src.ui.theme_styler import WorkbenchThemeStyler


class HeaderPanel:
    """Merender bilah kepala aplikasi dan kontrol konfigurasi pemeriksaan."""

    def __init__(self, config: AppConfig):
        self.config: AppConfig = config

    def render(self, status_info: Dict[str, Any]) -> Tuple[str, bool]:
        """
        Merender header utama dan bilah kontrol atas.
        Mengembalikan tuple (tingkat_sensitivitas, apakah_klik_muat_ulang).
        """
        status = status_info.get("status", "waiting_for_model")
        if status == "ready":
            pill_cls = "wb-pill wb-pill-ready"
            badge = "Filter 3 Lapis Aktif" if status_info.get("has_ood_centroids") else "Model Aktif"
            pill_txt = f"{badge} (.keras)"
        elif status == "waiting_for_model":
            pill_cls = "wb-pill wb-pill-waiting"
            pill_txt = "Menunggu pc_parts_model.keras"
        else:
            pill_cls = "wb-pill wb-pill-error"
            pill_txt = "Kendala Pemuatan Model"

        st.markdown(
            WorkbenchThemeStyler.clean_html(f"""
            <div class="wb-topbar">
              <div class="wb-brand">
                <div class="wb-brand-mark">{WorkbenchThemeStyler.SVG_CPU_BRAND}</div>
                <div>
                  <h1 class="wb-brand-title">{self.config.APP_TITLE}</h1>
                  <p class="wb-brand-sub">{self.config.APP_SUBTITLE}</p>
                </div>
              </div>
              <div>
                <span class="{pill_cls}"><span class="wb-pill-dot"></span>{pill_txt}</span>
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        # Bilah Kontrol Sensitivitas & Muat Ulang Model
        col_sens, col_spacer, col_reload = st.columns([2.4, 2.2, 1.1])
        with col_sens:
            sensitivity = st.segmented_control(
                "Filter non-komponen",
                options=["Ketat", "Seimbang", "Longgar"],
                default="Seimbang",
                help="Mengatur ketetatan ambang 3 lapis dalam menolak objek Bukan Komponen Komputer.",
            ) or "Seimbang"

        with col_reload:
            st.write("")
            reload_clicked = st.button("Muat ulang model", use_container_width=True)

        if status != "ready":
            models_dir = status_info.get("models_dir", self.config.models_dir)
            msg = status_info.get("message", "")
            st.markdown(
                WorkbenchThemeStyler.clean_html(f"""
                <div class="wb-setup-banner">
                  <div>{WorkbenchThemeStyler.SVG_INFO_CIRCLE}</div>
                  <div>
                    <strong>Menunggu berkas model Custom CNN (.keras) dari Google Colab</strong><br>
                    Jalankan notebook <code>Training_Klasifikasi_PC_Parts_Colab.ipynb</code> di GPU Google Colab hingga selesai,
                    lalu salin berkas <code>pc_parts_model.keras</code>, <code>class_labels.json</code>, dan
                    <code>ood_calibration.json</code> ke dalam folder <code>{models_dir}</code>, kemudian klik
                    <strong>Muat ulang model</strong>. <em>({msg})</em>
                  </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

        return sensitivity, reload_clicked
