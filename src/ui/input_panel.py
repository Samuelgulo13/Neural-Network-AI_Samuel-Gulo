"""
Modul Panel Masukan Optik (`OpticalInputPanel`).
Merender kolom kiri meja uji dengan dua tab: Unggah Foto dan Kamera Langsung,
serta mengelola pratinjau citra yang siap dianalisis oleh model Custom CNN (.keras).
"""

from typing import Optional, Tuple

import streamlit as st

from src.image_processor import ImageProcessor
from src.ui.theme_styler import WorkbenchThemeStyler


class OpticalInputPanel:
    """Merender panel sumber citra pengujian (unggah berkas dan kamera langsung)."""

    def __init__(self, processor: ImageProcessor):
        self.processor: ImageProcessor = processor

    def render(self, model_ready: bool) -> Tuple[Optional[bytes], Optional[str]]:
        """
        Merender panel kiri dalam kartu berbingkai.
        Mengembalikan (raw_image_bytes, nama_sumber) apabila pengguna meminta analisis.
        """
        selected_bytes: Optional[bytes] = None
        source_label: Optional[str] = None

        with st.container(border=True):
            st.markdown(
                WorkbenchThemeStyler.clean_html("""
                <div class="wb-panel-head">
                  <div>
                    <h2 class="wb-panel-title">Sumber citra pengujian</h2>
                    <p class="wb-panel-desc">Uji menggunakan berkas foto baru atau arahkan benda langsung ke kamera</p>
                  </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            tab_upload, tab_camera = st.tabs(["Unggah foto", "Kamera langsung"])

            with tab_upload:
                uploaded = st.file_uploader(
                    "Seret gambar komponen ke bidang ini atau klik untuk memilih berkas (JPG, PNG, WebP)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="uploader_pc_part",
                )
                if uploaded is not None:
                    raw_up = uploaded.getvalue()
                    try:
                        preview_pil = self.processor.decode_to_pil(raw_up)
                        st.image(preview_pil, caption=f"{uploaded.name} ({len(raw_up)/1024:.1f} KB)", use_container_width=True)
                        analyze_clicked = st.button(
                            "Analisis gambar",
                            type="primary",
                            use_container_width=True,
                            disabled=not model_ready,
                            key="btn_analyze_upload",
                        )
                        if analyze_clicked or st.session_state.get("last_uploaded_name") == uploaded.name:
                            st.session_state["last_uploaded_name"] = uploaded.name
                            selected_bytes = raw_up
                            source_label = uploaded.name
                    except ValueError as err:
                        st.error(str(err))

            with tab_camera:
                st.caption(
                    "Arahkan salah satu komponen komputer (atau wajah/benda sekitar untuk menguji pembatas Bukan Komponen Komputer) lalu ambil foto."
                )
                cam_photo = st.camera_input(
                    "Tangkapan kamera langsung",
                    disabled=not model_ready,
                    key="camera_pc_part",
                )
                if cam_photo is not None:
                    selected_bytes = cam_photo.getvalue()
                    source_label = "tangkapan_kamera.jpg"

        return selected_bytes, source_label
