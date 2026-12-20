"""
Modul Panel Masukan Optik (`OpticalInputPanel`).
Merender kolom kiri meja uji dengan dua tab: Unggah Foto dan Kamera Langsung
(dilengkapi sakelar manual Aktifkan Kamera / Matikan Kamera agar kamera tidak
pernah menyala otomatis tanpa tindakan pengguna).
"""

from typing import Optional, Tuple

import streamlit as st

from src.image_processor import ImageProcessor
from src.ui.theme_styler import WorkbenchThemeStyler


class OpticalInputPanel:
    """Merender panel sumber citra pengujian (unggah berkas dan kamera langsung berpagar izin manual)."""

    def __init__(self, processor: ImageProcessor):
        self.processor: ImageProcessor = processor

    def render(self, model_ready: bool) -> Tuple[Optional[bytes], Optional[str]]:
        """
        Merender panel kiri dalam kartu berbingkai.
        Mengembalikan (raw_image_bytes, nama_sumber) apabila pengguna meminta analisis.
        """
        selected_bytes: Optional[bytes] = None
        source_label: Optional[str] = None

        if "camera_active" not in st.session_state:
            st.session_state["camera_active"] = False

        with st.container(border=True):
            st.markdown(
                WorkbenchThemeStyler.clean_html("""
                <div class="wb-panel-head">
                  <div>
                    <h2 class="wb-panel-title">Sumber citra pengujian</h2>
                    <p class="wb-panel-desc">Uji menggunakan berkas foto baru atau nyalakan kamera secara manual</p>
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
                        st.image(
                            preview_pil,
                            caption=f"{uploaded.name} ({len(raw_up)/1024:.1f} KB)",
                            use_container_width=True,
                        )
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
                if not st.session_state["camera_active"]:
                    st.markdown(
                        WorkbenchThemeStyler.clean_html(f"""
                        <div style="min-height:220px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px;border:1px dashed #b8c2cf;border-radius:10px;background:#f8fafc;color:#475569;margin-bottom:12px;">
                          <div style="width:52px;height:52px;border-radius:12px;background:#ffffff;border:1px solid #d8dee6;display:flex;align-items:center;justify-content:center;margin-bottom:10px;color:#0f172a;">
                            {WorkbenchThemeStyler.SVG_CAMERA_OFF}
                          </div>
                          <strong style="font-size:0.95rem;color:#0f172a;margin-bottom:4px;">Kamera dalam keadaan mati</strong>
                          <span style="font-size:0.82rem;max-width:42ch;">
                            Sensor kamera tidak diaktifkan secara otomatis. Tekan tombol <strong>Aktifkan kamera</strong> di bawah apabila Anda ingin mulai memindai objek lewat kamera.
                          </span>
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Aktifkan kamera",
                        type="primary",
                        use_container_width=True,
                        disabled=not model_ready,
                        key="btn_enable_camera",
                    ):
                        st.session_state["camera_active"] = True
                        st.rerun()
                else:
                    col_cam_info, col_cam_off = st.columns([2.2, 1.0])
                    with col_cam_info:
                        st.caption(
                            "Kamera aktif. Arahkan komponen komputer atau objek sekitar untuk menguji pembatas, lalu tekan tombol ambil foto."
                        )
                    with col_cam_off:
                        if st.button(
                            "Matikan kamera",
                            use_container_width=True,
                            key="btn_disable_camera",
                        ):
                            st.session_state["camera_active"] = False
                            st.session_state.pop("camera_pc_part", None)
                            st.rerun()

                    cam_photo = st.camera_input(
                        "Tangkapan kamera langsung",
                        disabled=not model_ready,
                        key="camera_pc_part",
                    )
                    if cam_photo is not None:
                        selected_bytes = cam_photo.getvalue()
                        source_label = "tangkapan_kamera.jpg"

        return selected_bytes, source_label
