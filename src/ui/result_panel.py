"""
Modul Panel Keputusan Diagnostik (`DiagnosticResultPanel`).
Merender kolom kanan hasil evaluasi AI: kartu hijau Komponen Komputer Terverifikasi
atau kartu peringatan merah tegas Bukan Komponen Komputer, metrik telemetri,
buku audit 3 lapis OOD, bar distribusi Top-5, serta strip 14 kategori bawah.
"""

import html
from typing import Any, Dict, Optional

import streamlit as st

from src.config import AppConfig
from src.ui.theme_styler import WorkbenchThemeStyler


class DiagnosticResultPanel:
    """Merender seluruh visualisasi hasil keputusan model Custom CNN (.keras)."""

    def __init__(self, config: AppConfig):
        self.config: AppConfig = config

    def render_decision_column(self, result: Optional[Dict[str, Any]]) -> None:
        """Merender kolom kanan hasil identifikasi komponen komputer atau penolakan OOD."""
        with st.container(border=True):
            latency_txt = (
                f"{result['latency_ms']} ms | {result.get('image_resolution', '')}"
                if result is not None
                else "-- ms"
            )
            st.markdown(
                WorkbenchThemeStyler.clean_html(f"""
                <div class="wb-panel-head">
                  <div>
                    <h2 class="wb-panel-title">Keputusan identifikasi AI</h2>
                    <p class="wb-panel-desc">Evaluasi klasifikasi komponen beserta verifikasi pagar penolak objek asing</p>
                  </div>
                  <span class="wb-mono-tag">{html.escape(latency_txt)}</span>
                </div>
                """),
                unsafe_allow_html=True,
            )

            if result is None:
                self._render_idle_placeholder()
                return

            self._render_verdict_banner(result)
            self._render_metrics_strip(result)
            self._render_ood_ledger(result)
            self._render_top5_bars(result)

    @staticmethod
    def _render_idle_placeholder() -> None:
        st.markdown(
            WorkbenchThemeStyler.clean_html(f"""
            <div style="min-height:300px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px;color:#475569;">
              <div style="width:56px;height:56px;border-radius:12px;background:#f8fafc;border:1px solid #d8dee6;display:flex;align-items:center;justify-content:center;margin-bottom:12px;">
                {WorkbenchThemeStyler.SVG_WAVEFORM_IDLE}
              </div>
              <strong style="font-size:0.98rem;color:#0f172a;margin-bottom:6px;">Menunggu citra untuk diuji</strong>
              <span style="font-size:0.84rem;max-width:44ch;">
                Unggah sebuah foto atau ambil tangkapan kamera di panel kiri. Sistem akan memeriksa objek melalui 3 lapis verifikasi sebelum memutuskan jenis komponen komputer atau menolaknya bila bukan komponen komputer.
              </span>
            </div>
            """),
            unsafe_allow_html=True,
        )

    @staticmethod
    def _render_verdict_banner(res: Dict[str, Any]) -> None:
        is_valid = bool(res.get("is_pc_part"))
        card_cls = "wb-verdict" if is_valid else "wb-verdict wb-verdict-rejected"
        icon_svg = WorkbenchThemeStyler.SVG_SHIELD_VALID if is_valid else WorkbenchThemeStyler.SVG_OCTAGON_REJECT
        chip_txt = "Komponen Komputer Terverifikasi" if is_valid else (res.get("rejected_by") or "Objek Ditolak OOD")
        code_txt = f"kelas: {res.get('predicted_class')}" if is_valid else "status: bukan_komponen"
        heading = res.get("display_name", "Bukan Komponen Komputer")

        st.markdown(
            WorkbenchThemeStyler.clean_html(f"""
            <div class="{card_cls}">
              <div class="wb-verdict-icon">{icon_svg}</div>
              <div style="flex:1;min-width:0;">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                  <span class="wb-chip">{html.escape(str(chip_txt))}</span>
                  <span style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#475569;">{html.escape(code_txt)}</span>
                </div>
                <h3 class="wb-verdict-title">{html.escape(str(heading))}</h3>
                <p class="wb-verdict-desc">{html.escape(str(res.get('description', '')))}</p>
                <p class="wb-verdict-reason">{html.escape(str(res.get('verdict_reason', '')))}</p>
              </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    @staticmethod
    def _render_metrics_strip(res: Dict[str, Any]) -> None:
        conf_str = f"{res['confidence'] * 100:.1f}%"
        sim_val = res.get("cosine_similarity")
        sim_str = f"{sim_val * 100:.1f}%" if sim_val is not None else "N/A"
        neg_str = f"{res['negative_probability'] * 100:.1f}%"
        ent_str = f"{res['normalized_entropy'] * 100:.1f}%"

        st.markdown(
            WorkbenchThemeStyler.clean_html(f"""
            <div class="wb-metrics">
              <div class="wb-metric-box"><span class="wb-metric-lbl">Tingkat keyakinan</span><strong class="wb-metric-val">{conf_str}</strong></div>
              <div class="wb-metric-box"><span class="wb-metric-lbl">Kemiripan fitur visual</span><strong class="wb-metric-val">{sim_str}</strong></div>
              <div class="wb-metric-box"><span class="wb-metric-lbl">Skor bukan komponen</span><strong class="wb-metric-val">{neg_str}</strong></div>
              <div class="wb-metric-box"><span class="wb-metric-lbl">Entropi distribusi</span><strong class="wb-metric-val">{ent_str}</strong></div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    @staticmethod
    def _render_ood_ledger(res: Dict[str, Any]) -> None:
        chk = res.get("ood_checks", {})
        l1, l2, l3 = chk.get("layer1", {}), chk.get("layer2", {}), chk.get("layer3", {})

        rows = [
            (
                bool(l1.get("passed")),
                l1.get("title", "Lapis 1"),
                f"Skor asing {res['negative_probability']*100:.1f}% (batas < {l1.get('max_neg', 0.18)*100:.0f}%)",
            ),
            (
                bool(l2.get("passed")),
                l2.get("title", "Lapis 2"),
                f"Kemiripan {res['cosine_similarity']*100:.1f}% (min {l2['min_sim']*100:.1f}%)"
                if res.get("cosine_similarity") is not None and l2.get("min_sim") is not None
                else "Kalibrasi centroid opsional",
            ),
            (
                bool(l3.get("passed")),
                l3.get("title", "Lapis 3"),
                f"Keyakinan {res['confidence']*100:.1f}% (min {l3.get('min_conf', 0.18)*100:.0f}%) | Entropi {res['normalized_entropy']*100:.1f}%",
            ),
        ]

        html_rows = ['<div class="wb-subhead">Rincian verifikasi 3 lapis pembatas objek asing</div>']
        for passed, title, meta in rows:
            r_cls = "wb-ood-row" if passed else "wb-ood-row wb-ood-fail"
            d_cls = "wb-dot-pass" if passed else "wb-dot-fail"
            verdict_w = "LOLOS" if passed else "DITOLAK"
            html_rows.append(
                f"""
                <div class="{r_cls}">
                  <div class="wb-ood-left"><span class="{d_cls}"></span><span>{html.escape(title)}</span></div>
                  <span class="wb-ood-meta">{verdict_w} | {html.escape(meta)}</span>
                </div>
                """
            )
        st.markdown(WorkbenchThemeStyler.clean_html("".join(html_rows)), unsafe_allow_html=True)

    @staticmethod
    def _render_top5_bars(res: Dict[str, Any]) -> None:
        is_valid = bool(res.get("is_pc_part"))
        note = "Urutan probabilitas komponen" if is_valid else "Ditolak (hanya referensi kemiripan terdekat)"
        parts = [
            f'<div class="wb-subhead" style="display:flex;justify-content:space-between;align-items:baseline;">'
            f'<span>Distribusi skor 5 kandidat komponen teratas</span>'
            f'<span style="font-size:0.74rem;font-weight:400;color:#64748b;">{note}</span></div>'
        ]
        for idx, item in enumerate(res.get("top_predictions", [])):
            pct = max(0.0, min(100.0, float(item["probability"]) * 100.0))
            fill_cls = "wb-bar-fill" if (is_valid and idx == 0) else "wb-bar-muted"
            parts.append(
                f"""
                <div class="wb-bar-row">
                  <div class="wb-bar-lbl">
                    <strong style="color:#0f172a;">{html.escape(item['title'])}</strong>
                    <span style="font-family:'JetBrains Mono',monospace;color:#475569;">{pct:.1f}%</span>
                  </div>
                  <div class="wb-bar-track"><div class="{fill_cls}" style="width:{pct:.1f}%;"></div></div>
                </div>
                """
            )
        st.markdown(WorkbenchThemeStyler.clean_html("".join(parts)), unsafe_allow_html=True)

    def render_catalog_footer(self, active_class: Optional[str]) -> None:
        """Merender daftar 14 kategori komponen komputer yang didukung di bagian bawah halaman."""
        chips = []
        for cls_key, label in self.config.CATALOG_LABELS.items():
            c_cls = "wb-tag wb-tag-active" if (active_class == cls_key) else "wb-tag"
            chips.append(f'<span class="{c_cls}">{html.escape(label)}</span>')

        st.markdown(
            WorkbenchThemeStyler.clean_html(f"""
            <div class="wb-catalog">
              <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:10px;">
                <strong style="font-size:0.9rem;">Cakupan 14 kategori komponen &amp; periferal komputer</strong>
                <span style="font-size:0.79rem;color:#475569;">Objek di luar daftar ini ditolak oleh kelas pembatas bukan_komponen</span>
              </div>
              <div class="wb-tags">{''.join(chips)}</div>
            </div>
            """),
            unsafe_allow_html=True,
        )
