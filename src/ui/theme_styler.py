"""
Modul Tata Gaya Visual & Ikonografi Vektor (`WorkbenchThemeStyler`).
Menginjeksi CSS kustom dan ikon SVG murni ke dalam Streamlit agar tampilan
tetap identik dengan desain Meja Uji Inspeksi Visual Komponen Komputer (bebas emoji).
"""

import streamlit as st


class WorkbenchThemeStyler:
    """Mengatur tema halaman Streamlit, tipografi, warna diagnostik, dan ikon SVG."""

    SVG_CPU_BRAND = """
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>
      <line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>
      <line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/>
      <line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/>
      <line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>
    </svg>"""

    SVG_SHIELD_VALID = """
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/>
    </svg>"""

    SVG_OCTAGON_REJECT = """
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>
      <line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>
    </svg>"""

    SVG_WAVEFORM_IDLE = """
    <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
    </svg>"""

    SVG_INFO_CIRCLE = """
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
    </svg>"""

    SVG_CAMERA_OFF = """
    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <line x1="1" y1="1" x2="23" y2="23"/>
      <path d="M21 21H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h3m3-3h6l2 3h4a2 2 0 0 1 2 2v9.34m-7.72-2.06a4 4 0 1 1-5.56-5.56"/>
    </svg>"""

    @staticmethod
    def clean_html(raw_html: str) -> str:
        """Menghapus indentasi awal per baris agar Markdown Streamlit tidak mengubah HTML menjadi blok kode."""
        return "\n".join(line.lstrip() for line in raw_html.strip().splitlines() if line.strip())

    @classmethod
    def apply_page_config_and_css(cls, page_title: str) -> None:
        """Menerapkan konfigurasi halaman lebar dan menyuntikkan CSS meja uji perangkat keras."""
        st.set_page_config(
            page_title=page_title,
            layout="wide",
            initial_sidebar_state="collapsed",
        )
        st.markdown(cls.clean_html(cls._build_stylesheet()), unsafe_allow_html=True)

    @staticmethod
    def _build_stylesheet() -> str:
        return """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
          --bg-canvas: #f3f5f8;
          --bg-surface: #ffffff;
          --bg-subtle: #f8fafc;
          --border-line: #d8dee6;
          --border-strong: #b8c2cf;
          --ink-primary: #0f172a;
          --ink-secondary: #475569;
          --accent-blue: #1d4ed8;
          --valid-ink: #065f46;
          --valid-bg: #ecfdf5;
          --valid-border: #6ee7b7;
          --reject-ink: #991b1b;
          --reject-bg: #fef2f2;
          --reject-border: #fca5a5;
          --warn-ink: #92400e;
          --warn-bg: #fffbeb;
          --warn-border: #fcd34d;
        }

        html, body, [class*="css"], .stApp {
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
          background-color: var(--bg-canvas) !important;
          color: var(--ink-primary) !important;
        }

        header[data-testid="stHeader"] { background: rgba(243, 245, 248, 0.92) !important; height: 2.2rem !important; }
        .block-container { max-width: 1320px !important; padding-top: 2.4rem !important; padding-bottom: 3.2rem !important; }

        /* Kartu Kontainer Streamlit Berbingkai Meja Uji */
        div[data-testid="stVerticalBlockBorderWrapper"] {
          background-color: var(--bg-surface) !important;
          border: 1px solid var(--border-line) !important;
          border-radius: 12px !important;
          padding: 14px 16px !important;
          box-shadow: none !important;
        }

        /* Tombol Utama Biru Teknis */
        .stButton > button[kind="primary"] {
          background-color: var(--accent-blue) !important;
          color: #ffffff !important;
          border: none !important;
          border-radius: 8px !important;
          font-weight: 600 !important;
        }

        /* Topbar & Status Pill */
        .wb-topbar {
          background: var(--bg-surface); border: 1px solid var(--border-line);
          border-radius: 12px; padding: 14px 20px; margin-bottom: 14px;
          display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
        }
        .wb-brand { display: flex; align-items: center; gap: 14px; }
        .wb-brand-mark {
          width: 42px; height: 42px; border-radius: 8px; background: var(--ink-primary);
          color: #ffffff; display: flex; align-items: center; justify-content: center; flex-shrink: 0;
        }
        .wb-brand-title, .stMarkdown h1.wb-brand-title { margin: 0 !important; padding: 0 !important; font-size: 1.18rem !important; line-height: 1.3 !important; font-weight: 700 !important; color: var(--ink-primary) !important; }
        .wb-brand-sub, .stMarkdown p.wb-brand-sub { margin: 2px 0 0 !important; font-size: 0.82rem !important; color: var(--ink-secondary) !important; }

        .wb-pill {
          display: inline-flex; align-items: center; gap: 7px; font-size: 0.78rem; font-weight: 600;
          padding: 5px 12px; border-radius: 999px; border: 1px solid var(--border-line); white-space: nowrap;
        }
        .wb-pill-dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
        .wb-pill-ready { background: var(--valid-bg); border-color: var(--valid-border); color: var(--valid-ink); }
        .wb-pill-waiting { background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn-ink); }
        .wb-pill-error { background: var(--reject-bg); border-color: var(--reject-border); color: var(--reject-ink); }

        .wb-setup-banner {
          display: flex; align-items: flex-start; gap: 12px; padding: 14px 18px; margin-bottom: 16px;
          background: var(--warn-bg); border: 1px solid var(--warn-border); border-radius: 10px; color: var(--warn-ink);
          font-size: 0.85rem;
        }
        .wb-setup-banner code { font-family: 'JetBrains Mono', monospace; background: rgba(255,255,255,0.8); padding: 1px 6px; border-radius: 4px; }

        .wb-panel-head {
          display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
          padding-bottom: 12px; margin-bottom: 12px; border-bottom: 1px solid var(--border-line);
        }
        .wb-panel-title, .stMarkdown h2.wb-panel-title { margin: 0 !important; padding: 0 !important; font-size: 1.04rem !important; line-height: 1.35 !important; font-weight: 700 !important; color: var(--ink-primary) !important; }
        .wb-panel-desc, .stMarkdown p.wb-panel-desc { margin: 2px 0 0 !important; font-size: 0.81rem !important; color: var(--ink-secondary) !important; }
        .wb-mono-tag {
          font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; padding: 4px 10px;
          border-radius: 6px; background: var(--bg-subtle); border: 1px solid var(--border-line);
          color: var(--ink-secondary); white-space: nowrap; flex-shrink: 0;
        }

        /* Kartu Keputusan Valid vs Ditolak */
        .wb-verdict {
          display: flex; align-items: flex-start; gap: 14px; padding: 16px; border-radius: 10px;
          border: 1.5px solid var(--valid-border); background: var(--valid-bg);
        }
        .wb-verdict-rejected { border-color: var(--reject-border); background: var(--reject-bg); }
        .wb-verdict-icon {
          width: 42px; height: 42px; border-radius: 9px; background: #ffffff;
          border: 1px solid var(--valid-border); color: var(--valid-ink);
          display: flex; align-items: center; justify-content: center; flex-shrink: 0;
        }
        .wb-verdict-rejected .wb-verdict-icon { border-color: var(--reject-border); color: #dc2626; }
        .wb-chip {
          font-size: 0.73rem; font-weight: 700; padding: 2px 9px; border-radius: 999px;
          background: #ffffff; border: 1px solid var(--valid-border); color: var(--valid-ink);
        }
        .wb-verdict-rejected .wb-chip { border-color: var(--reject-border); color: var(--reject-ink); }
        .wb-verdict-title, .stMarkdown h3.wb-verdict-title { margin: 5px 0 4px !important; padding: 0 !important; font-size: 1.18rem !important; line-height: 1.3 !important; font-weight: 700 !important; color: var(--ink-primary) !important; }
        .wb-verdict-rejected .wb-verdict-title, .stMarkdown .wb-verdict-rejected h3.wb-verdict-title { color: var(--reject-ink) !important; }
        .wb-verdict-desc { margin: 0 0 5px; font-size: 0.84rem; color: var(--ink-primary); }
        .wb-verdict-reason { margin: 0; font-size: 0.79rem; color: var(--ink-secondary); }
        .wb-verdict-rejected .wb-verdict-reason { color: var(--reject-ink); font-weight: 600; }

        /* 4 Kotak Metrik Telemetri */
        .wb-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; margin-top: 12px; }
        .wb-metric-box { background: var(--bg-subtle); border: 1px solid var(--border-line); border-radius: 8px; padding: 9px 11px; }
        .wb-metric-lbl { display: block; font-size: 0.72rem; color: var(--ink-secondary); margin-bottom: 2px; }
        .wb-metric-val { font-family: 'JetBrains Mono', monospace; font-size: 0.94rem; font-weight: 600; color: var(--ink-primary); }

        /* Buku Audit 3 Lapis OOD */
        .wb-subhead { margin: 15px 0 8px; padding-top: 12px; border-top: 1px solid var(--border-line); font-size: 0.85rem; font-weight: 700; }
        .wb-ood-row {
          display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px 12px;
          padding: 9px 12px; margin-bottom: 7px; border-radius: 8px; background: var(--bg-subtle);
          border: 1px solid var(--border-line); font-size: 0.8rem;
        }
        .wb-ood-fail { background: var(--reject-bg); border-color: var(--reject-border); }
        .wb-ood-left { display: flex; align-items: center; gap: 8px; flex: 1 1 200px; }
        .wb-dot-pass { width: 9px; height: 9px; border-radius: 50%; background: #059669; flex-shrink: 0; }
        .wb-dot-fail { width: 9px; height: 9px; border-radius: 50%; background: #dc2626; flex-shrink: 0; }
        .wb-ood-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: var(--ink-secondary); margin-left: auto; }
        .wb-ood-fail .wb-ood-meta { color: var(--reject-ink); font-weight: 600; }

        /* Bar Distribusi Top-5 */
        .wb-bar-row { margin-bottom: 8px; }
        .wb-bar-lbl { display: flex; justify-content: space-between; font-size: 0.79rem; margin-bottom: 3px; }
        .wb-bar-track { height: 7px; background: var(--bg-canvas); border-radius: 999px; overflow: hidden; }
        .wb-bar-fill { height: 100%; background: var(--accent-blue); border-radius: 999px; }
        .wb-bar-muted { height: 100%; background: var(--border-strong); border-radius: 999px; }

        /* Strip 14 Kategori Bawah */
        .wb-catalog { background: var(--bg-surface); border: 1px solid var(--border-line); border-radius: 12px; padding: 15px 20px; margin-top: 16px; }
        .wb-tags { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
        .wb-tag { font-size: 0.77rem; font-weight: 600; padding: 5px 11px; border-radius: 6px; background: var(--bg-subtle); border: 1px solid var(--border-line); color: var(--ink-secondary); }
        .wb-tag-active { background: var(--valid-bg); border-color: var(--valid-border); color: var(--valid-ink); }
        </style>
        """
