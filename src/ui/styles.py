"""Antigravity-inspired smooth dark UI theme (Inter font, black/white/blue palette)."""

import streamlit as st


def inject_theme() -> None:
    """Apply clean black/white/blue styling, Inter typography, and smooth transitions."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #05070B;
            --bg-surface: #0B111E;
            --bg-elevated: #111827;
            --border-subtle: #1E293B;
            --border-focus: #3B82F6;
            --accent-blue: #2563EB;
            --accent-blue-soft: #60A5FA;
            --text-primary: #F8FAFC;
            --text-secondary: #94A3B8;
            --ease-smooth: cubic-bezier(0.22, 1, 0.36, 1);
        }

        html, body, [class*="css"], .stApp, button, input, select, textarea, label {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background-color: var(--bg-canvas);
            color: var(--text-primary);
        }

        /* Hide default Streamlit clutter for an app-grade feel */
        #MainMenu, footer, header[data-testid="stHeader"] {
            visibility: hidden;
            height: 0;
        }

        .block-container {
            max-width: 1220px;
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
        }

        /* Headings */
        h1, h2, h3 {
            letter-spacing: -0.025em !important;
            font-weight: 600 !important;
            color: var(--text-primary) !important;
        }

        /* Clean card containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 14px !important;
            padding: 4px !important;
            transition: border-color 0.22s var(--ease-smooth), transform 0.22s var(--ease-smooth) !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: #2563EB !important;
        }

        /* Inputs & selects */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div,
        .stMultiSelect > div > div {
            background-color: var(--bg-elevated) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 10px !important;
            color: var(--text-primary) !important;
            transition: border-color 0.18s var(--ease-smooth), box-shadow 0.18s var(--ease-smooth) !important;
        }

        .stTextInput > div > div > input:focus,
        .stTextArea > div > div > textarea:focus,
        .stNumberInput > div > div > input:focus {
            border-color: var(--border-focus) !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.28) !important;
        }

        /* File uploader */
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--bg-elevated) !important;
            border: 1px dashed #334155 !important;
            border-radius: 12px !important;
            transition: border-color 0.2s var(--ease-smooth), background-color 0.2s var(--ease-smooth) !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--border-focus) !important;
            background-color: #0F172A !important;
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.55rem 1.1rem !important;
            border: 1px solid var(--border-subtle) !important;
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            transition: all 0.2s var(--ease-smooth) !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--border-focus) !important;
            background-color: #1E3A8A !important;
            color: #FFFFFF !important;
            transform: translateY(-1px);
        }
        .stButton > button:active {
            transform: translateY(0) scale(0.985);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
            border-color: #3B82F6 !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.28) !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
            box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4) !important;
        }
        .stButton > button:disabled {
            opacity: 0.45 !important;
            transform: none !important;
            box-shadow: none !important;
        }

        /* Metrics */
        [data-testid="stMetric"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 14px 16px !important;
            transition: border-color 0.2s var(--ease-smooth) !important;
        }
        [data-testid="stMetric"]:hover {
            border-color: var(--border-focus) !important;
        }

        /* Segmented radio / navigation pills */
        div[role="radiogroup"] {
            gap: 8px !important;
        }
        div[role="radiogroup"] > label {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 10px !important;
            padding: 8px 16px !important;
            transition: all 0.18s var(--ease-smooth) !important;
        }
        div[role="radiogroup"] > label:hover {
            border-color: var(--border-focus) !important;
            background-color: #0F172A !important;
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
        }

        /* Status pills */
        .sff-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .sff-pill-match {
            background: rgba(37, 99, 235, 0.22);
            color: #93C5FD;
            border: 1px solid #3B82F6;
        }
        .sff-pill-muted {
            background: #111827;
            color: #94A3B8;
            border: 1px solid #1E293B;
        }
        .sff-pill-warn {
            background: rgba(30, 58, 138, 0.25);
            color: #CBD5E1;
            border: 1px solid #334155;
        }

        .sff-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid var(--border-subtle);
        }
        .sff-brand {
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: #FFFFFF;
        }
        .sff-brand span {
            color: #60A5FA;
        }
        .sff-sub {
            font-size: 0.88rem;
            color: var(--text-secondary);
            margin-top: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_app_header() -> None:
    """Render clean top header bar."""
    st.markdown(
        """
        <div class="sff-header">
          <div>
            <div class="sff-brand">Social Face <span>Finder</span></div>
            <div class="sff-sub">Adaptive computer-vision localization across video, social media, and research benchmarks</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
