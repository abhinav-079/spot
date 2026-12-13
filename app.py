"""Social Face Finder — Clean modular Streamlit entrypoint."""

from pathlib import Path
import os

import streamlit as st


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

from src.ui.components import (
    render_multiplatform_view,
    render_research_lab_view,
    render_youtube_view,
)
from src.ui.styles import inject_theme, render_app_header


st.set_page_config(
    page_title="Social Face Finder",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main() -> None:
    inject_theme()
    render_app_header()

    workspace = st.radio(
        "Workspace",
        ["YouTube Search", "Social Platforms & Archive", "Adaptive Research Lab"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    if workspace == "YouTube Search":
        render_youtube_view()
    elif workspace == "Social Platforms & Archive":
        render_multiplatform_view()
    else:
        render_research_lab_view()


if __name__ == "__main__":
    main()
