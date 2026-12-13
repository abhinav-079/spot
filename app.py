"""Social Face Finder — Clean modular Streamlit entrypoint."""

import streamlit as st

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
