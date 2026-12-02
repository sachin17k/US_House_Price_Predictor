"""
EstateIQ Terminal — US Residential Valuation & Market Intelligence
Main Streamlit Entry Point (Top-Navigation Terminal Layout)
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from utils.data_loader import (
    load_dataset_stats,
    load_model_metadata,
    load_trained_model,
)
from views.overview import render_overview
from views.prediction import render_prediction

st.set_page_config(
    page_title="EstateIQ Terminal — US Residential Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS_PATH = Path("assets/styles.css")
if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

PAGES = {
    "Market Pulse": render_overview,
    "Valuation Engine": render_prediction,
}


def render_top_nav() -> str:
    """Render top horizontal brand header, segmented page switcher, and live status pill."""
    model, _ = load_trained_model()
    metadata = load_model_metadata()
    stats = load_dataset_stats()

    c_brand, c_nav, c_status = st.columns([1.4, 1.5, 1.3], vertical_alignment="center")

    with c_brand:
        st.markdown(
            """
            <div class="top-nav-brand">
                <div class="brand-mark">◆</div>
                <div>
                    <div class="brand-title">EstateIQ</div>
                    <div class="brand-sub">US Valuation Terminal</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_nav:
        selected_page = st.radio(
            "Workspace",
            options=list(PAGES.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )

    with c_status:
        if model is not None and metadata is not None and stats is not None:
            st.markdown(
                f"""
                <div class="status-chip">
                    <span class="status-dot-ok"></span>
                    <span>Engine Ready · {int(stats.get('supported_states_count', 0))} States</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="status-chip">
                    <span class="status-dot-err"></span>
                    <span>Engine Offline</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<hr style='border: none; border-top: 1px solid #27272A; margin: 12px 0 6px 0;'>", unsafe_allow_html=True)
    return selected_page


def main() -> None:
    selected_page = render_top_nav()
    PAGES[selected_page]()


if __name__ == "__main__":
    main()
