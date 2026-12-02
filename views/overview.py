"""
EstateIQ Terminal — Market Pulse (Overview)

National US residential market intelligence powered by cleaned sold property records.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import (
    price_distribution_histogram,
    records_by_state_bar,
    size_vs_price_scatter,
    top_states_bar,
    us_choropleth_median_price,
)
from utils.data_loader import (
    load_dashboard_sample,
    load_dataset_stats,
    load_state_summary,
)

ICONS = {
    "database": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>',
    "dollar": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "map": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>',
    "ruler": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z"/><path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/><path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/></svg>',
}


def _render_kpi_card(label: str, value: str, meta: str, icon_key: str) -> None:
    icon_svg = ICONS.get(icon_key, "")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <div class="kpi-label">{label}</div>
                <div class="kpi-icon">{icon_svg}</div>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview() -> None:
    state_summary = load_state_summary()
    sample_df = load_dashboard_sample()
    stats = load_dataset_stats()

    if state_summary is None or sample_df is None or stats is None:
        st.error(
            "Market data artifacts are unavailable. Run `python preprocess.py` to build "
            "the processed dataset and regional benchmarks."
        )
        return

    # Hero Banner + Region Filter
    h_col, f_col = st.columns([2.6, 1.0], vertical_alignment="bottom")
    with h_col:
        st.markdown(
            f"""
            <div class="hero-banner">
                <div class="scope-badge">National Housing Pulse · {int(stats['supported_states_count'])} US Markets</div>
                <h1 class="page-title">Residential Market Intelligence</h1>
                <p class="page-subtitle">Real-time benchmark exploration across {int(stats['cleaned_full_records']):,} verified residential sold listings in the United States.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f_col:
        state_options = ["All US Jurisdictions"] + sorted(state_summary["state"].tolist())
        selected_state = st.selectbox(
            "Jurisdiction Scope",
            options=state_options,
            index=0,
            key="overview_state_filter",
        )

    if selected_state == "All US Jurisdictions":
        total_records = int(stats["cleaned_full_records"])
        median_price = float(stats["overall_median_price"])
        supported_states = int(stats["supported_states_count"])
        median_ppsf = float(stats["overall_median_ppsf"])
        filtered_sample = sample_df
        scope_label = "National coverage (States & DC)"
    else:
        row = state_summary[state_summary["state"] == selected_state].iloc[0]
        total_records = int(row["record_count"])
        median_price = float(row["median_price"])
        supported_states = 1
        median_ppsf = float(row["median_ppsf"])
        filtered_sample = sample_df[sample_df["state"] == selected_state]
        scope_label = f"Scoped to {selected_state}"

    # 4 KPI Tiles
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card("Sold Inventory", f"{total_records:,}", scope_label, "database")
    with c2:
        _render_kpi_card("Benchmark Median", f"${median_price:,.0f}", "Cleaned residential transactions", "dollar")
    with c3:
        _render_kpi_card("Active Markets", f"{supported_states}", "States & DC covered", "map")
    with c4:
        _render_kpi_card("Median $/Sq Ft", f"${median_ppsf:,.0f}", "Price per square foot", "ruler")

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Full-width Geographic Map
    st.plotly_chart(
        us_choropleth_median_price(state_summary, title="US Median Home Price Heatmap"),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # 2-Column Split: Top 10 Priced Markets + Price Distribution
    col_top, col_hist = st.columns(2)
    with col_top:
        st.plotly_chart(
            top_states_bar(state_summary, top_n=10),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with col_hist:
        if filtered_sample.empty:
            st.info(f"No sampled listings available for {selected_state}.")
        else:
            suffix = f" — {selected_state}" if selected_state != "All US Jurisdictions" else ""
            st.plotly_chart(
                price_distribution_histogram(filtered_sample, title=f"Sale Price Distribution{suffix}"),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    # Bottom Tabbed Drawer
    tab_corr, tab_vol, tab_table = st.tabs(
        ["Size vs. Price Correlation", "Market Volume by State", "Benchmark Directory"]
    )
    with tab_corr:
        if filtered_sample.empty:
            st.info(f"No sampled listings available for {selected_state}.")
        else:
            suffix = f" — {selected_state}" if selected_state != "All US Jurisdictions" else ""
            st.plotly_chart(
                size_vs_price_scatter(filtered_sample, title=f"Living Area vs. Sale Price{suffix}"),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with tab_vol:
        st.plotly_chart(
            records_by_state_bar(state_summary, top_n=15),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with tab_table:
        dir_df = state_summary.copy()
        if selected_state != "All US Jurisdictions":
            dir_df = dir_df[dir_df["state"] == selected_state]

        display_dir = pd.DataFrame(
            {
                "State": dir_df["state"],
                "Code": dir_df["state_abbrev"],
                "Sold Listings": dir_df["record_count"].map(lambda x: f"{int(x):,}"),
                "Median Price": dir_df["median_price"].map(lambda x: f"${x:,.0f}"),
                "Mean Price": dir_df["mean_price"].map(lambda x: f"${x:,.0f}"),
                "Median $/Sq Ft": dir_df["median_ppsf"].map(lambda x: f"${x:,.0f}"),
                "Median Living Area": dir_df["median_house_size"].map(lambda x: f"{int(x):,} sq ft"),
            }
        )
        st.dataframe(display_dir, use_container_width=True, hide_index=True)
        st.download_button(
            label="Download State Benchmarks (CSV)",
            data=dir_df.to_csv(index=False).encode("utf-8"),
            file_name="estateiq_state_benchmarks.csv",
            mime="text/csv",
        )

    limitations = stats.get("limitations", [])
    if limitations:
        with st.expander("Data Coverage & Methodology Notes"):
            for item in limitations:
                st.markdown(f"- {item}")
