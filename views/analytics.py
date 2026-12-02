"""
EstateIQ — Page 3: Market Analytics

Interactive real estate market exploration with dynamic filtering by
state, city, bedroom count, price range, and house size range.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import (
    median_by_category_bar,
    price_distribution_histogram,
    size_vs_price_scatter,
    us_choropleth_median_price,
)
from utils.data_loader import load_cleaned_housing


def render_analytics() -> None:
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Market Analytics</h1>
            <p class="page-subtitle">Filter and compare residential property prices, living areas, and regional valuation benchmarks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = load_cleaned_housing()
    if df is None or df.empty:
        st.error(
            "Cleaned housing dataset (`data/processed/cleaned_housing.parquet`) is missing. "
            "Run `python preprocess.py` first."
        )
        return

    # Filter bar inside a clean card
    with st.container():
        st.markdown('<div class="eiq-card">', unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1.1, 1.1, 1.0])
        with f1:
            states = ["All States"] + sorted(df["state"].unique().tolist())
            sel_state = st.selectbox("State", options=states, index=0, key="analytics_state")

        with f2:
            if sel_state == "All States":
                city_options = ["All Cities"]
            else:
                state_cities = sorted(df.loc[df["state"] == sel_state, "city"].unique().tolist())
                city_options = ["All Cities"] + state_cities
            sel_city = st.selectbox("City", options=city_options, index=0, key="analytics_city")

        with f3:
            bed_vals = sorted(df["bed"].unique().tolist())
            sel_beds = st.multiselect(
                "Bedrooms",
                options=bed_vals,
                default=[],
                placeholder="All bedroom counts",
                key="analytics_beds",
            )

        f4, f5 = st.columns(2)
        min_p, max_p = int(df["price"].min()), int(df["price"].max())
        min_s, max_s = int(df["house_size"].min()), int(df["house_size"].max())
        with f4:
            price_range = st.slider(
                "Property Price Range (USD)",
                min_value=min_p,
                max_value=max_p,
                value=(min_p, max_p),
                step=25_000,
                format="$%d",
                key="analytics_price",
            )
        with f5:
            size_range = st.slider(
                "House Size Range (sq ft)",
                min_value=min_s,
                max_value=max_s,
                value=(min_s, max_s),
                step=100,
                format="%d sq ft",
                key="analytics_size",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # Apply filters
    mask = df["price"].between(price_range[0], price_range[1]) & df["house_size"].between(
        size_range[0], size_range[1]
    )
    if sel_state != "All States":
        mask &= df["state"] == sel_state
    if sel_city != "All Cities":
        mask &= df["city"] == sel_city
    if sel_beds:
        mask &= df["bed"].isin(sel_beds)

    filtered = df[mask]

    if filtered.empty:
        st.warning(
            "No properties match the selected filter criteria. Adjust the price, house size, "
            "or geographic filters to view market analytics."
        )
        return

    # Summary strip
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Matching Properties", f"{len(filtered):,}")
    s2.metric("Median Price", f"${filtered['price'].median():,.0f}")
    s3.metric("Median Size", f"{filtered['house_size'].median():,.0f} sq ft")
    s4.metric("Median $/Sq Ft", f"${filtered['price_per_sqft'].median():,.0f}")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Dynamic aggregations
    state_agg = (
        filtered.groupby(["state", "state_abbrev"], as_index=False)
        .agg(
            record_count=("price", "count"),
            median_price=("price", "median"),
            median_ppsf=("price_per_sqft", "median"),
        )
    )
    city_agg = (
        filtered.groupby(["state", "city"], as_index=False)
        .agg(
            record_count=("price", "count"),
            median_price=("price", "median"),
            median_ppsf=("price_per_sqft", "median"),
        )
    )
    # Show top cities with at least 5 records when broad, or all matching if narrow
    if len(city_agg) > 15:
        qualifying_cities = city_agg[city_agg["record_count"] >= 5]
        if not qualifying_cities.empty:
            city_agg = qualifying_cities
    top_cities = city_agg.sort_values("median_price", ascending=False).head(12).sort_values(
        "median_price", ascending=True
    )
    top_cities["city_label"] = top_cities["city"] + ", " + top_cities["state"]

    bed_agg = (
        filtered.groupby("bed", as_index=False)
        .agg(median_price=("price", "median"), count=("price", "count"))
        .sort_values("bed")
    )

    # Row 1: Geographic Map + Top States / Cities
    r1_c1, r1_c2 = st.columns([1.25, 1.0])
    with r1_c1:
        st.plotly_chart(
            us_choropleth_median_price(state_agg, title="Filtered Median Price by State"),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with r1_c2:
        top_states = state_agg.sort_values("median_price", ascending=False).head(12).sort_values(
            "median_price", ascending=True
        )
        st.plotly_chart(
            median_by_category_bar(
                top_states,
                x_col="state",
                y_col="median_price",
                title="Median Property Price by State (Top 12)",
                y_title="Median Price (USD)",
                horizontal=True,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # Row 2: Median Price by City + Median Price by Bedroom Count
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(
            median_by_category_bar(
                top_cities,
                x_col="city_label",
                y_col="median_price",
                title="Median Property Price by City (Top 12)",
                y_title="Median Price (USD)",
                horizontal=True,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with r2_c2:
        st.plotly_chart(
            median_by_category_bar(
                bed_agg,
                x_col="bed",
                y_col="median_price",
                title="Median Property Price by Bedroom Count",
                x_title="Bedrooms",
                y_title="Median Price (USD)",
                horizontal=False,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # Row 3: Median Price per Sq Ft by Region + House Size vs Price
    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        ppsf_top = state_agg.sort_values("median_ppsf", ascending=False).head(12).sort_values(
            "median_ppsf", ascending=True
        )
        st.plotly_chart(
            median_by_category_bar(
                ppsf_top,
                x_col="state",
                y_col="median_ppsf",
                title="Median Price per Sq Ft by State (Top 12)",
                y_title="Median Price / Sq Ft (USD)",
                horizontal=True,
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with r3_c2:
        st.plotly_chart(
            size_vs_price_scatter(filtered, title="House Size vs. Property Price (Filtered)"),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # Row 4: Price Distribution
    st.plotly_chart(
        price_distribution_histogram(filtered, title="Filtered Property Price Distribution"),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.info(
        "Historical time-series trend note: The raw dataset's `prev_sold_date` field reflects a prior sale date "
        "(and contains noisy/erroneous future dates) rather than a verified transaction timestamp for the recorded price. "
        "To avoid presenting misleading market trends, a synthetic time-series chart is intentionally omitted."
    )
