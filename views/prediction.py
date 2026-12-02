"""
EstateIQ Terminal — Valuation Engine

Automated residential property valuation with cascading US geography,
regional market benchmarks, live scenario testing, and comparable sold listings.
"""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from utils.charts import prediction_comparison_bar, what_if_comparison_chart
from utils.data_loader import (
    load_cleaned_housing,
    load_geo_hierarchy,
    load_model_metadata,
    load_trained_model,
)
from utils.predictor import (
    PropertyInput,
    predict_single_property,
    run_what_if_scenarios,
    validate_property_input,
)


def _reset_form_state(default_state: str, default_city: str, default_zip: str) -> None:
    st.session_state["pred_state"] = default_state
    st.session_state["pred_city"] = default_city
    st.session_state["pred_zip"] = default_zip
    st.session_state["pred_bed"] = 3
    st.session_state["pred_bath"] = 2.0
    st.session_state["pred_sqft"] = 1850
    st.session_state["pred_acre"] = 0.25
    st.session_state.pop("last_prediction", None)


def _get_comparable_sales(prop: PropertyInput, limit: int = 12) -> pd.DataFrame:
    """Fetch real sold properties from the same city & state sorted by size/bedroom similarity."""
    df = load_cleaned_housing()
    if df is None or df.empty:
        return pd.DataFrame()

    city_df = df[(df["state"] == prop.state) & (df["city"] == prop.city)].copy()
    if city_df.empty:
        return pd.DataFrame()

    city_df["size_diff"] = (city_df["house_size"] - prop.house_size).abs()
    city_df["bed_diff"] = (city_df["bed"] - prop.bed).abs()
    comps = city_df.sort_values(["bed_diff", "size_diff"]).head(limit)
    return comps[["zip_code", "bed", "bath", "house_size", "acre_lot", "price", "price_per_sqft"]]


def render_prediction() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="scope-badge">ML Valuation Engine</div>
            <h1 class="page-title">Property Valuation Studio</h1>
            <p class="page-subtitle">Configure a US residential address and structural footprint to generate an instant market estimate, regional comparison, and comparable sales.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, model_type = load_trained_model()
    geo_data = load_geo_hierarchy()
    metadata = load_model_metadata()

    if model is None or model_type is None:
        st.error("Valuation model not found. Run `python train_model.py` to generate `models/model.cbm`.")
        return

    if geo_data is None:
        st.error("Geographic index missing. Run `python preprocess.py` first.")
        return

    hierarchy: dict[str, dict[str, list[str]]] = geo_data.get("hierarchy", {})
    state_stats: dict = geo_data.get("state_stats", {})
    city_stats: dict = geo_data.get("city_stats", {})

    states_list = sorted(hierarchy.keys())
    if not states_list:
        st.error("No supported states found in geographic index.")
        return

    default_state = "California" if "California" in hierarchy else states_list[0]
    default_cities = sorted(hierarchy[default_state].keys())
    default_city = "Los Angeles" if "Los Angeles" in hierarchy[default_state] else default_cities[0]
    default_zip = hierarchy[default_state][default_city][0]

    if "pred_state" not in st.session_state or st.session_state["pred_state"] not in hierarchy:
        st.session_state["pred_state"] = default_state

    left_col, right_col = st.columns([1.0, 1.4], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size: 14px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #10B981; margin-bottom: 10px;">Geography &amp; ZIP</div>',
                unsafe_allow_html=True,
            )

            selected_state = st.selectbox("State", options=states_list, key="pred_state")

            available_cities = sorted(hierarchy[selected_state].keys())
            if "pred_city" not in st.session_state or st.session_state["pred_city"] not in available_cities:
                st.session_state["pred_city"] = available_cities[0]

            selected_city = st.selectbox("City", options=available_cities, key="pred_city")

            available_zips = hierarchy[selected_state][selected_city]
            if "pred_zip" not in st.session_state or st.session_state["pred_zip"] not in available_zips:
                st.session_state["pred_zip"] = available_zips[0]

            selected_zip = st.selectbox("ZIP Code", options=available_zips, key="pred_zip")

            city_meta = city_stats.get(selected_state, {}).get(selected_city)
            if city_meta:
                st.caption(
                    f"{selected_city}, {selected_state}: {int(city_meta['count']):,} local sold records · "
                    f"Median ${float(city_meta['median_price']):,.0f}"
                )

            st.markdown(
                '<div style="font-size: 14px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #10B981; margin: 16px 0 10px 0;">Physical Footprint</div>',
                unsafe_allow_html=True,
            )

            num_c1, num_c2 = st.columns(2)
            with num_c1:
                bedrooms = st.number_input(
                    "Bedrooms",
                    min_value=1,
                    max_value=10,
                    value=int(st.session_state.get("pred_bed", 3)),
                    step=1,
                    key="pred_bed",
                )
                house_size = st.number_input(
                    "Living Area (sq ft)",
                    min_value=300,
                    max_value=15000,
                    value=int(st.session_state.get("pred_sqft", 1850)),
                    step=50,
                    key="pred_sqft",
                )
            with num_c2:
                bathrooms = st.number_input(
                    "Bathrooms",
                    min_value=1.0,
                    max_value=10.0,
                    value=float(st.session_state.get("pred_bath", 2.0)),
                    step=0.5,
                    key="pred_bath",
                )
                acre_lot = st.number_input(
                    "Lot Size (acres)",
                    min_value=0.01,
                    max_value=100.0,
                    value=float(st.session_state.get("pred_acre", 0.25)),
                    step=0.05,
                    format="%.2f",
                    key="pred_acre",
                )

            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
            btn_c1, btn_c2 = st.columns([2.2, 1.0])
            with btn_c1:
                predict_clicked = st.button(
                    "Run Valuation",
                    type="primary",
                    use_container_width=True,
                )
            with btn_c2:
                st.button(
                    "Clear",
                    type="secondary",
                    use_container_width=True,
                    on_click=_reset_form_state,
                    args=(default_state, default_city, default_zip),
                )

    target_transform = (
        metadata.get("target_transform", "log1p / expm1")
        if metadata
        else "log1p / expm1"
    )

    if predict_clicked:
        prop_input = PropertyInput(
            state=selected_state,
            city=selected_city,
            zip_code=selected_zip,
            bed=int(bedrooms),
            bath=float(bathrooms),
            house_size=int(house_size),
            acre_lot=float(acre_lot),
        )
        errors = validate_property_input(prop_input, geo_data)
        if errors:
            for err in errors:
                st.error(err)
        else:
            try:
                predicted_val = predict_single_property(
                    model, prop_input, target_transform=target_transform
                )
                st.session_state["last_prediction"] = {
                    "input": prop_input,
                    "predicted_price": predicted_val,
                }
            except Exception as exc:
                st.error(f"Valuation failed: {exc}")

    with right_col:
        last_pred = st.session_state.get("last_prediction")
        if not last_pred:
            st.markdown(
                """
                <div class="eiq-card" style="text-align: center; padding: 72px 28px;">
                    <div style="font-size: 18px; font-weight: 600; color: #F4F4F5; margin-bottom: 8px;">
                        Awaiting Property Parameters
                    </div>
                    <p style="font-size: 14px; color: #A1A1AA; max-width: 440px; margin: 0 auto; line-height: 1.6;">
                        Select a state, city, ZIP code, and property dimensions on the left, then click
                        <strong style="color: #10B981;">Run Valuation</strong> to generate an automated estimate.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        prop: PropertyInput = last_pred["input"]
        pred_price: float = last_pred["predicted_price"]
        est_ppsf = pred_price / prop.house_size

        state_info = state_stats.get(prop.state)
        city_info = city_stats.get(prop.state, {}).get(prop.city)

        state_median = float(state_info["median_price"]) if state_info else None
        city_median = float(city_info["median_price"]) if city_info else None
        city_count = int(city_info["count"]) if city_info else 0

        ref_median = city_median if city_median is not None else state_median
        ref_label = f"{prop.city} median" if city_median is not None else f"{prop.state} median"

        if ref_median and ref_median > 0:
            pct_diff = ((pred_price - ref_median) / ref_median) * 100.0
            diff_cls = "delta-positive" if pct_diff >= 0 else "delta-negative"
            diff_text = f'<span class="{diff_cls}">{pct_diff:+.1f}%</span> vs. {ref_label} (${ref_median:,.0f})'
        else:
            diff_text = "Regional median benchmark unavailable"

        st.markdown(
            f"""
            <div class="prediction-hero">
                <div class="prediction-hero-label">Estimated Market Value</div>
                <div class="prediction-hero-value">${pred_price:,.0f}</div>
                <div class="prediction-hero-sub">
                    <strong>${est_ppsf:,.0f} / sq ft</strong> &nbsp;·&nbsp; {diff_text}
                </div>
                <div class="spec-pills">
                    <span class="spec-pill">{prop.city}, {prop.state} {prop.zip_code}</span>
                    <span class="spec-pill">{prop.bed} Bed</span>
                    <span class="spec-pill">{prop.bath:g} Bath</span>
                    <span class="spec-pill">{prop.house_size:,} sq ft</span>
                    <span class="spec-pill">{prop.acre_lot:.2f} ac</span>
                </div>
                <div class="disclaimer-box">
                    This estimate is generated by a machine learning model trained on historical real estate data.
                    It is not a certified appraisal or a guaranteed current market price.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_bench, tab_sim, tab_comps = st.tabs(
            ["Regional Benchmarks", "Scenario Lab", "Local Comps"]
        )

        with tab_bench:
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric(
                    label=f"{prop.city} Median",
                    value=f"${city_median:,.0f}" if city_median else "Unavailable",
                    help=f"Based on {city_count:,} sold records in {prop.city}" if city_median else None,
                )
            with m2:
                st.metric(
                    label=f"{prop.state} Median",
                    value=f"${state_median:,.0f}" if state_median else "Unavailable",
                )
            with m3:
                st.metric(label="Estimated $/Sq Ft", value=f"${est_ppsf:,.0f}")

            st.plotly_chart(
                prediction_comparison_bar(
                    predicted_price=pred_price,
                    city_median=city_median,
                    state_median=state_median,
                    city_name=prop.city,
                    state_name=prop.state,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            report_payload = {
                "location": {"state": prop.state, "city": prop.city, "zip_code": prop.zip_code},
                "specifications": {
                    "bedrooms": prop.bed,
                    "bathrooms": prop.bath,
                    "house_size_sqft": prop.house_size,
                    "acre_lot": prop.acre_lot,
                },
                "valuation": {
                    "estimated_price_usd": pred_price,
                    "estimated_price_per_sqft": round(est_ppsf, 2),
                    "city_median_usd": city_median,
                    "state_median_usd": state_median,
                },
            }
            st.download_button(
                label="Download Valuation Summary (JSON)",
                data=json.dumps(report_payload, indent=2).encode("utf-8"),
                file_name=f"estateiq_valuation_{prop.zip_code}.json",
                mime="application/json",
            )

        with tab_sim:
            st.caption(
                "Hypothetical model scenarios based on historical patterns—not guaranteed renovation returns."
            )
            what_if_df = run_what_if_scenarios(
                model=model,
                base_prop=prop,
                base_prediction=pred_price,
                target_transform=target_transform,
            )
            if what_if_df.empty:
                st.info("Property specifications are at the upper supported bounds for simulation.")
            else:
                st.plotly_chart(
                    what_if_comparison_chart(what_if_df),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                display_df = what_if_df.copy()
                display_df["Original"] = display_df["original_price"].map(lambda v: f"${v:,.0f}")
                display_df["Modified"] = display_df["modified_price"].map(lambda v: f"${v:,.0f}")
                display_df["Difference"] = display_df["difference"].map(
                    lambda v: f"{'+' if v >= 0 else ''}${v:,.0f}"
                )
                display_df["Change (%)"] = display_df["pct_change"].map(lambda v: f"{v:+.1f}%")
                st.dataframe(
                    display_df[["scenario", "Original", "Modified", "Difference", "Change (%)"]].rename(
                        columns={"scenario": "Scenario"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("**Live Living Area Simulator**")
            sim_sqft = st.slider(
                "Adjust Living Area (sq ft)",
                min_value=300,
                max_value=15000,
                value=int(prop.house_size),
                step=50,
                key="sim_custom_sqft",
            )
            if sim_sqft != prop.house_size:
                sim_prop = PropertyInput(
                    state=prop.state,
                    city=prop.city,
                    zip_code=prop.zip_code,
                    bed=prop.bed,
                    bath=prop.bath,
                    house_size=int(sim_sqft),
                    acre_lot=prop.acre_lot,
                )
                sim_val = predict_single_property(model, sim_prop, target_transform=target_transform)
                sim_delta = sim_val - pred_price
                st.metric(
                    label=f"Simulated Estimate ({sim_sqft:,} sq ft)",
                    value=f"${sim_val:,.0f}",
                    delta=f"${sim_delta:+,.0f} vs. current input",
                )

        with tab_comps:
            comps_df = _get_comparable_sales(prop, limit=12)
            if comps_df.empty:
                st.info(f"No comparable sold listings found in {prop.city}, {prop.state}.")
            else:
                st.caption(
                    f"Showing {len(comps_df)} historical sold properties in {prop.city}, {prop.state} "
                    "closest in bedroom count and living area."
                )
                comps_display = pd.DataFrame(
                    {
                        "ZIP": comps_df["zip_code"],
                        "Beds": comps_df["bed"],
                        "Baths": comps_df["bath"],
                        "Size (sq ft)": comps_df["house_size"].map(lambda x: f"{int(x):,}"),
                        "Lot (ac)": comps_df["acre_lot"].map(lambda x: f"{x:.2f}"),
                        "Sold Price": comps_df["price"].map(lambda x: f"${x:,.0f}"),
                        "$/Sq Ft": comps_df["price_per_sqft"].map(lambda x: f"${x:,.0f}"),
                    }
                )
                st.dataframe(comps_display, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download Local Comps (CSV)",
                    data=comps_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"estateiq_comps_{prop.city.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )
