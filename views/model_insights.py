"""
EstateIQ — Page 4: Model Insights

Transparent machine learning performance dashboard comparing Linear Regression
and CatBoost Regressor, with error diagnostics and methodology documentation.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import (
    actual_vs_predicted_scatter,
    feature_importance_bar,
    residual_distribution_histogram,
    state_error_bar,
)
from utils.data_loader import (
    load_feature_importance,
    load_model_metadata,
    load_model_metrics,
    load_test_predictions_sample,
)


def _kpi_card(label: str, value: str, meta: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_insights() -> None:
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Model Insights</h1>
            <p class="page-subtitle">Transparent evaluation metrics, model comparison, feature importance, and residual diagnostics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics_data = load_model_metrics()
    fi_data = load_feature_importance()
    metadata = load_model_metadata()
    test_sample = load_test_predictions_sample()

    if metrics_data is None or metadata is None:
        st.error(
            "Model evaluation artifacts are missing in `models/`. Run `python train_model.py` "
            "to train the models and generate evaluation metrics."
        )
        return

    selected_model = metrics_data.get("selected_model", "CatBoost Regressor")
    best_metrics = metrics_data.get("best_metrics", {})
    split_counts = metadata.get("split_counts", {})

    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card(
            "R² Score (Test)",
            f"{best_metrics.get('r2', 0):.4f}",
            f"Selected: {selected_model}",
        )
    with c2:
        _kpi_card(
            "Mean Absolute Error",
            f"${best_metrics.get('mae', 0):,.0f}",
            f"Median AE: ${best_metrics.get('median_ae', 0):,.0f}",
        )
    with c3:
        _kpi_card(
            "Root Mean Squared Error",
            f"${best_metrics.get('rmse', 0):,.0f}",
            "Evaluated in original USD",
        )
    with c4:
        _kpi_card(
            "Training Records",
            f"{split_counts.get('train', 0):,}",
            f"Val: {split_counts.get('validation', 0):,} · Test: {split_counts.get('test', 0):,}",
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Model Comparison Table
    st.markdown('<div class="section-heading">Model Comparison (Held-Out Test Set)</div>', unsafe_allow_html=True)
    models_dict = metrics_data.get("models", {})
    comp_rows = []
    for name, m in models_dict.items():
        comp_rows.append(
            {
                "Model": f"{name} (Selected)" if name == selected_model else name,
                "R² Score": f"{m['r2']:.4f}",
                "MAE (USD)": f"${m['mae']:,.0f}",
                "RMSE (USD)": f"${m['rmse']:,.0f}",
                "Median AE (USD)": f"${m['median_ae']:,.0f}",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # Row 1: Actual vs Predicted + Feature Importance
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        if test_sample is not None and not test_sample.empty:
            st.plotly_chart(
                actual_vs_predicted_scatter(test_sample),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        else:
            st.info("Test prediction sample is unavailable.")

    with r1_c2:
        if fi_data:
            st.plotly_chart(
                feature_importance_bar(fi_data),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.caption(
                "Note: Global feature importance reflects average split contribution across the entire training dataset; "
                "it does not explain why a single individual property received its specific price."
            )
        else:
            st.info("Feature importance data is unavailable.")

    # Row 2: Residual Distribution + Prediction Error by State
    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        if test_sample is not None and not test_sample.empty:
            st.plotly_chart(
                residual_distribution_histogram(test_sample),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        else:
            st.info("Residual distribution data is unavailable.")

    with r2_c2:
        state_errors = metrics_data.get("state_errors", [])
        if state_errors:
            st.plotly_chart(
                state_error_bar(state_errors, top_n=15),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        else:
            st.info("Per-state test error data is unavailable.")

    # Methodology & Limitations Explanations
    st.markdown('<div class="section-heading">Methodology &amp; Model Documentation</div>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        st.markdown(
            f"""
            <div class="eiq-card">
                <div style="font-weight: 600; font-size: 15px; margin-bottom: 8px; color: #0F172A;">
                    Why {selected_model} Was Selected
                </div>
                <p style="font-size: 13px; color: #475569; line-height: 1.6; margin-bottom: 10px;">
                    <strong>CatBoost Regressor</strong> handles high-cardinality geographic categories
                    (<code>state</code>, <code>city</code>, <code>zip_code</code>) natively using ordered target statistics
                    and captures non-linear interactions between location and living area (<code>house_size</code>,
                    <code>bed</code>, <code>bath</code>, <code>acre_lot</code>). Unlike Linear Regression, which assumes
                    additive linear effects, gradient-boosted trees model regional price-per-square-foot differences directly.
                </p>
                <div style="font-weight: 600; font-size: 14px; margin-bottom: 6px; color: #0F172A;">
                    Training &amp; Evaluation Setup
                </div>
                <p style="font-size: 13px; color: #475569; line-height: 1.6; margin: 0;">
                    Trained on <code>log1p(price)</code> to stabilize variance across skewed residential prices ($25K–$5M),
                    with predictions inverted back to USD via <code>expm1</code>. Split strategy: {metadata.get('split_strategy', '')}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with e2:
        limitations = metadata.get("dataset_limitations", [])
        lim_html = "".join(f"<li>{item}</li>" for item in limitations)
        st.markdown(
            f"""
            <div class="eiq-card">
                <div style="font-weight: 600; font-size: 15px; margin-bottom: 8px; color: #0F172A;">
                    Understanding the Metrics
                </div>
                <ul style="font-size: 13px; color: #475569; line-height: 1.55; padding-left: 18px; margin-bottom: 10px;">
                    <li><strong>R² Score:</strong> Proportion of price variance explained by the model (1.0 is ideal).</li>
                    <li><strong>MAE:</strong> Average absolute dollar difference between predicted and actual prices.</li>
                    <li><strong>RMSE:</strong> Square root of average squared errors; penalizes large misses more heavily.</li>
                    <li><strong>Median AE:</strong> Typical error for the middle property, less affected by luxury outliers.</li>
                </ul>
                <div style="font-weight: 600; font-size: 14px; margin-bottom: 6px; color: #0F172A;">
                    Key Limitations
                </div>
                <ul style="font-size: 12.5px; color: #64748B; line-height: 1.55; padding-left: 18px; margin: 0;">
                    {lim_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
