"""
EstateIQ — Plotly Chart Builders

All visualizations follow the EstateIQ design system:
- White/transparent backgrounds
- Royal Blue (#2563EB) primary accent
- Muted Slate (#64748B) axis labels and #E2E8F0 gridlines
- Consistent typography and USD currency formatting
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROYAL_BLUE = "#10B981"
INDIGO = "#34D399"
SLATE_DARK = "#FFFFFF"
SLATE_MUTED = "#D4D4D8"
GRID_COLOR = "#27272A"
POSITIVE_GREEN = "#34D399"
NEGATIVE_RED = "#F87171"

BLUE_SCALE = [
    [0.0, "#141419"],
    [0.25, "#064E3B"],
    [0.5, "#047857"],
    [0.75, "#10B981"],
    [1.0, "#6EE7B7"],
]


def _apply_layout(
    fig: go.Figure,
    title: str,
    height: int = 380,
    xaxis_title: str = "",
    yaxis_title: str = "",
) -> go.Figure:
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 15, "color": SLATE_DARK, "family": "Plus Jakarta Sans, sans-serif"},
            "x": 0.0,
            "xanchor": "left",
        },
        height=height,
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#141419",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": SLATE_MUTED, "size": 12},
        xaxis={
            "title": xaxis_title,
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "tickfont": {"color": SLATE_MUTED},
            "title_font": {"color": SLATE_MUTED, "size": 12},
        },
        yaxis={
            "title": yaxis_title,
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "tickfont": {"color": SLATE_MUTED},
            "title_font": {"color": SLATE_MUTED, "size": 12},
        },
        hoverlabel={
            "bgcolor": "#18181B",
            "bordercolor": "#3F3F46",
            "font": {"color": "#F4F4F5", "family": "Plus Jakarta Sans, sans-serif", "size": 12},
        },
    )
    return fig


def us_choropleth_median_price(state_df: pd.DataFrame, title: str = "Median Property Price by State") -> go.Figure:
    """Interactive US choropleth map of median residential property prices."""
    fig = px.choropleth(
        state_df,
        locations="state_abbrev",
        locationmode="USA-states",
        color="median_price",
        scope="usa",
        color_continuous_scale=BLUE_SCALE,
        hover_name="state",
        custom_data=["record_count", "median_ppsf"],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Median Price: $%{z:,.0f}<br>"
            "Median $/Sq Ft: $%{customdata[1]:,.0f}<br>"
            "Records: %{customdata[0]:,}<extra></extra>"
        ),
        marker_line_color="#27272A",
        marker_line_width=0.8,
    )
    fig.update_layout(
        geo={
            "bgcolor": "rgba(0,0,0,0)",
            "lakecolor": "#0A0A0D",
            "landcolor": "#18181B",
            "showlakes": True,
        },
        coloraxis_colorbar={
            "title": {"text": "Median ($)", "font": {"size": 11, "color": SLATE_MUTED}},
            "tickprefix": "$",
            "tickformat": ",.0f",
            "tickfont": {"color": SLATE_MUTED},
            "len": 0.75,
        },
    )
    return _apply_layout(fig, title=title, height=400)


def top_states_bar(state_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal bar chart of top N states by median property price."""
    top = state_df.sort_values("median_price", ascending=False).head(top_n).sort_values("median_price", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top["median_price"],
            y=top["state"],
            orientation="h",
            marker_color=ROYAL_BLUE,
            customdata=top["record_count"],
            hovertemplate="<b>%{y}</b><br>Median Price: $%{x:,.0f}<br>Records: %{customdata:,}<extra></extra>",
        )
    )
    fig = _apply_layout(
        fig,
        title=f"Top {top_n} States by Median Property Price",
        height=400,
        xaxis_title="Median Price (USD)",
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def price_distribution_histogram(df: pd.DataFrame, title: str = "Property Price Distribution") -> go.Figure:
    """Histogram of residential property prices."""
    fig = px.histogram(
        df,
        x="price",
        nbins=45,
        color_discrete_sequence=[ROYAL_BLUE],
    )
    fig.update_traces(
        marker_line_color="#FFFFFF",
        marker_line_width=0.6,
        hovertemplate="Price Range: $%{x:,.0f}<br>Properties: %{y:,}<extra></extra>",
    )
    fig = _apply_layout(
        fig,
        title=title,
        height=360,
        xaxis_title="Property Price (USD)",
        yaxis_title="Property Count",
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return fig


def size_vs_price_scatter(df: pd.DataFrame, max_points: int = 4000, title: str = "House Size vs. Property Price") -> go.Figure:
    """Sampled scatter plot of house size (sq ft) vs. price (USD)."""
    plot_df = df.sample(n=min(max_points, len(df)), random_state=42) if len(df) > max_points else df
    fig = px.scatter(
        plot_df,
        x="house_size",
        y="price",
        color_discrete_sequence=[ROYAL_BLUE],
        opacity=0.45,
        custom_data=["state", "city", "bed", "bath"],
    )
    fig.update_traces(
        marker={"size": 5},
        hovertemplate=(
            "<b>%{customdata[1]}, %{customdata[0]}</b><br>"
            "Price: $%{y:,.0f}<br>"
            "Size: %{x:,.0f} sq ft<br>"
            "Specs: %{customdata[2]} bd / %{customdata[3]} ba<extra></extra>"
        ),
    )
    fig = _apply_layout(
        fig,
        title=title,
        height=360,
        xaxis_title="House Size (sq ft)",
        yaxis_title="Property Price (USD)",
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(tickformat=",d")
    return fig


def records_by_state_bar(state_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Bar chart of property record counts by state."""
    top = state_df.sort_values("record_count", ascending=False).head(top_n)
    fig = go.Figure(
        go.Bar(
            x=top["state_abbrev"],
            y=top["record_count"],
            marker_color=INDIGO,
            customdata=top["state"],
            hovertemplate="<b>%{customdata}</b><br>Records: %{y:,}<extra></extra>",
        )
    )
    fig = _apply_layout(
        fig,
        title=f"Property Record Distribution (Top {top_n} States)",
        height=360,
        xaxis_title="State",
        yaxis_title="Cleaned Records",
    )
    fig.update_yaxes(tickformat=",d")
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def prediction_comparison_bar(
    predicted_price: float,
    city_median: float | None,
    state_median: float | None,
    city_name: str,
    state_name: str,
) -> go.Figure:
    """Compare predicted property value against city and state median prices."""
    labels = ["Predicted Value"]
    values = [predicted_price]
    colors = [ROYAL_BLUE]

    if city_median is not None:
        labels.append(f"{city_name} Median")
        values.append(city_median)
        colors.append("#94A3B8")

    if state_median is not None:
        labels.append(f"{state_name} Median")
        values.append(state_median)
        colors.append("#CBD5E1")

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"${v:,.0f}" for v in values],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Value: $%{y:,.0f}<extra></extra>",
        )
    )
    fig = _apply_layout(
        fig,
        title="Valuation vs. Regional Market Medians",
        height=340,
        yaxis_title="Price (USD)",
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", range=[0, max(values) * 1.18])
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def what_if_comparison_chart(what_if_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing hypothetical What-If scenario valuations vs baseline."""
    colors = [
        POSITIVE_GREEN if d >= 0 else NEGATIVE_RED
        for d in what_if_df["difference"]
    ]
    fig = go.Figure(
        go.Bar(
            x=what_if_df["scenario"],
            y=what_if_df["difference"],
            marker_color=colors,
            text=[f"{'+' if d >= 0 else ''}${d:,.0f}" for d in what_if_df["difference"]],
            textposition="outside",
            customdata=what_if_df[["modified_price", "pct_change"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Estimated Change: $%{y:+,.0f} (%{customdata[1]:+.1f}%)<br>"
                "New Predicted Value: $%{customdata[0]:,.0f}<extra></extra>"
            ),
        )
    )
    fig = _apply_layout(
        fig,
        title="Hypothetical Feature Impact (Model Simulation)",
        height=320,
        yaxis_title="Estimated Price Difference (USD)",
    )
    min_d = min(0.0, float(what_if_df["difference"].min()))
    max_d = max(0.0, float(what_if_df["difference"].max()))
    pad = max(abs(max_d - min_d) * 0.22, 5000.0)
    fig.update_yaxes(tickprefix="$", tickformat="+,.0f", range=[min_d - pad * 0.3, max_d + pad])
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def median_by_category_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_title: str = "",
    y_title: str = "Median Price (USD)",
    is_currency: bool = True,
    horizontal: bool = False,
) -> go.Figure:
    """Generic clean bar chart for Market Analytics comparisons."""
    if horizontal:
        fig = go.Figure(
            go.Bar(
                x=df[y_col],
                y=df[x_col],
                orientation="h",
                marker_color=ROYAL_BLUE,
                hovertemplate="<b>%{y}</b><br>Value: " + ("$%{x:,.0f}" if is_currency else "%{x:,.2f}") + "<extra></extra>",
            )
        )
        fig = _apply_layout(fig, title=title, height=370, xaxis_title=y_title, yaxis_title=x_title)
        if is_currency:
            fig.update_xaxes(tickprefix="$", tickformat=",.0f")
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    else:
        fig = go.Figure(
            go.Bar(
                x=df[x_col].astype(str),
                y=df[y_col],
                marker_color=ROYAL_BLUE,
                hovertemplate="<b>%{x}</b><br>Value: " + ("$%{y:,.0f}" if is_currency else "%{y:,.2f}") + "<extra></extra>",
            )
        )
        fig = _apply_layout(fig, title=title, height=370, xaxis_title=x_title, yaxis_title=y_title)
        if is_currency:
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def actual_vs_predicted_scatter(test_df: pd.DataFrame) -> go.Figure:
    """Actual vs. predicted scatter plot with y=x reference line."""
    max_val = float(max(test_df["actual_price"].quantile(0.99), test_df["predicted_price"].quantile(0.99)))
    plot_df = test_df[(test_df["actual_price"] <= max_val) & (test_df["predicted_price"] <= max_val)]
    if len(plot_df) > 3000:
        plot_df = plot_df.sample(n=3000, random_state=42)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=plot_df["actual_price"],
            y=plot_df["predicted_price"],
            mode="markers",
            marker={"color": ROYAL_BLUE, "size": 5, "opacity": 0.4},
            name="Test Properties",
            hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line={"color": NEGATIVE_RED, "dash": "dash", "width": 1.8},
            name="Ideal (Actual = Predicted)",
        )
    )
    fig = _apply_layout(
        fig,
        title="Actual vs. Predicted Property Prices (Held-Out Test Sample)",
        height=390,
        xaxis_title="Actual Price (USD)",
        yaxis_title="Predicted Price (USD)",
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0})
    return fig


def feature_importance_bar(fi_list: list[dict]) -> go.Figure:
    """Horizontal bar chart of global model feature importance."""
    df = pd.DataFrame(fi_list).sort_values("importance", ascending=True)
    label_map = {
        "house_size": "House Size (sq ft)",
        "zip_code": "ZIP Code",
        "city": "City",
        "state": "State",
        "bath": "Bathrooms",
        "bed": "Bedrooms",
        "acre_lot": "Lot Size (acres)",
    }
    df["label"] = df["feature"].map(lambda x: label_map.get(x, x))
    fig = go.Figure(
        go.Bar(
            x=df["importance"],
            y=df["label"],
            orientation="h",
            marker_color=ROYAL_BLUE,
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
        )
    )
    fig = _apply_layout(
        fig,
        title="Global Feature Importance (CatBoost)",
        height=390,
        xaxis_title="Relative Importance (%)",
    )
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def residual_distribution_histogram(test_df: pd.DataFrame) -> go.Figure:
    """Histogram of prediction residuals (Actual - Predicted) trimmed to 1st–99th pct for readability."""
    q_low, q_high = test_df["residual"].quantile([0.01, 0.99])
    trimmed = test_df[test_df["residual"].between(q_low, q_high)]
    fig = px.histogram(
        trimmed,
        x="residual",
        nbins=50,
        color_discrete_sequence=[INDIGO],
    )
    fig.add_vline(x=0, line_dash="dash", line_color=SLATE_DARK, line_width=1.5)
    fig.update_traces(
        marker_line_color="#FFFFFF",
        marker_line_width=0.5,
        hovertemplate="Residual: $%{x:,.0f}<br>Count: %{y:,}<extra></extra>",
    )
    fig = _apply_layout(
        fig,
        title="Prediction Residual Distribution (Actual − Predicted, 1st–99th Pct)",
        height=360,
        xaxis_title="Residual Error (USD)",
        yaxis_title="Test Property Count",
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return fig


def state_error_bar(state_errors: list[dict], top_n: int = 15) -> go.Figure:
    """Bar chart of Mean Absolute Error by state (for states with >= 30 test records)."""
    df = pd.DataFrame(state_errors).sort_values("mae", ascending=False).head(top_n).sort_values("mae", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["mae"],
            y=df["state"],
            orientation="h",
            marker_color=ROYAL_BLUE,
            customdata=df[["test_count", "median_ae"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "MAE: $%{x:,.0f}<br>"
                "Median AE: $%{customdata[1]:,.0f}<br>"
                "Test Records: %{customdata[0]:,}<extra></extra>"
            ),
        )
    )
    fig = _apply_layout(
        fig,
        title=f"Test Mean Absolute Error by State (Top {top_n}, n ≥ 30)",
        height=360,
        xaxis_title="Mean Absolute Error (USD)",
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig
