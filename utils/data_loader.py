"""
EstateIQ — Cached Data & Model Loaders

Provides Streamlit-cached loading functions for processed analytics datasets,
geographic hierarchies, trained model artifacts, and evaluation metadata.
Handles missing files gracefully without fabricating fallback data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_dataset_stats() -> dict[str, Any] | None:
    """Load precomputed dataset statistics and documented limitations."""
    data = _load_json(PROCESSED_DIR / "dataset_stats.json")
    return data if isinstance(data, dict) else None


@st.cache_data(show_spinner=False)
def load_geo_hierarchy() -> dict[str, Any] | None:
    """Load cascading State -> City -> ZIP hierarchy and regional median prices."""
    data = _load_json(PROCESSED_DIR / "geo_hierarchy.json")
    return data if isinstance(data, dict) else None


@st.cache_data(show_spinner=False)
def load_state_summary() -> pd.DataFrame | None:
    """Load precomputed state-level summary statistics."""
    path = PROCESSED_DIR / "state_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_city_summary() -> pd.DataFrame | None:
    """Load precomputed city-level summary statistics."""
    path = PROCESSED_DIR / "city_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_bed_summary() -> pd.DataFrame | None:
    """Load precomputed bedroom-level summary statistics."""
    path = PROCESSED_DIR / "bed_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_dashboard_sample() -> pd.DataFrame | None:
    """Load representative sampled records for interactive scatter/histogram plots."""
    path = PROCESSED_DIR / "dashboard_sample.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["zip_code"] = df["zip_code"].astype(str).str.zfill(5)
    return df


@st.cache_data(show_spinner=False)
def load_cleaned_housing() -> pd.DataFrame | None:
    """Load the cleaned modeling dataset for dynamic Market Analytics filtering."""
    path = PROCESSED_DIR / "cleaned_housing.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["zip_code"] = df["zip_code"].astype(str).str.zfill(5)
    return df


@st.cache_data(show_spinner=False)
def load_model_metrics() -> dict[str, Any] | None:
    """Load model comparison metrics and per-state test error breakdown."""
    data = _load_json(MODELS_DIR / "metrics.json")
    return data if isinstance(data, dict) else None


@st.cache_data(show_spinner=False)
def load_feature_importance() -> list[dict[str, Any]] | None:
    """Load global feature importance scores."""
    data = _load_json(MODELS_DIR / "feature_importance.json")
    return data if isinstance(data, list) else None


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict[str, Any] | None:
    """Load model training metadata, split details, and configuration."""
    data = _load_json(MODELS_DIR / "metadata.json")
    return data if isinstance(data, dict) else None


@st.cache_data(show_spinner=False)
def load_test_predictions_sample() -> pd.DataFrame | None:
    """Load held-out test set sample with actual, predicted, and residual values."""
    path = MODELS_DIR / "test_predictions_sample.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_resource(show_spinner="Loading valuation model...")
def load_trained_model() -> tuple[Any | None, str | None]:
    """
    Load the persisted ML model once per server session.

    Returns (model_object, model_type) where model_type is 'catboost' or 'sklearn',
    or (None, None) if no trained model artifact is found.
    """
    cb_path = MODELS_DIR / "model.cbm"
    if cb_path.exists():
        model = CatBoostRegressor()
        model.load_model(str(cb_path))
        return model, "catboost"

    lr_path = MODELS_DIR / "model_lr.joblib"
    if lr_path.exists():
        model = joblib.load(lr_path)
        return model, "sklearn"

    return None, None
