"""
EstateIQ — Model Training & Evaluation Pipeline

Trains and evaluates a Linear Regression baseline and a CatBoost Regressor
on the preprocessed US residential real estate dataset, then persists the
winning model and evaluation artifacts to `models/`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROCESSED_DATA_PATH = Path("data/processed/cleaned_housing.parquet")
DATASET_STATS_PATH = Path("data/processed/dataset_stats.json")
MODELS_DIR = Path("models")

CAT_FEATURES = ["state", "city", "zip_code"]
NUM_FEATURES = ["bed", "bath", "house_size", "acre_lot"]
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET_COL = "price"
RANDOM_SEED = 42


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics in original USD units."""
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "median_ae": round(float(median_absolute_error(y_true, y_pred)), 2),
    }


def train_and_evaluate() -> None:
    """Train Linear Regression and CatBoost Regressor, compare metrics, and save artifacts."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {PROCESSED_DATA_PATH}. "
            "Run `python preprocess.py` first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading processed dataset from {PROCESSED_DATA_PATH}...")
    df = pd.read_parquet(PROCESSED_DATA_PATH)

    # Ensure categorical types are clean strings
    for col in CAT_FEATURES:
        df[col] = df[col].astype(str)

    X = df[ALL_FEATURES]
    y = df[TARGET_COL].to_numpy(dtype=np.float64)

    # Reproducible 70% train / 15% validation / 15% test split stratified by state
    state_counts = df["state"].value_counts()
    stratify_labels = df["state"].where(df["state"].map(state_counts) >= 20, "_OTHER_")
    if (stratify_labels.value_counts() < 4).any():
        stratify_labels = None

    if stratify_labels is not None:
        X_train, X_temp, y_train, y_temp, _, strat_temp = train_test_split(
            X, y, stratify_labels, test_size=0.30, random_state=RANDOM_SEED, stratify=stratify_labels
        )
        strat_second = strat_temp if (strat_temp.value_counts() >= 2).all() else None
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=strat_second
        )
    else:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=RANDOM_SEED
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED
        )

    print(
        f"Split sizes -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}"
    )

    # Log-transform target to stabilize variance across skewed residential prices ($25K–$5M)
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    # ------------------------------------------------------------------
    # 1. Baseline Model: Linear Regression with OHE + StandardScaler
    # ------------------------------------------------------------------
    print("\nTraining Linear Regression baseline...")
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=25),
                CAT_FEATURES,
            ),
            ("num", StandardScaler(), NUM_FEATURES),
        ]
    )
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train, y_train_log)
    lr_pred_test = np.expm1(np.clip(lr_pipeline.predict(X_test), a_min=0.0, a_max=17.0))
    lr_metrics = compute_regression_metrics(y_test, lr_pred_test)
    print(f"Linear Regression Test Metrics: {lr_metrics}")

    # ------------------------------------------------------------------
    # 2. Primary Model: CatBoost Regressor (native categorical handling)
    # ------------------------------------------------------------------
    print("\nTraining CatBoost Regressor...")
    catboost_params: dict[str, Any] = {
        "iterations": 1500,
        "learning_rate": 0.07,
        "depth": 8,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "random_seed": RANDOM_SEED,
        "early_stopping_rounds": 75,
        "verbose": 250,
    }
    cb_model = CatBoostRegressor(**catboost_params)

    train_pool = Pool(X_train, y_train_log, cat_features=CAT_FEATURES)
    val_pool = Pool(X_val, y_val_log, cat_features=CAT_FEATURES)
    test_pool = Pool(X_test, cat_features=CAT_FEATURES)

    cb_model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    cb_pred_test = np.expm1(np.clip(cb_model.predict(test_pool), a_min=0.0, a_max=17.0))
    cb_metrics = compute_regression_metrics(y_test, cb_pred_test)
    print(f"CatBoost Test Metrics: {cb_metrics}")

    # ------------------------------------------------------------------
    # 3. Model Selection & Persistence
    # ------------------------------------------------------------------
    if cb_metrics["rmse"] <= lr_metrics["rmse"]:
        selected_model_name = "CatBoost Regressor"
        best_pred_test = cb_pred_test
        best_metrics = cb_metrics
        model_path = MODELS_DIR / "model.cbm"
        cb_model.save_model(str(model_path))
    else:
        selected_model_name = "Linear Regression"
        best_pred_test = lr_pred_test
        best_metrics = lr_metrics
        model_path = MODELS_DIR / "model_lr.joblib"
        joblib.dump(lr_pipeline, model_path)

    print(f"\nSelected best model: {selected_model_name} (saved to {model_path})")

    # Feature importance from CatBoost
    importances = cb_model.get_feature_importance(train_pool)
    fi_list = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(
            zip(ALL_FEATURES, importances), key=lambda x: x[1], reverse=True
        )
    ]
    with open(MODELS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(fi_list, f, indent=2)

    # Test evaluation sample & per-state error breakdown
    test_eval_df = X_test.copy()
    test_eval_df["actual_price"] = y_test
    test_eval_df["predicted_price"] = np.round(best_pred_test, 2)
    test_eval_df["residual"] = np.round(
        test_eval_df["actual_price"] - test_eval_df["predicted_price"], 2
    )
    test_eval_df["abs_error"] = np.abs(test_eval_df["residual"])

    state_errors = (
        test_eval_df.groupby("state", as_index=False)
        .agg(
            test_count=("actual_price", "count"),
            mae=("abs_error", "mean"),
            median_ae=("abs_error", "median"),
            median_actual=("actual_price", "median"),
        )
    )
    state_errors = state_errors[state_errors["test_count"] >= 30].sort_values(
        "mae", ascending=False
    )

    sample_n = min(5000, len(test_eval_df))
    test_sample = test_eval_df.sample(n=sample_n, random_state=RANDOM_SEED).reset_index(
        drop=True
    )
    test_sample.to_parquet(MODELS_DIR / "test_predictions_sample.parquet", index=False)

    metrics_payload = {
        "selected_model": selected_model_name,
        "models": {
            "CatBoost Regressor": cb_metrics,
            "Linear Regression": lr_metrics,
        },
        "best_metrics": best_metrics,
        "state_errors": state_errors.round(2).to_dict(orient="records"),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    dataset_stats = {}
    if DATASET_STATS_PATH.exists():
        with open(DATASET_STATS_PATH, "r", encoding="utf-8") as f:
            dataset_stats = json.load(f)

    metadata_payload = {
        "app_version": "1.0.0",
        "training_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "selected_model": selected_model_name,
        "model_artifact": model_path.name,
        "target": TARGET_COL,
        "target_transform": "log1p / expm1",
        "categorical_features": CAT_FEATURES,
        "numerical_features": NUM_FEATURES,
        "split_strategy": (
            "70% Train / 15% Validation / 15% Test stratified random split by state "
            "(chronological split omitted because prev_sold_date is a noisy prior-sale field "
            "not reliably linked to the recorded price)."
        ),
        "split_counts": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "catboost_config": {
            **catboost_params,
            "best_iteration": int(cb_model.get_best_iteration()),
        },
        "supported_states_count": int(df["state"].nunique()),
        "supported_cities_count": int(df[["state", "city"]].drop_duplicates().shape[0]),
        "supported_zips_count": int(df["zip_code"].nunique()),
        "dataset_limitations": dataset_stats.get("limitations", []),
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    print("Training and evaluation complete. All artifacts saved to models/.")


if __name__ == "__main__":
    train_and_evaluate()
