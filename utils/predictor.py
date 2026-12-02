"""
EstateIQ — Property Valuation Inference & What-If Simulator

Provides validated single-property prediction and hypothetical scenario
inference using the persisted ML model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["state", "city", "zip_code", "bed", "bath", "house_size", "acre_lot"]


@dataclass(frozen=True)
class PropertyInput:
    """Validated residential property specification."""

    state: str
    city: str
    zip_code: str
    bed: int
    bath: float
    house_size: int
    acre_lot: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "state": str(self.state),
                    "city": str(self.city),
                    "zip_code": str(self.zip_code).zfill(5),
                    "bed": int(self.bed),
                    "bath": float(self.bath),
                    "house_size": int(self.house_size),
                    "acre_lot": float(self.acre_lot),
                }
            ],
            columns=FEATURE_COLUMNS,
        )


def validate_property_input(
    prop: PropertyInput, geo_hierarchy: dict[str, Any] | None
) -> list[str]:
    """Return a list of validation errors; empty list means valid."""
    errors: list[str] = []

    if geo_hierarchy is not None:
        hierarchy = geo_hierarchy.get("hierarchy", {})
        if prop.state not in hierarchy:
            errors.append(f"Unsupported state: '{prop.state}'.")
        elif prop.city not in hierarchy[prop.state]:
            errors.append(f"Unsupported city '{prop.city}' for state '{prop.state}'.")
        elif prop.zip_code not in hierarchy[prop.state][prop.city]:
            errors.append(
                f"ZIP code '{prop.zip_code}' is not associated with {prop.city}, {prop.state} in the training data."
            )

    if not (1 <= prop.bed <= 10):
        errors.append("Bedrooms must be between 1 and 10.")
    if not (1.0 <= prop.bath <= 10.0):
        errors.append("Bathrooms must be between 1.0 and 10.0.")
    if not (300 <= prop.house_size <= 15_000):
        errors.append("House size must be between 300 and 15,000 sq ft.")
    if not (0.01 <= prop.acre_lot <= 100.0):
        errors.append("Lot size must be between 0.01 and 100.00 acres.")

    return errors


def predict_batch(
    model: Any,
    df: pd.DataFrame,
    target_transform: str = "log1p / expm1",
) -> np.ndarray:
    """Run inference on a DataFrame of property features and return USD predictions."""
    raw_preds = np.asarray(model.predict(df[FEATURE_COLUMNS]), dtype=np.float64)
    if "log1p" in target_transform:
        usd_preds = np.expm1(np.clip(raw_preds, a_min=0.0, a_max=17.0))
    else:
        usd_preds = np.clip(raw_preds, a_min=0.0, a_max=None)
    return np.round(usd_preds, 2)


def predict_single_property(
    model: Any,
    prop: PropertyInput,
    target_transform: str = "log1p / expm1",
) -> float:
    """Predict USD property value for a single PropertyInput."""
    preds = predict_batch(model, prop.to_dataframe(), target_transform=target_transform)
    return float(preds[0])


def run_what_if_scenarios(
    model: Any,
    base_prop: PropertyInput,
    base_prediction: float,
    target_transform: str = "log1p / expm1",
) -> pd.DataFrame:
    """
    Evaluate hypothetical property modifications using the trained model.

    Scenarios are capped to the model's supported feature bounds so inputs remain valid.
    """
    scenarios: list[tuple[str, PropertyInput]] = []

    if base_prop.bed < 10:
        scenarios.append(
            (
                "+1 Bedroom",
                PropertyInput(
                    state=base_prop.state,
                    city=base_prop.city,
                    zip_code=base_prop.zip_code,
                    bed=base_prop.bed + 1,
                    bath=base_prop.bath,
                    house_size=base_prop.house_size,
                    acre_lot=base_prop.acre_lot,
                ),
            )
        )

    if base_prop.bath <= 9.0:
        scenarios.append(
            (
                "+1 Bathroom",
                PropertyInput(
                    state=base_prop.state,
                    city=base_prop.city,
                    zip_code=base_prop.zip_code,
                    bed=base_prop.bed,
                    bath=round(base_prop.bath + 1.0, 1),
                    house_size=base_prop.house_size,
                    acre_lot=base_prop.acre_lot,
                ),
            )
        )

    if base_prop.house_size + 250 <= 15_000:
        scenarios.append(
            (
                "+250 sq ft",
                PropertyInput(
                    state=base_prop.state,
                    city=base_prop.city,
                    zip_code=base_prop.zip_code,
                    bed=base_prop.bed,
                    bath=base_prop.bath,
                    house_size=base_prop.house_size + 250,
                    acre_lot=base_prop.acre_lot,
                ),
            )
        )

    if base_prop.house_size + 500 <= 15_000:
        scenarios.append(
            (
                "+500 sq ft",
                PropertyInput(
                    state=base_prop.state,
                    city=base_prop.city,
                    zip_code=base_prop.zip_code,
                    bed=base_prop.bed,
                    bath=base_prop.bath,
                    house_size=base_prop.house_size + 500,
                    acre_lot=base_prop.acre_lot,
                ),
            )
        )

    if not scenarios:
        return pd.DataFrame(
            columns=["scenario", "original_price", "modified_price", "difference", "pct_change"]
        )

    batch_df = pd.concat([p.to_dataframe() for _, p in scenarios], ignore_index=True)
    modified_preds = predict_batch(model, batch_df, target_transform=target_transform)

    rows = []
    for (label, _), mod_price in zip(scenarios, modified_preds):
        diff = float(mod_price) - float(base_prediction)
        pct = (diff / base_prediction * 100.0) if base_prediction > 0 else 0.0
        rows.append(
            {
                "scenario": label,
                "original_price": round(float(base_prediction), 2),
                "modified_price": round(float(mod_price), 2),
                "difference": round(diff, 2),
                "pct_change": round(pct, 2),
            }
        )

    return pd.DataFrame(rows)
