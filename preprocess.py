"""
EstateIQ — Data Preprocessing Pipeline

Loads the raw USA Real Estate Dataset (`data/raw/realtor-data.zip.csv`),
performs documented cleaning, normalization, outlier filtering, deduplication,
and geographically stratified sampling, and writes processed datasets and
precomputed dashboard summaries to `data/processed/`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_DATA_PATH = Path("data/raw/realtor-data.zip.csv")
PROCESSED_DIR = Path("data/processed")

# 50 US States + District of Columbia with USPS abbreviations for choropleth mapping
US_STATE_ABBREV: dict[str, str] = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}

# Documented domain-grounded cleaning thresholds
CLEANING_THRESHOLDS: dict[str, Any] = {
    "status": "sold",
    "price_min": 25_000.0,
    "price_max": 5_000_000.0,
    "bed_min": 1,
    "bed_max": 10,
    "bath_min": 1,
    "bath_max": 10,
    "house_size_min": 300.0,
    "house_size_max": 15_000.0,
    "acre_lot_min": 0.01,
    "acre_lot_max": 100.0,
    "price_per_sqft_min": 20.0,
    "price_per_sqft_max": 2_500.0,
    "target_sample_size": 250_000,
    "min_records_per_state": 500,
    "dashboard_sample_size": 25_000,
    "random_seed": 42,
}


def normalize_text(value: str) -> str:
    """Collapse internal whitespace and convert to consistent Title Case."""
    cleaned = re.sub(r"\s+", " ", str(value).strip())
    return cleaned.title()


def normalize_state(value: str) -> str:
    """Normalize state name while preserving 'District of Columbia' casing."""
    norm = normalize_text(value)
    if norm.lower() == "district of columbia":
        return "District of Columbia"
    return norm


def normalize_zip(series: pd.Series) -> pd.Series:
    """Preserve 5-digit US ZIP codes as zero-padded strings; invalid entries become NaN."""
    s = series.astype(str).str.strip().str.split(".").str[0]
    s = s.where(s.str.fullmatch(r"\d{1,5}"), other=np.nan)
    return s.str.zfill(5)


def stratified_sample_by_state(
    df: pd.DataFrame,
    target_size: int,
    min_per_state: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Draw a representative geographically stratified sample by `state`.

    States with fewer than `min_per_state` records keep all their records;
    larger states are sampled proportionally to hit `target_size` overall.
    """
    if len(df) <= target_size:
        return df.copy()

    state_counts = df["state"].value_counts()
    small_states = state_counts[state_counts <= min_per_state].index.tolist()
    large_states = state_counts[state_counts > min_per_state].index.tolist()

    parts = [df[df["state"].isin(small_states)]]
    kept_small = sum(state_counts[s] for s in small_states)
    remaining_budget = max(target_size - kept_small, 0)

    large_df = df[df["state"].isin(large_states)]
    total_large = len(large_df)

    for state_name in large_states:
        state_df = large_df[large_df["state"] == state_name]
        prop = len(state_df) / total_large
        n_take = max(min_per_state, int(round(prop * remaining_budget)))
        n_take = min(n_take, len(state_df))
        parts.append(state_df.sample(n=n_take, random_state=random_state))

    sampled = pd.concat(parts, ignore_index=True)
    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def build_geo_hierarchy(df: pd.DataFrame) -> dict[str, Any]:
    """Build nested State -> City -> sorted ZIP codes lookup plus regional medians."""
    state_stats = (
        df.groupby("state")
        .agg(
            median_price=("price", "median"),
            mean_price=("price", "mean"),
            median_ppsf=("price_per_sqft", "median"),
            count=("price", "count"),
        )
        .to_dict(orient="index")
    )

    city_stats_df = (
        df.groupby(["state", "city"])
        .agg(
            median_price=("price", "median"),
            median_ppsf=("price_per_sqft", "median"),
            count=("price", "count"),
        )
        .reset_index()
    )
    city_stats: dict[str, dict[str, dict[str, float | int]]] = {}
    for row in city_stats_df.itertuples(index=False):
        city_stats.setdefault(row.state, {})[row.city] = {
            "median_price": round(float(row.median_price), 2),
            "median_ppsf": round(float(row.median_ppsf), 2),
            "count": int(row.count),
        }

    # Build State -> City -> sorted unique ZIPs
    zips_by_city: dict[str, dict[str, list[str]]] = {}
    grouped = df.groupby(["state", "city"])["zip_code"].unique()
    for (state_name, city_name), zip_arr in grouped.items():
        zips_by_city.setdefault(state_name, {})[city_name] = sorted(zip_arr.tolist())

    # Sort states and cities alphabetically for clean dropdown UX
    ordered_hierarchy: dict[str, dict[str, list[str]]] = {}
    for state_name in sorted(zips_by_city.keys()):
        ordered_hierarchy[state_name] = {
            city_name: zips_by_city[state_name][city_name]
            for city_name in sorted(zips_by_city[state_name].keys())
        }

    return {
        "hierarchy": ordered_hierarchy,
        "state_stats": {
            k: {
                "abbrev": US_STATE_ABBREV[k],
                "median_price": round(float(v["median_price"]), 2),
                "mean_price": round(float(v["mean_price"]), 2),
                "median_ppsf": round(float(v["median_ppsf"]), 2),
                "count": int(v["count"]),
            }
            for k, v in state_stats.items()
        },
        "city_stats": city_stats,
    }


def preprocess() -> None:
    """Execute the end-to-end preprocessing pipeline and save artifacts."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_DATA_PATH.resolve()}. "
            "Download 'realtor-data.zip.csv' from Kaggle "
            "(https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) "
            "and place it in data/raw/."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading raw dataset from {RAW_DATA_PATH}...")

    raw_df = pd.read_csv(RAW_DATA_PATH, dtype={"zip_code": str}, low_memory=False)
    raw_count = len(raw_df)
    status_counts = raw_df["status"].value_counts(dropna=False).to_dict()
    print(f"Loaded {raw_count:,} raw rows with {raw_df.shape[1]} columns.")

    # 1. Select 'sold' residential records (preferring completed/sold listings over active asking prices)
    df = raw_df[raw_df["status"] == CLEANING_THRESHOLDS["status"]].copy()
    sold_count = len(df)
    print(f"Filtered to status=='sold': {sold_count:,} rows.")

    # 2. Drop rows missing essential target or core structural/geographic fields
    required_cols = ["price", "bed", "bath", "house_size", "city", "state", "zip_code"]
    df = df.dropna(subset=required_cols).copy()

    # 3. Normalize state, city, and 5-digit zero-padded ZIP codes
    df["state"] = df["state"].map(normalize_state)
    df = df[df["state"].isin(US_STATE_ABBREV.keys())].copy()
    df["city"] = df["city"].map(normalize_text)
    df["zip_code"] = normalize_zip(df["zip_code"])
    df = df.dropna(subset=["zip_code"]).copy()

    # 4. Deduplicate identifiable property listings before sampling/splitting
    # Using street + location + core structural specs + price to avoid leakage
    dedup_subset = ["street", "city", "state", "zip_code", "price", "bed", "bath", "house_size"]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_subset).copy()
    dedup_removed = before_dedup - len(df)
    print(f"Removed {dedup_removed:,} duplicate property records.")

    # 5. Impute missing `acre_lot` (common for condos/townhomes) using city -> state -> global median
    missing_acre_before = int(df["acre_lot"].isna().sum())
    city_acre_median = df.groupby(["state", "city"])["acre_lot"].transform("median")
    state_acre_median = df.groupby("state")["acre_lot"].transform("median")
    global_acre_median = float(df["acre_lot"].median())
    df["acre_lot"] = (
        df["acre_lot"]
        .fillna(city_acre_median)
        .fillna(state_acre_median)
        .fillna(global_acre_median)
    )

    # 6. Apply documented domain-grounded outlier filters
    t = CLEANING_THRESHOLDS
    df["price_per_sqft"] = df["price"] / df["house_size"]
    valid_mask = (
        df["price"].between(t["price_min"], t["price_max"])
        & df["bed"].between(t["bed_min"], t["bed_max"])
        & df["bath"].between(t["bath_min"], t["bath_max"])
        & df["house_size"].between(t["house_size_min"], t["house_size_max"])
        & df["acre_lot"].between(t["acre_lot_min"], t["acre_lot_max"])
        & df["price_per_sqft"].between(t["price_per_sqft_min"], t["price_per_sqft_max"])
    )
    df = df[valid_mask].copy()
    cleaned_full_count = len(df)
    print(f"After outlier filtering: {cleaned_full_count:,} clean residential records.")

    # Keep only model features + target + state_abbrev + price_per_sqft
    df["bed"] = df["bed"].round().astype(int)
    df["bath"] = df["bath"].round(1)
    df["house_size"] = df["house_size"].round().astype(int)
    df["acre_lot"] = df["acre_lot"].round(3)
    df["price"] = df["price"].round(2)
    df["price_per_sqft"] = (df["price"] / df["house_size"]).round(2)
    df["state_abbrev"] = df["state"].map(US_STATE_ABBREV)

    keep_cols = [
        "state",
        "state_abbrev",
        "city",
        "zip_code",
        "bed",
        "bath",
        "house_size",
        "acre_lot",
        "price",
        "price_per_sqft",
    ]
    df = df[keep_cols].reset_index(drop=True)

    # 7. Geographically stratified sample (~250,000 records) for model training & analytics
    sampled_df = stratified_sample_by_state(
        df,
        target_size=t["target_sample_size"],
        min_per_state=t["min_records_per_state"],
        random_state=t["random_seed"],
    )
    print(f"Stratified sample size: {len(sampled_df):,} records across {sampled_df['state'].nunique()} states/DC.")

    # Save cleaned modeling dataset
    cleaned_path = PROCESSED_DIR / "cleaned_housing.parquet"
    sampled_df.to_parquet(cleaned_path, index=False)

    # Save compact dashboard sample for interactive scatter/histogram rendering
    dash_n = min(t["dashboard_sample_size"], len(sampled_df))
    dashboard_sample = sampled_df.sample(n=dash_n, random_state=t["random_seed"]).reset_index(drop=True)
    dashboard_sample.to_parquet(PROCESSED_DIR / "dashboard_sample.parquet", index=False)

    # Save precomputed state and city summaries (computed on the full cleaned dataset for maximum accuracy)
    state_summary = (
        df.groupby(["state", "state_abbrev"], as_index=False)
        .agg(
            record_count=("price", "count"),
            median_price=("price", "median"),
            mean_price=("price", "mean"),
            median_ppsf=("price_per_sqft", "median"),
            median_house_size=("house_size", "median"),
        )
        .sort_values("median_price", ascending=False)
    )
    state_summary.to_csv(PROCESSED_DIR / "state_summary.csv", index=False)

    city_summary = (
        df.groupby(["state", "city"], as_index=False)
        .agg(
            record_count=("price", "count"),
            median_price=("price", "median"),
            mean_price=("price", "mean"),
            median_ppsf=("price_per_sqft", "median"),
            median_house_size=("house_size", "median"),
        )
        .sort_values(["state", "record_count"], ascending=[True, False])
    )
    city_summary.to_csv(PROCESSED_DIR / "city_summary.csv", index=False)

    # Save bedroom summary
    bed_summary = (
        df.groupby("bed", as_index=False)
        .agg(
            record_count=("price", "count"),
            median_price=("price", "median"),
            mean_price=("price", "mean"),
            median_ppsf=("price_per_sqft", "median"),
        )
        .sort_values("bed")
    )
    bed_summary.to_csv(PROCESSED_DIR / "bed_summary.csv", index=False)

    # Save geographic hierarchy from the sampled training dataset so all dropdown options match supported training locations
    geo_data = build_geo_hierarchy(sampled_df)
    with open(PROCESSED_DIR / "geo_hierarchy.json", "w", encoding="utf-8") as f:
        json.dump(geo_data, f)

    # Save dataset statistics & documented limitations
    dataset_stats = {
        "raw_records": int(raw_count),
        "raw_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "sold_records": int(sold_count),
        "duplicates_removed": int(dedup_removed),
        "missing_acre_lot_imputed": missing_acre_before,
        "cleaned_full_records": int(cleaned_full_count),
        "modeling_sample_records": int(len(sampled_df)),
        "dashboard_sample_records": int(len(dashboard_sample)),
        "supported_states_count": int(sampled_df["state"].nunique()),
        "supported_cities_count": int(sampled_df[["state", "city"]].drop_duplicates().shape[0]),
        "supported_zips_count": int(sampled_df["zip_code"].nunique()),
        "overall_median_price": round(float(df["price"].median()), 2),
        "overall_mean_price": round(float(df["price"].mean()), 2),
        "overall_median_ppsf": round(float(df["price_per_sqft"].median()), 2),
        "thresholds": CLEANING_THRESHOLDS,
        "limitations": [
            "Records are filtered to status=='sold', but in scraped portal data, 'sold' does not independently guarantee a verified closing price versus the final listing price.",
            "The dataset lacks property type (single-family vs. condo/townhome), year built, renovation history, school district ratings, and interior condition.",
            "prev_sold_date contains noisy/erroneous entries (e.g., future typo years) and represents a prior sale date rather than a guaranteed transaction date for the recorded price; therefore, no synthetic historical price trend is fabricated.",
            "Missing lot sizes (acre_lot), common in condominium listings, were imputed using local city/state medians.",
            "Extreme outliers (prices < $25K or > $5M, >10 beds/baths, >15,000 sq ft) were excluded to prevent commercial/data-entry anomalies from distorting residential valuation.",
        ],
    }
    with open(PROCESSED_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(dataset_stats, f, indent=2)

    print("Preprocessing complete. Artifacts saved to data/processed/.")


if __name__ == "__main__":
    preprocess()
