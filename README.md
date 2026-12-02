# EstateIQ — US Real Estate Analytics & Valuation

EstateIQ is a production-style machine learning web application built with **Python**, **Streamlit**, **CatBoost**, **Scikit-learn**, and **Plotly** to analyze US residential housing markets and predict property values from location and structural characteristics.

## Features

- **Overview Dashboard**: Executive KPIs (total cleaned records, median price, supported states, median $/sq ft), interactive US choropleth map, top states bar chart, price distribution histogram, house size vs. price scatter plot, and state record distribution with a global state filter.
- **Price Prediction & What-If Simulator**: Two-column valuation interface with cascading **State → City → ZIP Code** dropdowns, validated numeric inputs, regional median comparisons, and an interactive **What-If Simulator** that runs hypothetical changes (`+1 Bedroom`, `+1 Bathroom`, `+250 sq ft`, `+500 sq ft`) through the trained model.
- **Market Analytics**: Dynamic filtering by state, city, bedroom count, price range, and house size range with responsive regional, bedroom, price-per-square-foot, and geographic visualizations.
- **Model Insights**: Transparent evaluation comparing **Linear Regression** and **CatBoost Regressor** on a held-out test set, including actual vs. predicted scatter plots, global feature importance, residual distributions, per-state error breakdowns, and documented methodology/limitations.

## Dataset Source & Limitations

- **Source**: [USA Real Estate Dataset on Kaggle](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) (`realtor-data.zip.csv`, 2,226,382 raw rows across 12 columns).
- **Preprocessing Summary**:
  - Filtered to `status == "sold"` (`812,009` rows), excluding `for_sale` asking listings and `ready_to_build` templates.
  - Normalized state/city names, preserved 5-digit zero-padded ZIP codes, and restricted to 50 US states + District of Columbia.
  - Removed `91` identifiable duplicate property records and imputed missing `acre_lot` values (common in condos/townhomes) using city/state medians.
  - Applied domain-grounded outlier filters (`$25,000–$5,000,000` price, `1–10` beds/baths, `300–15,000` sq ft, `0.01–100` acres, `$20–$2,500`/sq ft), yielding `689,953` clean residential records.
  - Created a geographically stratified sample of `250,063` records across `49` supported states/DC for model training (`175,044` train / `37,509` validation / `37,510` test).

### Known Limitations

1. **Sold Status vs. Verified Closing Price**: In scraped real estate portal data, `status == "sold"` does not independently guarantee a verified closing price versus the final listing price.
2. **Omitted Property Attributes**: The dataset does not include property type (single-family vs. condo/townhome), year built, interior condition, renovation history, or school district ratings.
3. **No Reliable Transaction Timestamp**: `prev_sold_date` reflects a prior sale date and contains noisy/erroneous entries (e.g., future typo years); therefore, chronological splitting and synthetic historical price trends are intentionally omitted.
4. **Geographic Coverage**: Only states/DC with clean `sold` records in the source dataset (`49` jurisdictions) are supported.

## Technology Stack

- **Language**: Python 3.10+
- **Web Framework**: Streamlit + custom CSS (`assets/styles.css`, `.streamlit/config.toml`)
- **Data Processing**: Pandas, NumPy, PyArrow
- **Machine Learning**: CatBoost Regressor, Scikit-learn (Linear Regression baseline, ColumnTransformer, metrics)
- **Visualization**: Plotly

## Project Architecture

```text
estateiq/
├── app.py                     # Main Streamlit entry point & sidebar navigation
├── preprocess.py              # Raw CSV cleaning, normalization & stratified sampling
├── train_model.py             # Baseline vs. CatBoost training & evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # Project & deployment documentation
├── .gitignore                 # Excludes raw data, caches, and large artifacts
├── data/
│   ├── raw/                   # Place realtor-data.zip.csv here (excluded from git)
│   └── processed/             # Cleaned parquet datasets & precomputed summaries
├── models/
│   ├── model.cbm              # Persisted CatBoost Regressor
│   ├── metrics.json           # Model comparison & per-state test errors
│   ├── feature_importance.json# Global CatBoost feature importances
│   └── metadata.json          # Training config, split info & limitations
├── views/
│   ├── overview.py            # Page 1: US Real Estate Overview
│   ├── prediction.py          # Page 2: Price Prediction & What-If Simulator
│   ├── analytics.py           # Page 3: Market Analytics
│   └── model_insights.py      # Page 4: Model Insights
├── utils/
│   ├── data_loader.py         # Cached data & model loaders
│   ├── predictor.py           # Input validation, inference & What-If scenarios
│   └── charts.py              # Styled Plotly visualization builders
├── assets/
│   └── styles.css             # Enterprise light-theme dashboard styling
└── .streamlit/
    └── config.toml            # Streamlit theme & server configuration
```

## Installation & Setup

1. **Clone the repository and create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Obtain the dataset**:
   Download `realtor-data.zip.csv` from [Kaggle](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) and place it at:
   ```text
   data/raw/realtor-data.zip.csv
   ```

3. **Run preprocessing & model training**:
   ```bash
   python preprocess.py
   python train_model.py
   ```

4. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

## Model Evaluation Results

Evaluated on `37,510` held-out test records (predicting `log1p(price)` and inverting to USD via `expm1`):

| Model | R² Score | MAE (USD) | RMSE (USD) | Median AE (USD) |
| :--- | :---: | :---: | :---: | :---: |
| **CatBoost Regressor (Selected)** | **0.7667** | **$106,613** | **$220,795** | **$53,170** |
| Linear Regression (Baseline) | 0.5357 | $128,327 | $311,478 | $64,202 |

## AWS EC2 Deployment

1. Provision an Ubuntu EC2 instance (recommended: `t3.medium` or larger, 4 GB+ RAM) and open inbound TCP port `8501` in the Security Group (or place behind an Nginx reverse proxy on port `80`/`443`).
2. Install Python 3.10+, clone the repository, install dependencies (`pip install -r requirements.txt`), and run `python preprocess.py && python train_model.py` (or copy the generated `data/processed/` and `models/` directories).
3. Start the application bound to all interfaces:
   ```bash
   streamlit run app.py --server.address 0.0.0.0 --server.port 8501
   ```
4. For persistent background execution, run inside `tmux`/`screen` or configure a `systemd` service.
