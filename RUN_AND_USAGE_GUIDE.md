# Run and Usage Guide

This document explains what data you need, how to run the project, how the pipeline works, and what outputs to expect.

## 1) Repository Scope (What is included)

The GitHub repository is intentionally lightweight and includes:
- Source notebook and scripts
- Dependency list
- Environment template
- Model metadata/artifact JSON files

Large raw datasets and generated heavy outputs are excluded from Git tracking.

## 2) Required Local Data

Place datasets in the project root (same directory as the scripts). The main workflow expects chart/history CSV files used by your notebook/scripts.

Typical local files used in this project include:
- `Database to calculate popularity.csv`
- `Final database.csv`
- Week-level output/summary files (for example `WEEK1_OUTPUT_Feb_1_8_2020.csv`)

Notes:
- Keep the original filenames expected by the notebook/scripts.
- If you rename files, update file paths in the code before running.

## 3) Environment Setup

## Prerequisites
- Python 3.10+
- Internet access for Spotify API enrichment
- Spotify API credentials

## Setup commands (Windows PowerShell)

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root using `.env.example`:

```env
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
LASTFM_API_KEY=optional_key
```

## 4) How the Project Works

## Stage A: Data loading and cleaning
- Reads historical chart data
- Normalizes schema and types
- Handles missing values and invalid rows

## Stage B: Feature engineering
- Builds temporal features (week-over-week behavior)
- Uses Spotify metadata/features when enabled
- Adds track-level and artist-level context

## Stage C: Model training and scoring
- Trains ensemble/regression models
- Evaluates with metrics (MAE/RMSE/R2 and rank-oriented checks)
- Stores model summary artifacts

## Stage D: Prediction and trend comparison
- Produces weekly prediction outputs
- Builds trending comparison files for analysis

## 5) How to Run

## Option 1: Notebook workflow (recommended for exploration)
1. Open `Spotify_Prediction_API.ipynb`.
2. Run cells top-to-bottom.
3. Ensure `.env` credentials are loaded before Spotify API cells execute.

## Option 2: Script workflow

```bash
python ultimate_enhanced_model.py
python create_trending_comparisons.py
python analyze_trending.py
```

## 6) Expected Outputs

Depending on which pipeline sections you run, you should see:
- Model metadata and metrics:
  - `model_info.json`
  - `model_results.json`
  - `shap_feature_importance.json`
- Weekly predictions and comparisons (CSV files):
  - `WEEK*_OUTPUT_*.csv`
  - `WEEK*_TOP20_PREDICTIONS_*.csv`
  - `WEEK*_TRENDING_COMPARISON_*.csv`
- Visualization files (`.png`) if plotting blocks are enabled

## 7) Validation Checklist

After a full run, verify:
- No credential errors from Spotify API initialization
- Model metrics were produced and saved
- Week-level output CSV files were generated
- Trend comparison CSV files were generated

## 8) Troubleshooting

## Missing credentials
- Confirm `.env` exists in project root
- Confirm variable names match exactly: `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`

## Missing data file
- Ensure required CSVs are present in root folder
- Check spelling and capitalization of filenames

## Dependency errors
- Re-activate virtual environment
- Run `pip install -r requirements.txt` again

## API throttling/timeouts
- Retry run after a short interval
- Keep batch sizes moderate in API fetch loops

## 9) Reproducibility Best Practices

- Keep one canonical dataset copy locally
- Avoid hardcoding absolute file paths
- Do not commit `.env`, raw large CSVs, or generated heavy plots
- Commit code + lightweight JSON summaries for auditability

## 10) Project Architecture (Quick View)

```text
Local CSV Datasets
  |
  v
Data Loading + Cleaning
  |
  v
Feature Engineering
  |- Temporal / trend features
  |- Spotify metadata enrichment (API)
  |
  v
Model Training + Validation
  |- Ensemble regressors
  |- Metric evaluation (MAE/RMSE/R2 + ranking checks)
  |
  v
Prediction Generation
  |- Weekly outputs
  |- Top-N candidate lists
  |
  v
Comparison + Analysis
  |- Trending comparison CSVs
  |- Feature-importance and summary artifacts
```

## Core Components and Roles

- `Spotify_Prediction_API.ipynb`: interactive end-to-end workflow for data enrichment, feature generation, and prediction experiments.
- `ultimate_enhanced_model.py`: main model-training and evaluation script for repeatable runs.
- `create_trending_comparisons.py`: post-processing utility that compares predicted trending behavior across weekly windows.
- `analyze_trending.py`: additional analysis helper for trend-focused diagnostics.
- `model_info.json`, `model_results.json`, `shap_feature_importance.json`: lightweight persisted artifacts for reporting and reproducibility.

## 11) Output Interpretation Guide

- Weekly output CSVs: row-level predicted popularity/trend values for the corresponding evaluation window.
- Top-20 prediction CSVs: shortlisted tracks with strongest projected performance for that week.
- Trending comparison CSVs: side-by-side comparison between expected and observed trend movement.
- SHAP/feature importance JSON: global signal of which engineered variables influenced model decisions the most.

Recommended interpretation sequence:
1. Check model metrics first (`model_results.json`) to confirm acceptable fit quality.
2. Review top predictions for ranking quality and face-validity.
3. Inspect trend-comparison outputs for directional consistency.
4. Use feature-importance artifacts to explain model behavior.
