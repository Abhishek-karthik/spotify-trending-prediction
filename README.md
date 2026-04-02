# Spotify Popularity Prediction (Charts)

Predict weekly popularity movement/trending for songs using engineered time-series features from Spotify charts data.

## What’s in this repo
- `Spotify_Prediction_API.ipynb`: main notebook (Spotify API enrichment + prediction workflow)
- `ultimate_enhanced_model.py`: training/experiment script (ensemble + SHAP)
- `create_trending_comparisons.py`: builds trending comparison CSVs from weekly outputs
- `model_info.json`, `model_results.json`, `shap_feature_importance.json`: saved summary artifacts

## Data
This repo intentionally does **not** commit the full datasets (they’re large). Place your CSV files locally in the project root (same folder as the scripts), matching the filenames referenced in code.

## Setup
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Spotify API credentials (required for the API notebook)
Create a `.env` file in the project root (see `.env.example`) and set:
- `SPOTIFY_CLIENT_ID`
- `SPOTIFY_CLIENT_SECRET`

## Run
- Open `Spotify_Prediction_API.ipynb` in Jupyter and run cells.
- Or run scripts from the repo root:
```bash
python ultimate_enhanced_model.py
python create_trending_comparisons.py
```

## Notes
- Don’t commit secrets (Spotify / Last.fm keys). Use environment variables via `.env`.

## Full Guide
- See `RUN_AND_USAGE_GUIDE.md` for complete setup, dataset expectations, execution flow, outputs, and troubleshooting.
