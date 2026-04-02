# Spotify Trending Prediction

Machine learning project to predict weekly song popularity movement and identify trending tracks using chart history, engineered temporal features, and Spotify metadata enrichment.

## About

This repository focuses on trend-aware music analytics: given historical chart behavior and track-level context, it predicts near-term popularity movement and produces ranked weekly trend candidates.

## Project Description

The pipeline combines:
- Historical chart data processing
- Feature engineering (time-based and track metadata)
- Ensemble model training and evaluation
- Week-level prediction generation
- Trending comparison analysis outputs

The goal is not only accurate numeric prediction, but also strong ranking quality for discovering likely rising tracks.

## Repository Contents

- `Spotify_Prediction_API.ipynb`: primary end-to-end notebook workflow
- `ultimate_enhanced_model.py`: model training and evaluation script
- `create_trending_comparisons.py`: generates trend comparison CSVs
- `analyze_trending.py`: trend diagnostics and analysis helper
- `model_info.json`: model configuration summary
- `model_results.json`: evaluation metrics/results
- `shap_feature_importance.json`: feature-importance artifact
- `requirements.txt`: Python dependencies
- `.env.example`: environment variable template
- `RUN_AND_USAGE_GUIDE.md`: complete operational guide

## Data Policy

Large datasets are intentionally excluded from GitHub to keep the repository professional and lightweight.

Place required CSV files locally in the project root with the filenames expected by the notebook/scripts.

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` from `.env.example` and set:
- `SPOTIFY_CLIENT_ID`
- `SPOTIFY_CLIENT_SECRET`
- `LASTFM_API_KEY` (optional)

## Run

Notebook mode:
- Open `Spotify_Prediction_API.ipynb`
- Run cells top-to-bottom

Script mode:
```bash
python ultimate_enhanced_model.py
python create_trending_comparisons.py
python analyze_trending.py
```

## Outputs

Typical generated outputs include:
- Weekly prediction CSVs
- Top-N ranked trend candidate CSVs
- Weekly trend-comparison CSVs
- Model metric artifacts (`model_results.json`)
- Feature-importance artifacts (`shap_feature_importance.json`)

## Documentation

For complete setup, workflow architecture, interpretation guidance, and troubleshooting, see `RUN_AND_USAGE_GUIDE.md`.

## Security Note

Never commit secrets. Keep API keys only in `.env`.
