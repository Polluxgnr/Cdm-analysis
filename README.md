# Cdm-analysis

[![CI](https://github.com/Polluxgnr/Cdm-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Polluxgnr/Cdm-analysis/actions/workflows/ci.yml)

*Version française : [README.fr.md](README.fr.md)*

A Streamlit dashboard I built for the 2026 FIFA World Cup. It predicts match outcomes, simulates the tournament, and compares my probabilities with French bookmakers' odds. Everything runs locally on DuckDB; API keys are optional.

## What it does

- **Match predictions (home / draw / away).** Three models stacked together: Elo ratings, a Poisson model of goals (which also gives a score matrix), and a gradient-boosted classifier on match context. The final probability is a 50/50 blend of this stack and the bookmakers' implied odds (Betclic and Winamax via The Odds API, margin removed).
- **Tournament simulation.** Monte Carlo over the 12 groups of four (800 runs) including the "best third-placed teams" rule, then a round-of-32 bracket with each team's chance of reaching every round.
- **Player stats.** Goals, xG, xA, shot-creating actions and line-ups from FBref.
- **Calibration.** Once matches are played: accuracy, Brier score and log-loss of the predictions against the results.

## Stack

Python 3.11, DuckDB, pandas, scikit-learn, XGBoost, SHAP, soccerdata (FBref), Streamlit. 67 pytest tests run in GitHub Actions.

## Run it

```bash
git clone https://github.com/Polluxgnr/Cdm-analysis.git
cd Cdm-analysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev,ingest,xgboost]" streamlit
cp .env.example .env

python scripts/first_run.py   # first data load (close the app first: DuckDB locks the file)
streamlit run app.py          # http://localhost:8501
```

On Windows, `run.ps1` wraps the same steps (`.\run.ps1 install-ui`, `.\run.ps1 first-run`, `.\run.ps1 app`, `.\run.ps1 test-all`).

Without keys the app still works from the FBref cache and the models; you just don't get live odds or video highlights.

| Variable | Used for |
|---|---|
| `ODDSAPI_KEY` | bookmaker odds (recommended) |
| `YOUTUBE_API_KEY` | match highlights |
| `OPENROUTER_API_KEY` | optional written match analysis |
| `APP_PASSWORD` | password if you host it publicly |

Hosting on Streamlit Community Cloud and API quotas are covered in [DEPLOY.md](DEPLOY.md).

## Layout

```
app.py                   Streamlit UI
pollux_data.py           DuckDB schema, 2026 groups, FBref ingestion
pollux_models.py         Elo, Poisson, classifier, calibration
pollux_markets.py        odds fetching and margin removal
pollux_tournament.py     probability blending, group Monte Carlo, bracket
pollux_sync.py           background refresh jobs
pollux_ui_components.py  charts and widgets
scripts/                 first run, FBref backfill, database audit
tests/
```

## License

MIT
