# Cdm-analysis

*English version: [README.md](README.md)*

Un dashboard Streamlit construit pour la Coupe du Monde 2026. Il prédit l'issue des matchs, simule le tournoi et compare mes probabilités aux cotes des bookmakers français. Tout tourne en local sur DuckDB ; les clés API sont optionnelles.

## Ce que fait l'app

- **Prédictions 1X2.** Trois modèles empilés : Elo, un modèle de Poisson sur les buts (qui donne aussi la matrice des scores) et un classifieur gradient boosting sur le contexte du match. La probabilité finale mélange 50/50 ce stack et les cotes Betclic / Winamax (via The Odds API, marge retirée).
- **Simulation du tournoi.** Monte Carlo sur les 12 groupes de quatre (800 tirages), règle des meilleurs troisièmes comprise, puis tableau des 16es de finale avec la probabilité de chaque équipe d'atteindre chaque tour.
- **Stats joueurs.** Buts, xG, xA, actions menant à un tir et compositions issues de FBref.
- **Calibration.** Une fois les matchs joués : précision, score de Brier et log-loss des prédictions.

## Stack

Python 3.11, DuckDB, pandas, scikit-learn, XGBoost, SHAP, soccerdata (FBref), Streamlit. 67 tests pytest lancés par GitHub Actions.

## Lancer le projet

```powershell
git clone https://github.com/Polluxgnr/Cdm-analysis.git
cd Cdm-analysis
py -m venv .venv
.\.venv\Scripts\activate
.\run.ps1 install-ui
copy .env.example .env

.\run.ps1 first-run   # première ingestion (fermer l'app avant : DuckDB verrouille le fichier)
.\run.ps1 app         # http://localhost:8501
```

Sous Linux / macOS : `pip install -e ".[ui,dev,ingest,xgboost]" streamlit`, puis `python scripts/first_run.py` et `streamlit run app.py`.

Sans clé, l'app fonctionne avec le cache FBref et les modèles ; seules les cotes en direct et les vidéos manquent.

| Variable | Rôle |
|---|---|
| `ODDSAPI_KEY` | cotes des bookmakers (recommandé) |
| `YOUTUBE_API_KEY` | résumés vidéo |
| `OPENROUTER_API_KEY` | analyse rédigée des matchs (optionnel) |
| `APP_PASSWORD` | mot de passe si l'app est hébergée publiquement |

Hébergement sur Streamlit Community Cloud et quotas des API : [DEPLOY.md](DEPLOY.md).

## Commandes `run.ps1`

| Commande | Action |
|---|---|
| `install-ui` | installe les dépendances et Streamlit |
| `first-run` | ingestion initiale + stats joueurs |
| `app` | lance Streamlit |
| `audit` | rapport de couverture de la base |
| `load-cdm` | backfill FBref (fermer l'app avant) |
| `test-all` | lance les 67 tests |

## Dépannage

| Problème | Solution |
|---|---|
| Base DuckDB verrouillée | fermer Streamlit et les process `python` |
| Pas de cotes | ajouter `ODDSAPI_KEY` dans `.env` |
| `python` introuvable sous Windows | utiliser `py` |

## Licence

MIT
