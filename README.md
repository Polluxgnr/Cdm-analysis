# PolluxBot CDM — Cdm-analysis

Dashboard **Streamlit** style terminal / Bloomberg pour la **Coupe du Monde 2026** : prédictions multi-modèles, fusion avec les books FR, stats joueurs FBref, bracket Monte Carlo et calibration post-match.

Projet portfolio — data engineering + ML + UI temps réel, 100 % local-first (DuckDB).

**Repo :** [github.com/PolluxGronier/Cdm-analysis](https://github.com/PolluxGronier/Cdm-analysis)

---

## TL;DR — lancer en 2 minutes

```powershell
git clone https://github.com/PolluxGronier/Cdm-analysis.git
cd Cdm-analysis

py -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[ui,dev,ingest]"
.\run.ps1 install-ui

copy .env.example .env

# Première ingestion (fermer Streamlit si ouvert — DuckDB lock Windows)
.\run.ps1 first-run

# Lancer l'app
.\run.ps1 app
```

→ [http://localhost:8501](http://localhost:8501) — sans clés API = mode dégradé mais fonctionnel.

---

## Ce que fait l'app

| Fonctionnalité | Détail |
|----------------|--------|
| **Prédictions 1X2** | Stack Elo + Poisson + classifieur (XGBoost/GBM) |
| **Fusion marchés** | 50 % stack Pollux + 50 % Betclic/Winamax (OddsAPI) |
| **Stats joueurs** | Logs FBref : buts, xG, xA, SCA, compositions, events |
| **Tournoi** | Groupes CDM 2026 (12×4), qualif MC (800 sims), **bracket R32 pro** |
| **Enjeux matchs** | Scénarios qualification (orange visible, détail au clic) |
| **Calibration** | Accuracy, Brier, log-loss sur matchs joués |
| **Sync arrière-plan** | Scores, joueurs, cotes, ML — UI non bloquante |
| **Vidéos YouTube** | Cache 1 h + placeholder si quota API |

---

## Navigation UI (4 onglets)

```
Accueil     → Prochains matchs, résultats, vue compétition (repliée par défaut)
Match       → Prédiction · Tactique · Effectifs & marchés (3 onglets)
Tournoi     → Bracket MC, buteurs, groupes, probabilités de titre
Système     → Calibration · Benchmark · Logs
```

**Onglet Match** : radar tactique + verdict en colonnes, pitch XI projeté, enjeux groupe repliables.

**Onglet Tournoi** : bracket **1/16** alimenté par Monte Carlo (slots, heatmap probas, diagnostic Σ qualif ≈ 32).

---

## Architecture

```mermaid
flowchart LR
  FBref[FBref / soccerdata] --> Ingest[pollux_data.py]
  OddsAPI[The Odds API] --> Markets[pollux_markets.py]
  Ingest --> DuckDB[(DuckDB)]
  Markets --> DuckDB
  DuckDB --> Models[pollux_models.py]
  Models --> Fusion[pollux_tournament.py]
  Fusion --> UI[app.py Streamlit]
  Sync[pollux_sync.py] --> DuckDB
  Sync --> UI
```

**Principe** : l'UI lit surtout DuckDB + caches Streamlit. Les jobs réseau tournent en **background threads**.

---

## Stack technique

- **Python 3.11+** · **Streamlit** · **DuckDB** · **pandas** · **scikit-learn** · **scipy**
- **soccerdata** (FBref) · **httpx** (OddsAPI, YouTube) · **XGBoost** (optionnel)
- **67 tests pytest** · CI **GitHub Actions**

---

## Structure du dépôt

```
Cdm-analysis/
├── app.py                 # UI Streamlit
├── pollux_config.py       # Settings (.env)
├── pollux_data.py         # Schéma DuckDB, groupes CDM 2026, ingestion FBref
├── pollux_models.py       # Elo, Poisson, ML, calibration
├── pollux_markets.py      # OddsAPI, de-vig, snapshots
├── pollux_tournament.py   # Fusion probas, MC groupes, bracket R32
├── pollux_ui_components.py
├── pollux_sync.py         # Orchestration sync + jobs background
├── pollux_media.py        # YouTube highlights (cache)
├── scripts/
│   ├── first_run.py
│   ├── load_cdm_data.py
│   └── audit_db.py
├── tests/                 # 67 tests unitaires
├── data/                  # DuckDB locale (gitignored)
├── models/                # Artefacts ML (gitignored)
├── run.ps1
├── pyproject.toml
├── requirements.txt
├── .env.example
└── .streamlit/config.toml
```

---

## Moteur de prédiction

### Couches internes (stack Pollux)

1. **Elo** — probabilités 1X2 depuis ratings pré-match  
2. **Poisson** — λ buts → matrice de scores → P(H/D/A)  
3. **Classifieur** — features contextuelles, calibré  

**Fusion finale** = **50 % stack + 50 % books FR** (Betclic + Winamax via OddsAPI).

### Bracket tournoi

- `simulate_wc_group_stage` — MC joint 12 poules + 8 meilleurs 3e  
- `build_bracket_state` — slots R32 OUEST/EST, seuil affichage 5 %  
- `render_pro_bracket` — heatmap, barres de progression, diagnostic  

---

## Configuration `.env`

Copier `.env.example` → `.env` :

| Variable | Obligatoire | Description |
|----------|-------------|-------------|
| `POLLUX_DUCKDB_PATH` | Non | Chemin base (défaut `./data/polluxbot.duckdb`) |
| `ODDSAPI_KEY` | Recommandé | Cotes Betclic/Winamax |
| `YOUTUBE_API_KEY` | Non | Highlights / previews auto |
| `OPENROUTER_API_KEY` | Non | Analyse tactique IA |
| `APP_PASSWORD` | Non | Protection app si hébergement public (défaut `cdm`) |

Ne **jamais** committer `.env` (déjà dans `.gitignore`).

---

## Commandes

| Commande | Action |
|----------|--------|
| `.\run.ps1 install-ui` | Installe Streamlit + deps UI |
| `.\run.ps1 first-run` | Ingestion initiale + stats joueurs |
| `.\run.ps1 app` | Streamlit → http://localhost:8501 |
| `.\run.ps1 audit` | Rapport couverture DuckDB |
| `.\run.ps1 load-cdm` | Backfill FBref (fermer l'app avant) |
| `.\run.ps1 test-all` | 67 tests pytest |

---

## Tests & CI

```powershell
.\run.ps1 test-all
# ou (plus rapide, sans run.ps1)
py -m pytest tests/ -q
```

Workflow `.github/workflows/ci.yml` sur chaque push.

---

## Publier / mettre à jour GitHub

```powershell
cd "c:\Users\PolluxGronier\Downloads\Project ia foot cdm\algo-pollux"

git status          # pas de .env, .venv, *.duckdb
git add .
git commit -m "votre message"
git push origin main
```

Premier push (repo vide sur GitHub) :

```powershell
git init
git add .
git commit -m "PolluxBot CDM — dashboard CDM 2026"
git branch -M main
git remote add origin https://github.com/PolluxGronier/Cdm-analysis.git
git push -u origin main
```

Détail coûts API & Streamlit Cloud : [DEPLOY.md](DEPLOY.md).

---

## Déployer en ligne (Streamlit Community Cloud)

1. Repo public `Cdm-analysis` sur GitHub  
2. [share.streamlit.io](https://share.streamlit.io) → New app → `app.py`  
3. Secrets (optionnel) : voir `.streamlit/secrets.toml.example`  

---

## Dépannage

| Problème | Solution |
|----------|----------|
| `git push` : `src refspec main does not match any` | Faire `git add .` puis `git commit` **avant** le push |
| Tests interrompus (`KeyboardInterrupt`) | Relancer `py -m pytest tests/ -q` ou ignorer si tu pushes le code |
| DuckDB verrouillée | Fermer Streamlit + tuer les process `python` |
| Pas de cotes FR | Ajouter `ODDSAPI_KEY` dans `.env` |
| `python` introuvable | Utiliser `py` (launcher Windows) |

---

## Licence

MIT — voir [LICENSE](LICENSE).

---

## Auteur

**PolluxGronier** — intelligence sportive, ML appliqué au football, UI data-driven.
