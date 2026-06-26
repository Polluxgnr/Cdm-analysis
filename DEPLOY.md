# Déploiement & coûts API — PolluxBot CDM

## Publier sur GitHub (première fois)

Depuis PowerShell, dans le dossier du projet **sans secrets** :

```powershell
cd "c:\Users\PolluxGronier\Downloads\Project ia foot cdm\algo-pollux"

# Vérifier qu'aucun secret n'est listé
git status
# Tu ne dois PAS voir : .env, .venv/, *.duckdb

git init
git add .
git status
git commit -m "PolluxBot CDM v2.1 — dashboard prédictions Coupe du Monde 2026"

git branch -M main
git remote add origin https://github.com/VOTRE_USER/polluxbot-cdm.git
git push -u origin main
```

Crée d'abord le repo vide sur [github.com/new](https://github.com/new) (sans README ni .gitignore — déjà dans le projet).

### Alternative : repo `polluxbot-cdm/`

Le dossier `polluxbot-cdm/` est une copie synchronisée pour publication. Mêmes commandes en remplaçant le `cd`.

---

## Rendre l'app accessible à d'autres

| Option | Coût | Qui paie les APIs ? | Notes |
|--------|------|---------------------|-------|
| **GitHub public (code seul)** | Gratuit | Chacun avec ses clés | Recommandé portfolio — les visiteurs clonent et lancent en local |
| **Streamlit Community Cloud** | Gratuit | **Toi** (clés dans Secrets) | URL publique `*.streamlit.app` — quota limité |
| **Railway / Render / Fly.io** | Freemium puis ~5–20 €/mois | **Toi** | VM toujours allumée = sync FBref/cotes en continu |
| **Vercel** | Pas adapté | — | Streamlit n'est pas fait pour Vercel serverless |
| **Docker + VPS** | ~5 €/mois | **Toi** | Contrôle total |

### Règle importante

**Si tu héberges une instance publique avec TES clés API dans `.env`, chaque visiteur consomme TON quota.**  
Pour un portfolio open-source, le modèle sain est :

1. Repo public sur GitHub  
2. `.env.example` sans secrets  
3. Chaque utilisateur crée ses propres clés (gratuites en dev)  
4. Optionnel : une démo Streamlit **sans** OddsAPI/YouTube (mode dégradé)

---

## Coûts des APIs (2026)

| Service | Gratuit ? | Usage PolluxBot | Risque si app publique |
|---------|-----------|-----------------|------------------------|
| **FBref / soccerdata** | Oui | Scores, joueurs | Rate-limit IP — pas de facturation |
| **Open-Meteo** | Oui | Météo stades | Illimité raisonnable |
| **The Odds API** | ~500 req/mois | Cotes Betclic/Winamax | **Payant au-delà** — ~30 req/jour en sync auto |
| **YouTube Data API** | 10 000 unités/jour | 3 recherches/match ≈ 300 unités | Quota partagé si une seule clé |
| **OpenRouter** | Pay-per-token | Narratif IA (optionnel) | Faible si section repliée |
| **NewsAPI** | 100 req/jour | Flux actus (optionnel) | Limite rapide |

**Sans aucune clé** : l'app tourne (FBref cache, prédictions ML, UI) — pas de cotes live ni vidéos YouTube auto.

---

## Démo publique recommandée (sans te ruiner)

1. Héberge sur **Streamlit Cloud** avec secrets **vides** ou clés à quota minimal  
2. Désactive sync agressive : les visiteurs voient données en cache / mode lecture  
3. Ou publie **uniquement le code** + GIF dans le README — pas d'hébergement 24/7

---

## Héberger sur Streamlit Community Cloud (gratuit)

1. Pousse le repo sur GitHub (voir ci-dessus).
2. Va sur [share.streamlit.io](https://share.streamlit.io) → **New app** → sélectionne le repo.
3. **Main file path** : `app.py`  
4. **Secrets** (Settings → Secrets) — copie depuis `.streamlit/secrets.toml.example` :

```toml
APP_PASSWORD = "cdm"
ODDSAPI_KEY = "ta_cle"
YOUTUBE_API_KEY = ""
```

5. L'app sera sur `https://VOTRE-APP.streamlit.app` — **protégée par mot de passe** (`cdm` par défaut).

### Sync OddsAPI économe

- Cache cotes **90 min** par match sélectionné.
- Pas de re-fetch OddsAPI pour les matchs **terminés**.
- FBref reste **incremental** (scores/joueurs uniquement si nouveauté).

---

## CI GitHub Actions

Le workflow `.github/workflows/ci.yml` lance pytest sur chaque push — **gratuit** pour repos publics (2000 min/mois).

```powershell
# Tester comme la CI avant push
.\run.ps1 test
```
