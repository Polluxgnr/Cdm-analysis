"""PolluxBot CDM — team ML, Poisson blend, player scorer, calibration, SHAP."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight

from pollux_config import LEAGUE_PLAYER_AVERAGES, ROOT, get_settings
from pollux_data import DataStore, enrich_match_context, get_match_features, sync_log

OUTCOME_LABELS = ["H", "D", "A"]
OUTCOME_MAP = {"H": 0, "D": 1, "A": 2}

TEAM_FEATURES = [
    "elo_home", "elo_away", "elo_diff",
    "form_home_attack_5", "form_away_attack_5",
    "form_home_defense_5", "form_away_defense_5",
    "is_neutral", "is_knockout",
    "temperature_c", "precipitation_mm", "wind_speed_kmh",
    "home_rest_days", "away_rest_days", "rest_differential",
    "referee_pen_rate", "referee_card_rate",
]


# ---------------------------------------------------------------------------
# Elo (strict pre-kickoff)
# ---------------------------------------------------------------------------


def _expected_home(elo_h: float, elo_a: float, neutral: bool, ha: float = 100.0) -> float:
    adv = 0.0 if neutral else ha
    return 1.0 / (1.0 + 10 ** (-(elo_h + adv - elo_a) / 400))


def _goal_diff_multiplier(goal_diff: int) -> float:
    if goal_diff <= 0:
        return 1.0
    return float(np.log(goal_diff + 1.0) + 1.0)


def _match_k_factor(is_knockout: bool, competition: str = "") -> float:
    comp = str(competition or "").lower()
    if is_knockout:
        return 48.0
    if "world cup" in comp or "euro" in comp:
        return 42.0 if "qualif" in comp else 44.0
    if "friendly" in comp or "amical" in comp:
        return 22.0
    return 36.0


def _update_elo(elo_h: float, elo_a: float, hs: int, aws: int, neutral: bool, k: float = 40.0) -> tuple[float, float]:
    exp = _expected_home(elo_h, elo_a, neutral)
    act = 1.0 if hs > aws else (0.5 if hs == aws else 0.0)
    gd = abs(hs - aws)
    d = k * _goal_diff_multiplier(gd) * (act - exp)
    return elo_h + d, elo_a - d


def add_elo_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("match_date").copy()
    ratings: dict[str, float] = {}
    eh, ea = [], []
    for row in out.itertuples(index=False):
        h, a = row.home_team, row.away_team
        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)
        eh.append(rh)
        ea.append(ra)
        if pd.notna(row.home_score) and pd.notna(row.away_score):
            k = _match_k_factor(
                bool(getattr(row, "is_knockout", False)),
                str(getattr(row, "competition", "") or ""),
            )
            nh, na = _update_elo(
                rh, ra, int(row.home_score), int(row.away_score), bool(row.is_neutral), k=k,
            )
            ratings[h], ratings[a] = nh, na
    out["elo_home"] = eh
    out["elo_away"] = ea
    out["elo_diff"] = out["elo_home"] - out["elo_away"]
    return out


def _outcome(hs: int, aws: int) -> str:
    if hs > aws:
        return "H"
    if hs == aws:
        return "D"
    return "A"


def add_form_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    out = df.sort_values("match_date").copy()
    for side, team_col, gf_col, ga_col in [
        ("home", "home_team", "home_score", "away_score"),
        ("away", "away_team", "away_score", "home_score"),
    ]:
        out[f"form_{side}_attack_{window}"] = (
            out.groupby(team_col)[gf_col].transform(lambda x: x.rolling(window, min_periods=1).mean().shift(1))
        )
        out[f"form_{side}_defense_{window}"] = (
            out.groupby(team_col)[ga_col].transform(lambda x: x.rolling(window, min_periods=1).mean().shift(1))
        )
    return out


def add_unified_team_form(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Forme venue-agnostic + moyennes carrière (tous matchs) par équipe."""
    out = df.sort_values("match_date").copy()
    if out.empty:
        return out
    home = out[["match_id", "match_date", "home_team", "home_score", "away_score"]].copy()
    home.columns = ["match_id", "match_date", "team", "gf", "ga"]
    away = out[["match_id", "match_date", "away_team", "away_score", "home_score"]].copy()
    away.columns = ["match_id", "match_date", "team", "gf", "ga"]
    long = pd.concat([home, away], ignore_index=True).sort_values("match_date")
    long["career_attack"] = long.groupby("team")["gf"].transform(
        lambda x: x.expanding(min_periods=1).mean().shift(1)
    )
    long["career_defense"] = long.groupby("team")["ga"].transform(
        lambda x: x.expanding(min_periods=1).mean().shift(1)
    )
    long[f"team_form_attack_{window}"] = long.groupby("team")["gf"].transform(
        lambda x: x.rolling(window, min_periods=1).mean().shift(1)
    )
    long[f"team_form_defense_{window}"] = long.groupby("team")["ga"].transform(
        lambda x: x.rolling(window, min_periods=1).mean().shift(1)
    )
    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        sub = long.rename(columns={"team": team_col})
        cols = [
            team_col, "match_id", "career_attack", "career_defense",
            f"team_form_attack_{window}", f"team_form_defense_{window}",
        ]
        sub = sub[cols].rename(columns={
            "career_attack": f"{side}_career_attack",
            "career_defense": f"{side}_career_defense",
            f"team_form_attack_{window}": f"{side}_team_form_attack_{window}",
            f"team_form_defense_{window}": f"{side}_team_form_defense_{window}",
        })
        out = out.merge(sub, on=["match_id", team_col], how="left")
    return out


def attach_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        wx = con.execute("SELECT match_id, temperature_c, precipitation_mm, wind_speed_kmh FROM weather_snapshots").df()
    if wx.empty:
        df = df.copy()
        df["temperature_c"] = 15.0
        df["precipitation_mm"] = 0.0
        df["wind_speed_kmh"] = 10.0
        return df
    latest = wx.drop_duplicates("match_id", keep="last")
    return df.merge(latest, on="match_id", how="left").fillna({
        "temperature_c": 15.0, "precipitation_mm": 0.0, "wind_speed_kmh": 10.0,
    })


def build_team_feature_matrix(df: pd.DataFrame, *, as_of_date: str | date | None = None) -> pd.DataFrame:
    work = df.copy()
    work["match_date"] = pd.to_datetime(work["match_date"])
    if as_of_date:
        work = work[work["match_date"] < pd.Timestamp(as_of_date)]
    if "is_knockout" not in work.columns:
        work["is_knockout"] = False
    if "is_neutral" not in work.columns:
        work["is_neutral"] = False
    work = add_elo_features(work)
    work = add_form_features(work, 5)
    work = add_unified_team_form(work, 5)
    work = enrich_match_context(work)
    for c in TEAM_FEATURES:
        if c not in work.columns:
            work[c] = 0.0
    work[TEAM_FEATURES] = work[TEAM_FEATURES].fillna(0.0)
    if "home_score" in work.columns:
        work["outcome"] = work.apply(
            lambda r: _outcome(int(r["home_score"]), int(r["away_score"]))
            if pd.notna(r["home_score"]) and pd.notna(r["away_score"]) else None,
            axis=1,
        )
    return work


# ---------------------------------------------------------------------------
# Poisson blend
# ---------------------------------------------------------------------------

INTL_AVG_GOALS_PER_TEAM = 1.40


def _elo_implied_lambdas(elo_h: float, elo_a: float, *, neutral: bool) -> tuple[float, float]:
    """λ attendus dérivés de l'écart Elo (terrain neutre = symétrique)."""
    ha = 0.0 if neutral else 100.0
    diff = ((elo_h + ha) - elo_a) / 400.0
    base = INTL_AVG_GOALS_PER_TEAM
    lam_h = base * float(np.exp(0.55 * diff))
    lam_a = base * float(np.exp(-0.55 * diff))
    return lam_h, lam_a


def _safe_float(val, default: float) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        v = float(val)
        return default if np.isnan(v) else v
    except (TypeError, ValueError):
        return default


def _attack_prior_from_row(row: pd.Series, side: str, *, neutral: bool) -> tuple[float, dict[str, float]]:
    """Carrière (45%) + Elo (35%) + forme 5 matchs (20%) — tendance récente en confirmation."""
    elo_h = _safe_float(row.get("elo_home"), 1500.0)
    elo_a = _safe_float(row.get("elo_away"), 1500.0)
    elo_lh, elo_la = _elo_implied_lambdas(elo_h, elo_a, neutral=neutral)
    elo_lam = elo_lh if side == "home" else elo_la

    career = _safe_float(row.get(f"{side}_career_attack"), 0.0)
    form5 = _safe_float(row.get(f"{side}_team_form_attack_5"), 0.0)
    if career <= 0.15:
        career = _safe_float(row.get(f"form_{side}_attack_5"), INTL_AVG_GOALS_PER_TEAM)
    if form5 <= 0.15:
        form5 = career
    squad_xg = _safe_float(row.get(f"{side}_squad_xg_pg"), 0.0)
    if squad_xg > 0.2:
        career = 0.85 * career + 0.15 * squad_xg
        form5 = 0.85 * form5 + 0.15 * squad_xg

    prior = 0.45 * career + 0.35 * elo_lam + 0.20 * form5
    return prior, {"career": career, "elo": elo_lam, "form5": form5, "squad_xg": squad_xg}


def resolve_goal_lambdas(
    lam_h_raw: float,
    lam_a_raw: float,
    row: pd.Series | None = None,
) -> tuple[float, float]:
    """λ Poisson : blend GBM + prior multi-sources (carrière, Elo, tendance 5j)."""
    row = row if row is not None else pd.Series(dtype=float)
    neutral = bool(row.get("is_neutral", False))
    prior_h, _ = _attack_prior_from_row(row, "home", neutral=neutral)
    prior_a, _ = _attack_prior_from_row(row, "away", neutral=neutral)
    lam_h = 0.35 * float(lam_h_raw) + 0.65 * prior_h
    lam_a = 0.35 * float(lam_a_raw) + 0.65 * prior_a
    lo, hi = (0.75, 3.4) if neutral else (0.85, 3.8)
    lo_a, hi_a = (0.75, 3.4) if neutral else (0.75, 3.5)
    lam_h = float(np.clip(lam_h, lo, hi))
    lam_a = float(np.clip(lam_a, lo_a, hi_a))
    min_total = 2.05
    tot = lam_h + lam_a
    if tot < min_total:
        scale = min_total / max(tot, 0.01)
        lam_h = min(lam_h * scale, hi)
        lam_a = min(lam_a * scale, hi_a)
    return lam_h, lam_a


def resolve_goal_lambdas_with_breakdown(
    lam_h_raw: float,
    lam_a_raw: float,
    row: pd.Series | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Comme resolve_goal_lambdas mais avec détail pour l'UI."""
    row = row if row is not None else pd.Series(dtype=float)
    neutral = bool(row.get("is_neutral", False))
    prior_h, br_h = _attack_prior_from_row(row, "home", neutral=neutral)
    prior_a, br_a = _attack_prior_from_row(row, "away", neutral=neutral)
    lam_h = 0.35 * float(lam_h_raw) + 0.65 * prior_h
    lam_a = 0.35 * float(lam_a_raw) + 0.65 * prior_a
    lo, hi = (0.75, 3.4) if neutral else (0.85, 3.8)
    lo_a, hi_a = (0.75, 3.4) if neutral else (0.75, 3.5)
    lam_h = float(np.clip(lam_h, lo, hi))
    lam_a = float(np.clip(lam_a, lo_a, hi_a))
    tot = lam_h + lam_a
    if tot < 2.05:
        scale = 2.05 / max(tot, 0.01)
        lam_h = min(lam_h * scale, hi)
        lam_a = min(lam_a * scale, hi_a)
    poisson_p = poisson_outcome_probs(lam_h, lam_a)
    breakdown = {
        "neutral": neutral,
        "gbm_home": float(lam_h_raw),
        "gbm_away": float(lam_a_raw),
        "prior_home": prior_h,
        "prior_away": prior_a,
        "home": br_h,
        "away": br_a,
        "poisson_home_win": poisson_p["home"],
        "weights": "35% GBM + 65% (45% carrière · 35% Elo · 20% forme 5m)",
    }
    return lam_h, lam_a, breakdown


def score_matrix(lambda_h: float, lambda_a: float, max_goals: int = 8) -> np.ndarray:
    lh, la = max(lambda_h, 0.01), max(lambda_a, 0.01)
    m = np.outer(poisson.pmf(range(max_goals + 1), lh), poisson.pmf(range(max_goals + 1), la))
    return m / m.sum()


def outcome_probs_from_matrix(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    h = d = a = 0.0
    for i in range(n):
        for j in range(n):
            if i > j:
                h += matrix[i, j]
            elif i == j:
                d += matrix[i, j]
            else:
                a += matrix[i, j]
    return np.array([h, d, a])


def blend_probs(clf_probs: np.ndarray, lambda_h: float, lambda_a: float, alpha: float) -> np.ndarray:
    poisson_p = outcome_probs_from_matrix(score_matrix(lambda_h, lambda_a))
    blended = alpha * clf_probs + (1 - alpha) * poisson_p
    return blended / blended.sum()


def probs_array_to_hda(probs: np.ndarray) -> dict[str, float]:
    return {"home": float(probs[0]), "draw": float(probs[1]), "away": float(probs[2])}


def elo_implied_1x2_probs(
    elo_home: float,
    elo_away: float,
    *,
    neutral: bool = False,
) -> dict[str, float]:
    """Formule Elo 3 issues : partage non-nul selon ratings + nul qui se resserre si écart Elo."""
    cfg = get_settings().engine().get("elo", {})
    ha = float(cfg.get("home_advantage", 100))
    adv = 0.0 if neutral else ha
    diff = (elo_home + adv) - elo_away
    exp_h = 10 ** ((elo_home + adv) / 400.0)
    exp_a = 10 ** (elo_away / 400.0)
    share_home = exp_h / (exp_h + exp_a)
    draw = 0.27 * float(np.exp(-abs(diff) / 250.0))
    draw = float(np.clip(draw, 0.08, 0.32))
    rem = 1.0 - draw
    home = rem * share_home
    away = rem * (1.0 - share_home)
    return {"home": home, "draw": draw, "away": away}


def poisson_outcome_probs(lambda_h: float, lambda_a: float, max_goals: int = 8) -> dict[str, float]:
    return probs_array_to_hda(outcome_probs_from_matrix(score_matrix(lambda_h, lambda_a, max_goals)))


@dataclass
class PoissonMarkets:
    """Marchés dérivés de la matrice Poisson (λ domicile / extérieur)."""

    over_15: float
    over_25: float
    over_35: float
    btts_yes: float
    top_scorelines: list[tuple[str, float]]


def derive_poisson_markets(
    lambda_h: float,
    lambda_a: float,
    *,
    max_goals: int = 8,
    top_n: int = 6,
) -> PoissonMarkets:
    """Over/Under, BTTS et scores exacts les plus probables depuis λ."""
    m = score_matrix(lambda_h, lambda_a, max_goals)
    n = m.shape[0]
    over_15 = over_25 = over_35 = btts = 0.0
    score_probs: list[tuple[str, float]] = []
    for i in range(n):
        for j in range(n):
            p = float(m[i, j])
            total = i + j
            if total >= 2:
                over_15 += p
            if total >= 3:
                over_25 += p
            if total >= 4:
                over_35 += p
            if i >= 1 and j >= 1:
                btts += p
            score_probs.append((f"{i}-{j}", p))
    score_probs.sort(key=lambda x: -x[1])
    return PoissonMarkets(
        over_15=over_15,
        over_25=over_25,
        over_35=over_35,
        btts_yes=btts,
        top_scorelines=score_probs[:top_n],
    )


def pick_favored_outcome(probs: dict[str, float]) -> tuple[str, float]:
    """Issue 1X2 la plus probable (home/draw/away)."""
    items = [("home", probs.get("home", 0)), ("draw", probs.get("draw", 0)), ("away", probs.get("away", 0))]
    best = max(items, key=lambda x: x[1])
    return best[0], float(best[1])


@dataclass
class PredictionLayers:
    """Décomposition Pollux : classifieur ML, Poisson (λ), Elo, moyenne interne."""

    classifier: dict[str, float]
    poisson: dict[str, float]
    elo: dict[str, float]
    pollux_stack: dict[str, float]
    lambda_home: float
    lambda_away: float
    lambda_breakdown: dict[str, Any] | None = None


def _average_hda_dicts(components: list[dict[str, float]]) -> dict[str, float]:
    if not components:
        return {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}
    keys = ("home", "draw", "away")
    out = {k: float(np.mean([c[k] for c in components])) for k in keys}
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def _weighted_hda_dicts(
    components: list[dict[str, float]],
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Stack interne pondéré — Poisson > Elo > classifieur (meilleure calibration empirique)."""
    if not components:
        return {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}
    if weights is None:
        weights = [1.0 / len(components)] * len(components)
    w = np.array(weights[: len(components)], dtype=float)
    w = w / w.sum()
    keys = ("home", "draw", "away")
    out = {
        k: float(sum(w[i] * float(components[i][k]) for i in range(len(components))))
        for k in keys
    }
    s = sum(out.values()) or 1.0
    return {k: v / s for k, v in out.items()}


def _calibrate_draw_in_stack(
    stack: dict[str, float],
    lam_h: float,
    lam_a: float,
) -> dict[str, float]:
    """Renforce légèrement le nul quand λ proches (matchs serrés CDM)."""
    out = dict(stack)
    gap = abs(float(lam_h) - float(lam_a))
    if gap < 0.45 and out["draw"] < 0.28:
        boost = min(0.07, (0.45 - gap) * 0.12)
        out["draw"] = out["draw"] + boost
        rem = out["home"] + out["away"]
        if rem > 1e-9:
            scale = (1.0 - out["draw"]) / rem
            out["home"] *= scale
            out["away"] *= scale
    s = sum(out.values()) or 1.0
    return {k: v / s for k, v in out.items()}


def compute_prediction_layers(match_id: str) -> PredictionLayers | None:
    """Recompose Elo / Poisson / XGBoost-GBM séparément pour un match (données DuckDB)."""
    if not match_id:
        return None
    try:
        bundle = TeamModelBundle.load()
    except Exception:
        return None
    feat = get_match_features(match_id)
    if feat is None:
        return None
    store = DataStore()
    with store.connection() as con:
        hist = con.execute(
            """
            SELECT match_id, match_date, home_team, away_team, home_score, away_score,
                   is_neutral, is_knockout, referee, home_rest_days, away_rest_days,
                   rest_differential, referee_pen_rate, referee_card_rate
            FROM matches
            WHERE match_date <= ?
            ORDER BY match_date ASC
            """,
            [feat["match_date"]],
        ).df()
    if hist.empty:
        return None
    hist = attach_weather_features(hist)
    fm = build_team_feature_matrix(hist, as_of_date=None)
    row_df = fm[fm["match_id"] == match_id]
    if row_df.empty:
        return None
    row = row_df.iloc[0]
    feature_row = pd.Series({c: float(row.get(c, 0.0) or 0.0) for c in bundle.feature_cols})
    X = feature_row[bundle.feature_cols].to_frame().T.fillna(0.0)
    raw_p = bundle.classifier.predict_proba(X)
    cal_p = apply_calibration(raw_p, bundle.calibrators)[0]
    row_enriched = row.copy()
    with store.connection() as con:
        for side, team_col in (("home", "home_team"), ("away", "away_team")):
            team = str(row[team_col])
            sq = con.execute(
                """
                SELECT COALESCE(SUM(p.xg), 0), COALESCE(SUM(p.minutes), 0)
                FROM player_match_logs p
                JOIN matches m ON m.match_id = p.match_id
                WHERE p.team = ? AND m.match_date <= ?
                """,
                [team, feat["match_date"]],
            ).fetchone()
            if sq and sq[1] and float(sq[1]) > 0:
                row_enriched[f"{side}_squad_xg_pg"] = float(sq[0]) / float(sq[1]) * 90.0
    lam_h, lam_a, breakdown = resolve_goal_lambdas_with_breakdown(
        float(bundle.reg_home.predict(X)[0]),
        float(bundle.reg_away.predict(X)[0]),
        row_enriched,
    )
    classifier = probs_array_to_hda(cal_p)
    poisson = poisson_outcome_probs(lam_h, lam_a)
    elo_h = float(row.get("elo_home", 1500.0) or 1500.0)
    elo_a = float(row.get("elo_away", 1500.0) or 1500.0)
    neutral = bool(row.get("is_neutral", False))
    elo = elo_implied_1x2_probs(elo_h, elo_a, neutral=neutral)
    stack = _weighted_hda_dicts([classifier, poisson, elo], [0.30, 0.44, 0.26])
    stack = _calibrate_draw_in_stack(stack, lam_h, lam_a)
    return PredictionLayers(
        classifier=classifier,
        poisson=poisson,
        elo=elo,
        pollux_stack=stack,
        lambda_home=lam_h,
        lambda_away=lam_a,
        lambda_breakdown=breakdown,
    )


def compute_reflection_layers(match_id: str) -> PredictionLayers | None:
    """Elo + Poisson + ML — avec repli si le bundle joblib est absent."""
    full = compute_prediction_layers(match_id)
    if full is not None:
        return full
    feat = get_match_features(match_id)
    if feat is None:
        return None
    elo_h = float(feat.get("elo_home", 1500.0) or 1500.0)
    elo_a = float(feat.get("elo_away", 1500.0) or 1500.0)
    neutral = bool(feat.get("is_neutral", False))
    elo = elo_implied_1x2_probs(elo_h, elo_a, neutral=neutral)
    pred = load_stored_prediction(match_id)
    lam_h_raw = float(pred.lambda_home) if pred else 1.25
    lam_a_raw = float(pred.lambda_away) if pred else 1.05
    lam_h, lam_a, breakdown = resolve_goal_lambdas_with_breakdown(lam_h_raw, lam_a_raw, pd.Series(feat))
    poisson = poisson_outcome_probs(lam_h, lam_a)
    if pred:
        classifier = {
            "home": float(pred.prob_home),
            "draw": float(pred.prob_draw),
            "away": float(pred.prob_away),
        }
    else:
        classifier = dict(poisson)
    stack = _weighted_hda_dicts([classifier, poisson, elo], [0.30, 0.44, 0.26])
    stack = _calibrate_draw_in_stack(stack, lam_h, lam_a)
    return PredictionLayers(
        classifier=classifier,
        poisson=poisson,
        elo=elo,
        pollux_stack=stack,
        lambda_home=lam_h,
        lambda_away=lam_a,
        lambda_breakdown=breakdown,
    )


# ---------------------------------------------------------------------------


def rank_probability_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    cum_pred = np.cumsum(y_proba, axis=1)
    rps = 0.0
    for i in range(len(y_true)):
        cum_obs = np.zeros(3)
        cum_obs[int(y_true[i]) :] = 1.0
        rps += np.sum((cum_pred[i] - cum_obs) ** 2) / 2.0
    return float(rps / len(y_true))


def evaluate_probs(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    brier = float(np.mean([
        brier_score_loss((y_true == k).astype(int), y_proba[:, k]) for k in range(3)
    ]))
    return {
        "accuracy": float((y_proba.argmax(1) == y_true).mean()),
        "brier": brier,
        "log_loss": float(log_loss(y_true, y_proba, labels=[0, 1, 2])),
        "rps": rank_probability_score(y_true, y_proba),
    }


def calibrate_isotonic_oof(
    clf: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
) -> list[IsotonicRegression]:
    """Per-class isotonic calibrators fitted on out-of-fold positive-class probabilities."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof = np.zeros((len(y), 3))
    for train_idx, test_idx in tscv.split(X):
        fold_clf = _clone_classifier(clf)
        fold_clf.fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = fold_clf.predict_proba(X.iloc[test_idx])
    calibrators: list[IsotonicRegression] = []
    for k in range(3):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof[:, k], (y == k).astype(int))
        calibrators.append(iso)
    return calibrators


def apply_calibration(proba: np.ndarray, calibrators: list[IsotonicRegression]) -> np.ndarray:
    cols = np.column_stack([calibrators[k].predict(proba[:, k]) for k in range(3)])
    cols = np.clip(cols, 1e-6, 1 - 1e-6)
    return cols / cols.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# SHAP (pre-compute, persist JSON)
# ---------------------------------------------------------------------------


def compute_shap_drivers(model: Any, X: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    """Top +/- SHAP drivers; falls back to feature importances if shap unavailable."""
    row = X.iloc[[0]]
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(row)
        if isinstance(sv, list):
            # multiclass: use predicted class slice
            pred = int(model.predict(row)[0])
            values = sv[pred][0]
        else:
            values = sv[0]
        pairs = sorted(zip(feature_names, values), key=lambda x: abs(x[1]), reverse=True)
        pos = [(n, float(v)) for n, v in pairs if v > 0][:3]
        neg = [(n, float(v)) for n, v in pairs if v < 0][:3]
        return {"positive": pos, "negative": neg, "method": "shap"}
    except Exception:
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            pairs = sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True)
            top = [(n, float(v)) for n, v in pairs[:3]]
            return {"positive": top, "negative": [], "method": "feature_importance"}
        return {"positive": [], "negative": [], "method": "none"}


# ---------------------------------------------------------------------------
# Model bundle
# ---------------------------------------------------------------------------


def _build_classifier(cfg: dict[str, Any]) -> Any:
    backend = cfg.get("team_classifier", "sklearn")
    xgb = cfg.get("xgboost", {})
    if backend == "xgboost":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=int(xgb.get("n_estimators", 150)),
                max_depth=int(xgb.get("max_depth", 4)),
                learning_rate=float(xgb.get("learning_rate", 0.08)),
                random_state=int(cfg.get("random_state", 42)),
                eval_metric="mlogloss",
            )
        except ImportError:
            pass
    return GradientBoostingClassifier(
        n_estimators=int(xgb.get("n_estimators", 150)),
        max_depth=int(xgb.get("max_depth", 4)),
        learning_rate=float(xgb.get("learning_rate", 0.08)),
        random_state=int(cfg.get("random_state", 42)),
    )


def _clone_classifier(clf: Any) -> Any:
    cfg = get_settings().engine().get("modeling", {})
    return _build_classifier(cfg)


@dataclass
class TeamModelBundle:
    classifier: Any
    reg_home: GradientBoostingRegressor
    reg_away: GradientBoostingRegressor
    calibrators: list[IsotonicRegression]
    feature_cols: list[str]
    poisson_alpha: float
    version: str = "v2.0"

    def save(self, path: Path | None = None) -> Path:
        settings = get_settings()
        path = path or settings.models_dir / "team_bundle_v2.joblib"
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> TeamModelBundle:
        settings = get_settings()
        path = path or settings.models_dir / "team_bundle_v2.joblib"
        return joblib.load(path)


@dataclass
class PlayerScorerBundle:
    model: Any
    feature_cols: list[str]
    version: str = "v2.0-player"

    def save(self, path: Path | None = None) -> Path:
        settings = get_settings()
        path = path or settings.models_dir / "player_scorer_v2.joblib"
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> PlayerScorerBundle:
        settings = get_settings()
        path = path or settings.models_dir / "player_scorer_v2.joblib"
        return joblib.load(path)

def train_team_models(df: pd.DataFrame) -> TeamModelBundle:
    cfg = get_settings().engine().get("modeling", {})
    featured = build_team_feature_matrix(df)
    featured = featured.dropna(subset=["outcome"])
    feat_cols = [c for c in TEAM_FEATURES if c in featured.columns]
    X = featured[feat_cols].fillna(0.0)
    y = featured["outcome"].map(OUTCOME_MAP).to_numpy()

    clf = _build_classifier(cfg)
    weights = compute_sample_weight(class_weight="balanced", y=y)
    clf.fit(X, y, sample_weight=weights)

    calibrators = calibrate_isotonic_oof(clf, X, y)

    reg_h = GradientBoostingRegressor(random_state=42)
    reg_a = GradientBoostingRegressor(random_state=42)
    reg_h.fit(X, featured["home_score"].clip(0, 8))
    reg_a.fit(X, featured["away_score"].clip(0, 8))

    bundle = TeamModelBundle(
        classifier=clf,
        reg_home=reg_h,
        reg_away=reg_a,
        calibrators=calibrators,
        feature_cols=feat_cols,
        poisson_alpha=float(cfg.get("poisson_alpha", 0.75)),
    )
    bundle.save()
    sync_log("INFO", f"Team model trained on {len(X)} matches")
    return bundle


# ---------------------------------------------------------------------------
# Inference + DuckDB persistence
# ---------------------------------------------------------------------------


@dataclass
class MatchPrediction:
    match_id: str
    prob_home: float
    prob_draw: float
    prob_away: float
    lambda_home: float
    lambda_away: float
    predicted_outcome: str
    shap_json: str


def predict_match(
    feature_row: pd.Series,
    bundle: TeamModelBundle,
    *,
    match_id: str = "",
    as_of_date: date | None = None,
    persist: bool = True,
) -> MatchPrediction:
    X = feature_row[bundle.feature_cols].to_frame().T.fillna(0.0)
    raw_p = bundle.classifier.predict_proba(X)
    cal_p = apply_calibration(raw_p, bundle.calibrators)[0]
    lam_h, lam_a = resolve_goal_lambdas(
        float(bundle.reg_home.predict(X)[0]),
        float(bundle.reg_away.predict(X)[0]),
        feature_row,
    )
    blended = blend_probs(cal_p, lam_h, lam_a, bundle.poisson_alpha)
    idx = int(blended.argmax())
    shap = compute_shap_drivers(bundle.classifier, X, bundle.feature_cols)

    pred = MatchPrediction(
        match_id=match_id,
        prob_home=float(blended[0]),
        prob_draw=float(blended[1]),
        prob_away=float(blended[2]),
        lambda_home=lam_h,
        lambda_away=lam_a,
        predicted_outcome=OUTCOME_LABELS[idx],
        shap_json=json.dumps(shap),
    )
    if persist and match_id:
        _save_prediction(pred, as_of_date or date.today())
    return pred


def _save_prediction(pred: MatchPrediction, as_of_date: date) -> None:
    store = DataStore()
    store.init_schema()
    row = pd.DataFrame([{
        "prediction_id": str(uuid.uuid4())[:12],
        "match_id": pred.match_id,
        "predicted_at": datetime.now(timezone.utc),
        "as_of_date": as_of_date,
        "prob_home": pred.prob_home,
        "prob_draw": pred.prob_draw,
        "prob_away": pred.prob_away,
        "lambda_home": pred.lambda_home,
        "lambda_away": pred.lambda_away,
        "predicted_outcome": pred.predicted_outcome,
        "shap_json": pred.shap_json,
        "model_version": "v2.0",
        "actual_outcome": None,
        "brier_score": None,
    }])
    with store.connection() as con:
        con.register("_p", row)
        con.execute(
            """
            INSERT INTO predictions
            SELECT prediction_id, match_id, predicted_at, as_of_date,
                   prob_home, prob_draw, prob_away, lambda_home, lambda_away,
                   predicted_outcome, shap_json, model_version, actual_outcome, brier_score
            FROM _p
            """
        )


def read_prediction_shap(match_id: str) -> dict[str, Any]:
    store = DataStore()
    with store.connection() as con:
        row = con.execute(
            "SELECT shap_json, prob_home, prob_draw, prob_away, predicted_outcome FROM predictions WHERE match_id = ? ORDER BY predicted_at DESC LIMIT 1",
            [match_id],
        ).fetchone()
    if not row:
        return {}
    out: dict[str, Any] = {}
    if row[0]:
        out = json.loads(row[0])
    out["prob_home"] = row[1]
    out["prob_draw"] = row[2]
    out["prob_away"] = row[3]
    out["predicted_outcome"] = row[4]
    return out


def predict_fixture(
    home_team: str,
    away_team: str,
    *,
    match_id: str,
    persist: bool = True,
) -> MatchPrediction | None:
    """Single-fixture inference for dashboard (real-data-only from DuckDB)."""
    if not match_id:
        return None
    try:
        bundle = TeamModelBundle.load()
    except Exception:
        return None
    feat = get_match_features(match_id)
    if feat is None:
        sync_log("WARN", f"predict_fixture: match_id introuvable en base ({match_id})")
        return None

    # Build a consistent feature row by recomputing Elo/form on full match history up to kickoff.
    store = DataStore()
    with store.connection() as con:
        hist = con.execute(
            """
            SELECT match_id, match_date, home_team, away_team, home_score, away_score,
                   is_neutral, is_knockout, referee, home_rest_days, away_rest_days,
                   rest_differential, referee_pen_rate, referee_card_rate
            FROM matches
            WHERE match_date <= ?
            ORDER BY match_date ASC
            """,
            [feat["match_date"]],
        ).df()
    if hist.empty:
        return None
    hist = attach_weather_features(hist)
    fm = build_team_feature_matrix(hist, as_of_date=None)
    row_df = fm[fm["match_id"] == match_id]
    if row_df.empty:
        sync_log("WARN", f"predict_fixture: features manquantes pour {match_id}")
        return None
    row = row_df.iloc[0]
    feature_row = pd.Series({c: float(row.get(c, 0.0) or 0.0) for c in bundle.feature_cols})
    return predict_match(feature_row, bundle, match_id=match_id, persist=persist)


def load_stored_prediction(match_id: str) -> MatchPrediction | None:
    """Read latest ML prediction from DuckDB — delegates to pollux_data."""
    from pollux_data import load_stored_prediction as _load

    row = _load(match_id)
    if row is None:
        return None
    return MatchPrediction(
        match_id=row.match_id,
        prob_home=row.prob_home,
        prob_draw=row.prob_draw,
        prob_away=row.prob_away,
        lambda_home=row.lambda_home,
        lambda_away=row.lambda_away,
        predicted_outcome=row.predicted_outcome,
        shap_json="",
    )


def backfill_prediction_outcomes(matches: pd.DataFrame) -> int:
    """Set actual_outcome + brier on predictions when match scores exist."""
    if matches.empty:
        return 0
    store = DataStore()
    store.init_schema()
    done = 0
    scored = matches.dropna(subset=["home_score", "away_score"])
    with store.connection() as con:
        for row in scored.itertuples(index=False):
            mid = str(row.match_id)
            actual = _outcome(int(row.home_score), int(row.away_score))
            pred = con.execute(
                "SELECT prediction_id, prob_home, prob_draw, prob_away FROM predictions WHERE match_id = ? ORDER BY predicted_at DESC LIMIT 1",
                [mid],
            ).fetchone()
            if not pred:
                continue
            probs = np.array([pred[1], pred[2], pred[3]])
            brier = float(np.sum((probs - np.eye(3)[OUTCOME_MAP[actual]]) ** 2))
            con.execute(
                "UPDATE predictions SET actual_outcome = ?, brier_score = ? WHERE prediction_id = ?",
                [actual, brier, pred[0]],
            )
            done += 1
    return done


# ---------------------------------------------------------------------------
# Player scorer model
# ---------------------------------------------------------------------------

PLAYER_FEATURES = [
    "xg_per_90", "xa_per_90", "sca_per_90", "goals_per_90",
    "minutes_played_rolling", "is_penalty_taker", "opp_elo", "estimated_minutes",
]


def _impute_player_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, default in LEAGUE_PLAYER_AVERAGES.items():
        if col in out.columns:
            out[col] = out[col].replace(0, np.nan).fillna(default)
    return out


def build_player_training_set(logs: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame()
    df = logs.sort_values("match_date").copy()
    if "sca" not in df.columns:
        df["sca"] = 0.0
    df["scored"] = (df["goals"] > 0).astype(int)
    df["xg_per_90"] = np.where(df["minutes"] > 0, df["xg"] / df["minutes"] * 90, np.nan)
    df["xa_per_90"] = np.where(df["minutes"] > 0, df["xa"] / df["minutes"] * 90, np.nan)
    df["sca_per_90"] = np.where(df["minutes"] > 0, df["sca"] / df["minutes"] * 90, np.nan)
    df["goals_per_90"] = np.where(df["minutes"] > 0, df["goals"] / df["minutes"] * 90, np.nan)
    df["minutes_played_rolling"] = (
        df.groupby("player_name")["minutes"].transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
    )
    df["minutes_avg_5"] = df["minutes_played_rolling"]
    df["is_penalty_taker"] = df["is_penalty_taker"].astype(int)
    df["estimated_minutes"] = df["minutes_played_rolling"]
    m = matches[["match_id", "home_team", "away_team", "elo_home", "elo_away"]].copy()
    if not m.empty and "elo_home" in m.columns:
        df = df.merge(m, on="match_id", how="left", suffixes=("", "_m"))
        df["opp_elo"] = np.where(
            df["team"] == df["home_team"],
            df["elo_away"],
            np.where(df["team"] == df["away_team"], df["elo_home"], LEAGUE_PLAYER_AVERAGES["opp_elo"]),
        )
    else:
        df["opp_elo"] = LEAGUE_PLAYER_AVERAGES["opp_elo"]
    for c in PLAYER_FEATURES:
        if c not in df.columns:
            df[c] = LEAGUE_PLAYER_AVERAGES.get(c, 0.0)
    return _impute_player_features(df)


def train_player_scorer(logs: pd.DataFrame, matches: pd.DataFrame) -> PlayerScorerBundle | None:
    train_df = build_player_training_set(logs, matches)
    if train_df.empty or train_df["scored"].sum() < 10:
        sync_log("WARN", "Insufficient player logs for scorer model")
        return None
    X = train_df[PLAYER_FEATURES]
    y = train_df["scored"]
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X, y)
    bundle = PlayerScorerBundle(model=model, feature_cols=PLAYER_FEATURES)
    bundle.save()
    sync_log("INFO", f"Player scorer model trained on {len(X)} player-match rows")
    return bundle


def predict_player_score_prob(
    player_row: pd.Series,
    bundle: PlayerScorerBundle,
    *,
    match_id: str = "",
    persist: bool = False,
) -> float:
    X = player_row[bundle.feature_cols].to_frame().T.fillna(0.0)
    prob = float(bundle.model.predict_proba(X)[0, 1])
    if persist and match_id:
        store = DataStore()
        store.init_schema()
        shap = compute_shap_drivers(bundle.model, X, bundle.feature_cols)
        row = pd.DataFrame([{
            "prediction_id": str(uuid.uuid4())[:12],
            "match_id": match_id,
            "player_name": player_row.get("player_name", ""),
            "team": player_row.get("team", ""),
            "predicted_at": datetime.now(timezone.utc),
            "prob_score": prob,
            "shap_json": json.dumps(shap),
            "model_version": "v2.0-player",
            "actual_scored": None,
        }])
        with store.connection() as con:
            con.register("_ps", row)
            con.execute("INSERT INTO player_scorer_predictions SELECT * FROM _ps")
    return prob


# ---------------------------------------------------------------------------
# Temporal backtest (no leakage)
# ---------------------------------------------------------------------------


def run_temporal_backtest(df: pd.DataFrame, cutoff: str | None = None) -> dict[str, Any]:
    cfg = get_settings().engine().get("modeling", {})
    cutoff = cutoff or str(cfg.get("backtest_cutoff", "2018-01-01"))
    featured = build_team_feature_matrix(df)
    featured["match_date"] = pd.to_datetime(featured["match_date"])
    cutoff_ts = pd.Timestamp(cutoff)

    train = featured[(featured["match_date"] < cutoff_ts) & featured["outcome"].notna()]
    test = featured[(featured["match_date"] >= cutoff_ts) & featured["outcome"].notna()]

    bundle = train_team_models(train)
    feat = bundle.feature_cols
    probs = []
    for _, row in test.iterrows():
        pred = predict_match(row, bundle, match_id=str(row.get("match_id", "")), persist=False)
        probs.append([pred.prob_home, pred.prob_draw, pred.prob_away])
    y_true = test["outcome"].map(OUTCOME_MAP).to_numpy()
    y_proba = np.array(probs)
    metrics = evaluate_probs(y_true, y_proba)
    sync_log("INFO", f"Backtest metrics: {metrics}")
    return {"metrics": metrics, "train_size": len(train), "test_size": len(test), "bundle": bundle}


def train_and_save_from_csv(cutoff: str | None = None) -> dict[str, Any]:
    """Phase 2 CLI: load CSV, backtest, persist team + player bundles."""
    df = load_international_csv()
    result = run_temporal_backtest(df, cutoff=cutoff)
    bundle = result["bundle"]
    bundle.save()
    logs = seed_synthetic_player_logs(df.head(200))
    if not logs.empty:
        train_player_scorer(logs, build_team_feature_matrix(df.head(200)))
    return {
        "metrics": result["metrics"],
        "train_size": result["train_size"],
        "test_size": result["test_size"],
    }


# ---------------------------------------------------------------------------
# CSV loader (international history)
# ---------------------------------------------------------------------------


def load_international_csv() -> pd.DataFrame:
    candidates = [
        ROOT / "data" / "raw" / "matchs_entrainement.csv",
        ROOT.parent / "pronos-foot-ia-main" / "data" / "matchs_entrainement.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("No matchs_entrainement.csv found")
    df = pd.read_csv(path)
    df = df.rename(columns={"date": "match_date", "neutral": "is_neutral", "tournament": "competition"})
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["is_neutral"] = df.get("is_neutral", False).astype(bool)
    df["is_knockout"] = df["competition"].astype(str).str.contains("World Cup|Euro", case=False, na=False)
    df["league"] = "INT"
    df["match_id"] = df.apply(
        lambda r: f"{r['match_date'].date()}|{r['home_team']}|{r['away_team']}|{r['competition']}"[:16],
        axis=1,
    )
    return df


def seed_synthetic_player_logs(matches: pd.DataFrame) -> pd.DataFrame:
    """Generate minimal player logs for Phase 2 tests without FBref."""
    rows = []
    players = ["Striker A", "Striker B", "Mid C"]
    for _, m in matches.iterrows():
        for i, p in enumerate(players):
            team = m["home_team"] if i < 2 else m["away_team"]
            rows.append({
                "log_id": f"{m['match_id']}_{p}"[:16],
                "match_id": m["match_id"],
                "match_date": m["match_date"],
                "player_name": p,
                "team": team,
                "minutes": 70 + i * 5,
                "goals": 1 if i == 0 and int(m["home_score"]) > 0 else 0,
                "xg": 0.3 + i * 0.1,
                "xa": 0.1,
                "sca": 1.5 + i * 0.2,
                "is_penalty_taker": i == 0,
            })
    return pd.DataFrame(rows)
