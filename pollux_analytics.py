"""PolluxBot analytics — track record, baselines, P&L, live win prob, radar, MVP, ticker, pick'em."""

from __future__ import annotations

import io
import json
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from pollux_config import UI_THEME
from pollux_data import DataStore, fetch_prediction_history
from pollux_models import (
    OUTCOME_LABELS,
    OUTCOME_MAP,
    build_team_feature_matrix,
    elo_implied_1x2_probs,
    poisson_outcome_probs,
    resolve_goal_lambdas,
    score_matrix,
)
from pollux_tournament import FR_BOOK_KEYS, merge_match_probabilities

T = UI_THEME


# ---------------------------------------------------------------------------
# Live win probability (538-style needle)
# ---------------------------------------------------------------------------


def conditional_poisson_probs(
    lam_h: float,
    lam_a: float,
    score_h: int,
    score_a: int,
    *,
    max_goals: int = 8,
) -> tuple[float, float, float]:
    """1X2 from remaining Poisson goals added to current score."""
    matrix = score_matrix(max(lam_h, 0.05), max(lam_a, 0.05), max_goals)
    h = d = a = 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            fh, fa = score_h + i, score_a + j
            p = matrix[i, j]
            if fh > fa:
                h += p
            elif fh == fa:
                d += p
            else:
                a += p
    s = h + d + a
    if s <= 0:
        return 1 / 3, 1 / 3, 1 / 3
    return h / s, d / s, a / s


def live_win_probability(
    lam_h: float,
    lam_a: float,
    score_h: int,
    score_a: int,
    minute: int,
    *,
    total_minutes: int = 90,
) -> tuple[float, float, float]:
    remaining = max(0.0, (total_minutes - minute) / total_minutes)
    return conditional_poisson_probs(
        lam_h * remaining,
        lam_a * remaining,
        score_h,
        score_a,
    )


def _parse_event_minute(minute_str: str) -> int | None:
    if minute_str is None or (isinstance(minute_str, float) and pd.isna(minute_str)):
        return None
    s = str(minute_str).strip().replace("'", "")
    m = re.match(r"(\d+)", s)
    return int(m.group(1)) if m else None


def build_live_probability_series(
    match_id: str,
    lam_h: float,
    lam_a: float,
    events_df: pd.DataFrame | None,
    *,
    final_home: int | None = None,
    final_away: int | None = None,
    step: int = 5,
) -> pd.DataFrame:
    """Minute-by-minute win prob; goal markers from events."""
    ticks: list[dict[str, Any]] = []
    score_h = score_a = 0
    goal_mins: list[int] = []

    if events_df is not None and not events_df.empty:
        goals = events_df[
            events_df["event_type"].astype(str).str.contains("goal", case=False, na=False)
        ].copy()
        goals["_min"] = goals["minute"].map(_parse_event_minute)
        goals = goals.dropna(subset=["_min"]).sort_values("_min")
        goal_events = goals.to_dict("records")
    else:
        goal_events = []

    gi = 0
    for minute in range(0, 91, step):
        while gi < len(goal_events) and goal_events[gi]["_min"] <= minute:
            g = goal_events[gi]
            from pollux_markets import _normalize_team
            # home/away inferred from team name vs match — caller can refine
            goal_mins.append(int(g["_min"]))
            gi += 1
        ph, pd_, pa = live_win_probability(lam_h, lam_a, score_h, score_a, minute)
        ticks.append({
            "match_id": match_id,
            "minute": minute,
            "score_home": score_h,
            "score_away": score_a,
            "prob_home": ph,
            "prob_draw": pd_,
            "prob_away": pa,
        })

    if final_home is not None and final_away is not None and ticks:
        ticks[-1]["score_home"] = final_home
        ticks[-1]["score_away"] = final_away
        ph, pd_, pa = live_win_probability(lam_h, lam_a, final_home, final_away, 90)
        ticks[-1].update({"prob_home": ph, "prob_draw": pd_, "prob_away": pa})

    return pd.DataFrame(ticks)


def build_live_probability_from_match(
    match_id: str,
    home_team: str,
    away_team: str,
    lam_h: float,
    lam_a: float,
    events_df: pd.DataFrame,
    *,
    final_home: int,
    final_away: int,
) -> pd.DataFrame:
    """Replay with correct home/away goal attribution."""
    from pollux_markets import _normalize_team

    nh, na = _normalize_team(home_team), _normalize_team(away_team)
    ticks: list[dict[str, Any]] = []
    score_h = score_a = 0
    goal_mins: list[dict[str, Any]] = []

    goals = events_df[
        events_df["event_type"].astype(str).str.contains("goal", case=False, na=False)
    ].copy()
    goals["_min"] = goals["minute"].map(_parse_event_minute)
    goals = goals.dropna(subset=["_min"]).sort_values("_min")

    goal_idx = 0
    goal_list = goals.to_dict("records")
    for minute in range(0, 91, 1):
        while goal_idx < len(goal_list) and goal_list[goal_idx]["_min"] <= minute:
            g = goal_list[goal_idx]
            team_n = _normalize_team(str(g.get("team", "")))
            if team_n == nh:
                score_h += 1
            elif team_n == na:
                score_a += 1
            goal_mins.append({"minute": int(g["_min"]), "score": f"{score_h}-{score_a}"})
            goal_idx += 1
        ph, pd_, pa = live_win_probability(lam_h, lam_a, score_h, score_a, minute)
        ticks.append({
            "match_id": match_id,
            "minute": minute,
            "score_home": score_h,
            "score_away": score_a,
            "prob_home": ph,
            "prob_draw": pd_,
            "prob_away": pa,
        })

    if ticks:
        ph, pd_, pa = live_win_probability(lam_h, lam_a, final_home, final_away, 90)
        ticks[-1].update({
            "score_home": final_home,
            "score_away": final_away,
            "prob_home": ph,
            "prob_draw": pd_,
            "prob_away": pa,
        })
    df = pd.DataFrame(ticks)
    df.attrs["goal_mins"] = goal_mins
    return df


def persist_live_ticks(match_id: str, ticks_df: pd.DataFrame) -> None:
    if ticks_df.empty:
        return
    store = DataStore()
    store.init_schema()
    rows = ticks_df.copy()
    rows["tick_id"] = [f"{match_id}_{r['minute']}" for _, r in rows.iterrows()]
    rows["captured_at"] = datetime.now(timezone.utc)
    with store.connection() as con:
        con.execute("DELETE FROM live_probability_ticks WHERE match_id = ?", [match_id])
        con.register("_ticks", rows[[
            "tick_id", "match_id", "minute", "score_home", "score_away",
            "prob_home", "prob_draw", "prob_away", "captured_at",
        ]])
        con.execute(
            """
            INSERT INTO live_probability_ticks
            SELECT tick_id, match_id, minute, score_home, score_away,
                   prob_home, prob_draw, prob_away, captured_at
            FROM _ticks
            """
        )


def load_live_ticks(match_id: str) -> pd.DataFrame:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        return con.execute(
            """
            SELECT minute, score_home, score_away, prob_home, prob_draw, prob_away
            FROM live_probability_ticks WHERE match_id = ?
            ORDER BY minute
            """,
            [match_id],
        ).df()


# ---------------------------------------------------------------------------
# Track record
# ---------------------------------------------------------------------------


def _outcome_code(hs: int, aws: int) -> str:
    if hs > aws:
        return "H"
    if hs < aws:
        return "A"
    return "D"


def enrich_track_record(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["actual"] = out.apply(
        lambda r: _outcome_code(int(r["home_score"]), int(r["away_score"])),
        axis=1,
    )
    out["hit"] = out["actual"] == out["predicted_outcome"]
    out["quality"] = 1.0 - out["brier_score"].fillna(0.5)
    out["match_label"] = out.apply(
        lambda r: f"{r.get('home_team', '?')} vs {r.get('away_team', '?')}",
        axis=1,
    )
    out["score_label"] = out.apply(
        lambda r: f"{int(r['home_score'])}-{int(r['away_score'])}",
        axis=1,
    )
    out["predicted_pick"] = out.apply(
        lambda r: (
            str(r.get("home_team", "?"))
            if str(r.get("predicted_outcome")) == "H"
            else (
                "Nul"
                if str(r.get("predicted_outcome")) == "D"
                else str(r.get("away_team", "?"))
            )
        ),
        axis=1,
    )
    return out


def get_track_record(
    limit: int = 5,
    *,
    best: bool = True,
    worst: bool = False,
) -> pd.DataFrame:
    hist = fetch_prediction_history(500)
    if hist.empty:
        return hist
    scored = hist[hist["home_score"].notna() & hist["brier_score"].notna()].copy()
    if scored.empty:
        return scored
    scored = scored[
        ~scored["home_team"].astype(str).str.contains("Beta FC|Alpha FC|DEMO", case=False, na=False)
        & ~scored["away_team"].astype(str).str.contains("Beta FC|Alpha FC|DEMO", case=False, na=False)
    ]
    if "competition" in scored.columns:
        scored = scored[scored["competition"].astype(str).str.contains("World Cup", case=False, na=False)]
    scored = enrich_track_record(scored)
    if worst:
        return scored.sort_values("brier_score", ascending=False).head(limit)
    if best:
        return scored.sort_values("quality", ascending=False).head(limit)
    return scored.sort_values("match_date", ascending=False).head(limit)


def get_market_edge_at_prediction(match_id: str) -> float | None:
    """Max absolute edge vs opening consensus if odds archived."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        pred = con.execute(
            "SELECT prob_home, prob_draw, prob_away FROM predictions WHERE match_id = ? ORDER BY predicted_at DESC LIMIT 1",
            [match_id],
        ).fetchone()
        odds = con.execute(
            """
            SELECT odds_home, odds_draw, odds_away FROM odds_snapshots
            WHERE match_id = ? AND market_type = '1x2' AND is_opening = TRUE
            ORDER BY captured_at DESC LIMIT 2
            """,
            [match_id],
        ).df()
    if not pred or odds.empty:
        return None
    raw = odds[["odds_home", "odds_draw", "odds_away"]].mean()
    imp = 1.0 / raw.clip(lower=1.01)
    cons = imp / imp.sum()
    model = np.array([pred[0], pred[1], pred[2]])
    edges = model - cons.values
    return float(np.max(np.abs(edges)))


# ---------------------------------------------------------------------------
# Baseline benchmarks
# ---------------------------------------------------------------------------


def _rps(y_true: int, probs: np.ndarray) -> float:
    cum_pred = np.cumsum(probs)
    cum_true = np.cumsum([1 if i == y_true else 0 for i in range(3)])
    return float(np.mean((cum_pred - cum_true) ** 2))


def compute_baseline_benchmarks(limit: int = 200) -> pd.DataFrame:
    hist = fetch_prediction_history(limit)
    if hist.empty:
        return pd.DataFrame()
    scored = hist[hist["home_score"].notna()].copy()
    if scored.empty:
        return pd.DataFrame()

    rows = []
    y_true_all = []
    pollux_probs = []
    elo_probs = []
    draw_probs = []
    market_probs = []

    store = DataStore()
    for _, r in scored.iterrows():
        mid = str(r["match_id"])
        actual = _outcome_code(int(r["home_score"]), int(r["away_score"]))
        y = OUTCOME_MAP[actual]
        y_true_all.append(y)

        p_pollux = np.array([r["prob_home"], r["prob_draw"], r["prob_away"]])
        pollux_probs.append(p_pollux / p_pollux.sum())

        merged = merge_match_probabilities({}, match_id=mid)
        elo_p = merged.pollux_layers.get("elo", merged.sources_used.get("elo", {}))
        if elo_p:
            elo_vec = np.array([elo_p.get("home", 1/3), elo_p.get("draw", 1/3), elo_p.get("away", 1/3)])
        else:
            elo_vec = np.array([1/3, 1/3, 1/3])
        elo_probs.append(elo_vec / elo_vec.sum())
        draw_probs.append(np.array([0.0, 1.0, 0.0]))

        with store.connection() as con:
            snaps = con.execute(
                """
                SELECT provider, odds_home, odds_draw, odds_away FROM odds_snapshots
                WHERE match_id = ? AND market_type = '1x2'
                ORDER BY captured_at ASC LIMIT 4
                """,
                [mid],
            ).df()
        if not snaps.empty:
            fr = snaps[snaps["provider"].isin(FR_BOOK_KEYS)]
            use = fr if not fr.empty else snaps
            raw = use[["odds_home", "odds_draw", "odds_away"]].mean()
            imp = 1.0 / raw.clip(lower=1.01)
            mkt = imp / imp.sum()
        else:
            mkt = np.array([1/3, 1/3, 1/3])
        market_probs.append(mkt)

    y_arr = np.array(y_true_all)
    models = {
        "PolluxBot": np.array(pollux_probs),
        "Favori Elo": np.array(elo_probs),
        "Toujours nul": np.array(draw_probs),
        "Marché seul": np.array(market_probs),
    }

    for name, probs in models.items():
        hits = sum(1 for i, y in enumerate(y_arr) if OUTCOME_LABELS[int(probs[i].argmax())] == OUTCOME_LABELS[y])
        acc = hits / len(y_arr) if y_arr.size else 0
        briers = [
            brier_score_loss([1 if j == y else 0 for j in range(3)], probs[i])
            for i, y in enumerate(y_arr)
        ]
        rps_vals = [_rps(y, probs[i]) for i, y in enumerate(y_arr)]
        try:
            ll = log_loss(y_arr, probs, labels=[0, 1, 2])
        except Exception:
            ll = float("nan")
        rows.append({
            "model": name,
            "accuracy": acc,
            "brier": float(np.mean(briers)),
            "log_loss": float(ll),
            "rps": float(np.mean(rps_vals)),
            "n": len(y_arr),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Kelly P&L simulation
# ---------------------------------------------------------------------------


def simulate_kelly_pnl(
  *,
    edge_threshold: float = 0.05,
    kelly_fraction: float = 0.25,
    max_stake_pct: float = 0.05,
    initial_bankroll: float = 1000.0,
    limit: int = 300,
) -> dict[str, Any]:
    hist = fetch_prediction_history(limit)
    if hist.empty:
        return {"bankroll_curve": [], "roi": 0, "n_bets": 0, "win_rate": 0, "sharpe": 0}

    bankroll = initial_bankroll
    curve = [{"date": "start", "bankroll": bankroll}]
    returns: list[float] = []
    wins = 0
    n_bets = 0

    scored = hist[hist["home_score"].notna()].sort_values("match_date")
    store = DataStore()

    for _, r in scored.iterrows():
        mid = str(r["match_id"])
        actual = _outcome_code(int(r["home_score"]), int(r["away_score"]))
        model = {"H": r["prob_home"], "D": r["prob_draw"], "A": r["prob_away"]}

        with store.connection() as con:
            snap = con.execute(
                """
                SELECT odds_home, odds_draw, odds_away FROM odds_snapshots
                WHERE match_id = ? AND market_type = '1x2' AND is_opening = TRUE
                LIMIT 1
                """,
                [mid],
            ).fetchone()
        if not snap:
            continue

        odds_map = {"H": snap[0], "D": snap[1], "A": snap[2]}
        raw = np.array([snap[0], snap[1], snap[2]])
        imp = 1.0 / np.clip(raw, 1.01, None)
        mkt = imp / imp.sum()
        mkt_map = {"H": mkt[0], "D": mkt[1], "A": mkt[2]}

        best_code = max(model, key=model.get)
        edge = model[best_code] - mkt_map[best_code]
        if edge < edge_threshold:
            continue

        o = odds_map[best_code]
        if o <= 1.01:
            continue
        b = o - 1.0
        kelly = max(0.0, (model[best_code] * o - 1) / b) if b > 0 else 0
        stake_pct = min(kelly * kelly_fraction, max_stake_pct)
        stake = bankroll * stake_pct
        if stake < 0.5:
            continue

        n_bets += 1
        won = best_code == actual
        if won:
            profit = stake * (o - 1)
            wins += 1
        else:
            profit = -stake
        prev = bankroll
        bankroll += profit
        if prev > 0:
            returns.append(profit / prev)
        curve.append({
            "date": str(r.get("match_date", ""))[:10],
            "bankroll": round(bankroll, 2),
            "match": f"{r.get('home_team', '')} vs {r.get('away_team', '')}",
        })

    roi = (bankroll - initial_bankroll) / initial_bankroll if initial_bankroll else 0
    win_rate = wins / n_bets if n_bets else 0
    sharpe = 0.0
    if len(returns) > 1 and np.std(returns) > 1e-9:
        sharpe = float(np.mean(returns) / np.std(returns) * math.sqrt(len(returns)))

    return {
        "bankroll_curve": curve,
        "roi": roi,
        "n_bets": n_bets,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "final_bankroll": bankroll,
        "initial_bankroll": initial_bankroll,
    }


# ---------------------------------------------------------------------------
# Blind replay (anti-leakage)
# ---------------------------------------------------------------------------


def predict_at_kickoff(match_id: str) -> dict[str, Any] | None:
    """Strict pre-kickoff prediction using as_of_date = match_date."""
    from pollux_models import TeamModelBundle, apply_calibration, attach_weather_features, get_match_features, predict_match

    feat = get_match_features(match_id)
    if feat is None:
        return None
    try:
        bundle = TeamModelBundle.load()
    except Exception:
        return None

    as_of = str(feat["match_date"])[:10]
    store = DataStore()
    with store.connection() as con:
        hist = con.execute(
            """
            SELECT match_id, match_date, home_team, away_team, home_score, away_score,
                   is_neutral, is_knockout, competition, referee, home_rest_days, away_rest_days,
                   rest_differential, referee_pen_rate, referee_card_rate
            FROM matches WHERE match_date <= ? ORDER BY match_date ASC
            """,
            [as_of],
        ).df()
    if hist.empty:
        return None
    hist = attach_weather_features(hist)
    fm = build_team_feature_matrix(hist, as_of_date=as_of)
    row_df = fm[fm["match_id"] == match_id]
    if row_df.empty:
        return None
    row = row_df.iloc[0]
    feature_row = pd.Series({c: float(row.get(c, 0.0) or 0.0) for c in bundle.feature_cols})
    pred = predict_match(feature_row, bundle, match_id=match_id, persist=False)

    with store.connection() as con:
        full_pred = con.execute(
            "SELECT prob_home, prob_draw, prob_away FROM predictions WHERE match_id = ? ORDER BY predicted_at DESC LIMIT 1",
            [match_id],
        ).fetchone()

    return {
        "kickoff": {
            "prob_home": pred.prob_home,
            "prob_draw": pred.prob_draw,
            "prob_away": pred.prob_away,
            "predicted_outcome": pred.predicted_outcome,
            "lambda_home": pred.lambda_home,
            "lambda_away": pred.lambda_away,
        },
        "today": {
            "prob_home": float(full_pred[0]) if full_pred else pred.prob_home,
            "prob_draw": float(full_pred[1]) if full_pred else pred.prob_draw,
            "prob_away": float(full_pred[2]) if full_pred else pred.prob_away,
        } if full_pred else None,
        "as_of_date": as_of,
    }


# ---------------------------------------------------------------------------
# Team radar metrics (percentile vs CDM pool — évite saturation à 100%)
# ---------------------------------------------------------------------------

_RADAR_WINDOW = 6
_CARD_RE = re.compile(r"card|yellow|red", re.I)


def _pct_rank(value: float, population: list[float], *, higher_is_better: bool = True) -> float:
    vals = [float(v) for v in population if np.isfinite(v)]
    if not vals:
        return 0.5
    v = float(value)
    if not higher_is_better:
        vals = [-x for x in vals]
        v = -v
    below = sum(1 for x in vals if x < v)
    equal = sum(1 for x in vals if x == v)
    return float(np.clip((below + 0.5 * equal) / len(vals), 0.05, 0.95))


def _team_finished_matches(
    con,
    team: str,
    ref_date: str,
    league: str,
    *,
    limit: int = _RADAR_WINDOW,
) -> pd.DataFrame:
    return con.execute(
        """
        SELECT match_id, match_date, home_team, away_team, home_score, away_score,
               home_rest_days, away_rest_days
        FROM matches
        WHERE match_date <= ? AND league = ?
          AND (home_team = ? OR away_team = ?)
          AND home_score IS NOT NULL AND away_score IS NOT NULL
        ORDER BY match_date DESC
        LIMIT ?
        """,
        [ref_date, league, team, team, limit],
    ).df()


def _player_match_totals(con, team: str, match_ids: list[str]) -> pd.DataFrame:
    if not match_ids:
        return pd.DataFrame(columns=["match_id", "xg", "sca"])
    ph = ",".join("?" * len(match_ids))
    return con.execute(
        f"""
        SELECT match_id,
               COALESCE(SUM(xg), 0) AS xg,
               COALESCE(SUM(sca), 0) AS sca
        FROM player_match_logs
        WHERE team = ? AND match_id IN ({ph})
        GROUP BY match_id
        """,
        [team, *match_ids],
    ).df()


def _team_cards_per_match(con, team: str, match_ids: list[str]) -> dict[str, float]:
    if not match_ids:
        return {}
    ph = ",".join("?" * len(match_ids))
    ev = con.execute(
        f"""
        SELECT match_id, event_type
        FROM match_events
        WHERE team = ? AND match_id IN ({ph})
        """,
        [team, *match_ids],
    ).df()
    if ev.empty:
        return {}
    ev = ev[ev["event_type"].astype(str).str.contains(_CARD_RE, na=False)]
    if ev.empty:
        return {}
    return ev.groupby("match_id").size().astype(float).to_dict()


def _team_raw_radar_stats(con, team: str, ref_date: str, league: str) -> dict[str, float]:
    hist = _team_finished_matches(con, team, ref_date, league)
    if hist.empty:
        return {
            "gf_pg": 1.0, "ga_pg": 1.2, "form_ppg": 1.0,
            "xg_pg": 1.0, "sca_pg": 8.0, "cards_pg": 2.0, "rest_days": 5.0,
        }

    gf, ga, pts, rests = [], [], [], []
    match_ids: list[str] = []
    for _, m in hist.iterrows():
        is_home = str(m["home_team"]) == team
        gf.append(float(m["home_score"] if is_home else m["away_score"]))
        ga.append(float(m["away_score"] if is_home else m["home_score"]))
        if gf[-1] > ga[-1]:
            pts.append(3.0)
        elif gf[-1] == ga[-1]:
            pts.append(1.0)
        else:
            pts.append(0.0)
        rest_val = m["home_rest_days"] if is_home else m["away_rest_days"]
        if pd.notna(rest_val):
            rests.append(float(rest_val))
        match_ids.append(str(m["match_id"]))

    n = max(len(gf), 1)
    pl = _player_match_totals(con, team, match_ids)
    xg_pg = float(pl["xg"].sum() / n) if not pl.empty else float(np.mean(gf))
    sca_pg = float(pl["sca"].sum() / n) if not pl.empty else float(np.mean(gf) * 4.0)

    cards_map = _team_cards_per_match(con, team, match_ids)
    cards_pg = float(np.mean(list(cards_map.values()))) if cards_map else 2.0

    return {
        "gf_pg": float(np.mean(gf)),
        "ga_pg": float(np.mean(ga)),
        "form_ppg": float(np.mean(pts)),
        "xg_pg": xg_pg,
        "sca_pg": sca_pg,
        "cards_pg": cards_pg,
        "rest_days": float(np.mean(rests)) if rests else 5.0,
    }


def _wc_teams_in_league(con, ref_date: str, league: str) -> list[str]:
    df = con.execute(
        """
        SELECT DISTINCT team FROM (
            SELECT home_team AS team FROM matches
            WHERE league = ? AND match_date <= ?
            UNION
            SELECT away_team FROM matches
            WHERE league = ? AND match_date <= ?
        )
        """,
        [league, ref_date, league, ref_date],
    ).df()
    return [str(t) for t in df["team"].tolist()] if not df.empty else []


def _raw_to_radar_axes(raw: dict[str, float], pop: dict[str, list[float]]) -> dict[str, float]:
    attack_src = pop.get("xg_pg") or pop.get("gf_pg", [])
    attack_val = raw["xg_pg"] if raw.get("xg_pg", 0) > 0.05 else raw["gf_pg"]
    return {
        "attack": _pct_rank(attack_val, attack_src, higher_is_better=True),
        "defense": _pct_rank(raw["ga_pg"], pop.get("ga_pg", []), higher_is_better=False),
        "form": _pct_rank(raw["form_ppg"], pop.get("form_ppg", []), higher_is_better=True),
        "discipline": _pct_rank(raw["cards_pg"], pop.get("cards_pg", []), higher_is_better=False),
        "rest": _pct_rank(raw["rest_days"], pop.get("rest_days", []), higher_is_better=True),
        "possession": _pct_rank(raw["sca_pg"], pop.get("sca_pg", []), higher_is_better=True),
    }


def _build_radar_population(ref_date: str, league: str = "INT-World Cup") -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    store = DataStore()
    store.init_schema()
    raw_by_team: dict[str, dict[str, float]] = {}
    with store.connection() as con:
        teams = _wc_teams_in_league(con, ref_date, league)
        for team in teams:
            raw_by_team[team] = _team_raw_radar_stats(con, team, ref_date, league)

    pop: dict[str, list[float]] = {
        k: [raw[k] for raw in raw_by_team.values() if k in raw]
        for k in ("gf_pg", "ga_pg", "form_ppg", "xg_pg", "sca_pg", "cards_pg", "rest_days")
    }
    return raw_by_team, pop


def compute_team_radar_metrics(
    team: str,
    ref_date: str,
    *,
    league: str = "INT-World Cup",
    _pop_cache: tuple[dict[str, dict[str, float]], dict[str, list[float]]] | None = None,
) -> dict[str, float]:
    """Percentiles 0–1 vs le pool CDM (derniers matchs) — comparables entre équipes."""
    if _pop_cache is None:
        _pop_cache = _build_radar_population(ref_date, league)
    raw_by_team, pop = _pop_cache
    raw = raw_by_team.get(team)
    if raw is None:
        store = DataStore()
        store.init_schema()
        with store.connection() as con:
            raw = _team_raw_radar_stats(con, team, ref_date, league)
    return _raw_to_radar_axes(raw, pop)


def compute_match_radar_metrics(
    home: str,
    away: str,
    ref_date: str,
    *,
    league: str = "INT-World Cup",
) -> tuple[dict[str, float], dict[str, float]]:
    pop_cache = _build_radar_population(ref_date, league)
    return (
        compute_team_radar_metrics(home, ref_date, league=league, _pop_cache=pop_cache),
        compute_team_radar_metrics(away, ref_date, league=league, _pop_cache=pop_cache),
    )


def render_radar_svg(
    home_metrics: dict[str, float],
    away_metrics: dict[str, float],
    home_label: str,
    away_label: str,
) -> str:
    axes = ["attack", "defense", "form", "discipline", "rest", "possession"]
    labels = ["Attaque", "Défense", "Forme", "Discipline", "Repos", "Création"]
    n = len(axes)
    w, h = 300, 280
    cx, cy, r = w // 2, h // 2 + 6, 95

    def pt(angle: float, scale: float) -> tuple[float, float]:
        return cx + r * scale * math.cos(angle), cy + r * scale * math.sin(angle)

    def poly(pts: list[tuple[float, float]], color: str, fill_op: float) -> str:
        s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        return (
            f'<polygon points="{s}" fill="{color}" fill-opacity="{fill_op}" '
            f'stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
        )

    rings = ""
    for scale, lbl in ((1.0, "100%"), (0.75, ""), (0.5, "50%"), (0.25, "")):
        pts = [pt(-math.pi / 2 + 2 * math.pi * i / n, scale) for i in range(n)]
        s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        rings += f'<polygon points="{s}" fill="none" stroke="#475569" stroke-width="1" opacity="0.8"/>'
        if lbl:
            lx, ly = pt(-math.pi / 2, scale)
            rings += f'<text x="{lx:.0f}" y="{ly - 6:.0f}" fill="#64748b" font-size="8" text-anchor="middle">{lbl}</text>'

    spokes = ""
    label_svg = ""
    value_svg = ""
    points_h, points_a = [], []

    for i, (ax, lbl) in enumerate(zip(axes, labels)):
        angle = -math.pi / 2 + 2 * math.pi * i / n
        ex, ey = pt(angle, 1.0)
        spokes += f'<line x1="{cx}" y1="{cy}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#334155" stroke-width="1"/>'
        vh = home_metrics.get(ax, 0.5)
        va = away_metrics.get(ax, 0.5)
        hx, hy = pt(angle, vh)
        ax_pt, ay_pt = pt(angle, va)
        points_h.append((hx, hy))
        points_a.append((ax_pt, ay_pt))
        lx, ly = pt(angle, 1.18)
        anchor = "middle"
        if math.cos(angle) > 0.25:
            anchor = "start"
        elif math.cos(angle) < -0.25:
            anchor = "end"
        label_svg += (
            f'<text x="{lx:.0f}" y="{ly:.0f}" fill="#e2e8f0" font-size="11" '
            f'font-weight="600" text-anchor="{anchor}">{lbl}</text>'
        )
        value_svg += (
            f'<text x="{hx:.0f}" y="{hy - 10:.0f}" fill="{T["gold"]}" font-size="9" '
            f'text-anchor="middle" font-weight="700">{vh:.0%}</text>'
        )
        value_svg += (
            f'<text x="{ax_pt:.0f}" y="{ay_pt + 16:.0f}" fill="{T["accent"]}" font-size="9" '
            f'text-anchor="middle" font-weight="700">{va:.0%}</text>'
        )
        value_svg += (
            f'<circle cx="{hx:.0f}" cy="{hy:.0f}" r="4" fill="{T["gold"]}"/>'
            f'<circle cx="{ax_pt:.0f}" cy="{ay_pt:.0f}" r="4" fill="{T["accent"]}"/>'
        )

    legend = (
        f'<rect x="12" y="12" width="200" height="44" rx="4" fill="rgba(15,23,42,0.9)" stroke="#334155"/>'
        f'<circle cx="28" cy="28" r="5" fill="{T["gold"]}"/>'
        f'<text x="40" y="32" fill="#f8fafc" font-size="11" font-weight="600">{home_label[:18]}</text>'
        f'<circle cx="28" cy="46" r="5" fill="{T["accent"]}"/>'
        f'<text x="40" y="50" fill="#f8fafc" font-size="11" font-weight="600">{away_label[:18]}</text>'
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:480px;margin:0 auto;display:block">'
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="rgba(15,23,42,0.4)" rx="8"/>'
        f"{legend}{rings}{spokes}"
        f'{poly(points_a, T["accent"], 0.15)}'
        f'{poly(points_h, T["gold"], 0.2)}'
        f"{label_svg}{value_svg}"
        f"</svg>"
    )


# ---------------------------------------------------------------------------
# MVP prediction
# ---------------------------------------------------------------------------


def pick_predicted_mvp(
    play_probs_df: pd.DataFrame,
    *,
    scorer_bundle=None,
) -> dict[str, Any] | None:
    if play_probs_df is None or play_probs_df.empty:
        return None
    d = play_probs_df.copy()
    d["xg_per90"] = d.get("xg_per90", pd.Series(0, index=d.index)).astype(float)
    d["xa_per90"] = d.get("xa_per90", pd.Series(0, index=d.index)).astype(float)
    d["p_play"] = d.get("p_play", pd.Series(0.5, index=d.index)).astype(float)
    d["influence"] = (
        d["xg_per90"].clip(0, 2) * 0.45
        + d.get("goals_per90", pd.Series(0, index=d.index)).astype(float).clip(0, 1.5) * 0.25
        + d["xa_per90"].clip(0, 1.5) * 0.15
        + d["p_play"].clip(0, 1) * 0.15
    )
    if scorer_bundle is not None:
        try:
            from pollux_models import predict_player_score_prob
            probs = []
            for _, row in d.iterrows():
                try:
                    probs.append(predict_player_score_prob(row, scorer_bundle))
                except Exception:
                    probs.append(0.0)
            d["p_score"] = probs
            d["influence"] = d["influence"] * 0.6 + d["p_score"] * 0.4
        except Exception:
            pass
    best = d.sort_values("influence", ascending=False).iloc[0]
    pname = best.get("player_name") or best.get("Joueur") or best.name
    return {
        "player": str(pname),
        "xg_per90": float(best.get("xg_per90", 0)),
        "xa_per90": float(best.get("xa_per90", 0)),
        "p_play": float(best.get("p_play", 0)),
        "influence": float(best["influence"]),
        "goals_per90": float(best.get("goals_per90", 0)),
    }


# ---------------------------------------------------------------------------
# Pick'em
# ---------------------------------------------------------------------------


def save_pickem_guess(session_id: str, match_id: str, score_home: int, score_away: int) -> None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO pickem_guesses
            (guess_id, session_id, match_id, score_home, score_away, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [f"{session_id}_{match_id}", session_id, match_id, score_home, score_away, datetime.now(timezone.utc)],
        )


def load_pickem_guess(session_id: str, match_id: str) -> tuple[int, int] | None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            "SELECT score_home, score_away FROM pickem_guesses WHERE session_id = ? AND match_id = ?",
            [session_id, match_id],
        ).fetchone()
    return (int(row[0]), int(row[1])) if row else None


def pickem_distance(sh: int, sa: int, actual_h: int, actual_a: int) -> int:
    return abs(sh - actual_h) + abs(sa - actual_a)


# ---------------------------------------------------------------------------
# Ticker items
# ---------------------------------------------------------------------------


def get_ticker_items(matches_df: pd.DataFrame, *, limit: int = 12) -> list[str]:
    items: list[str] = []
    if matches_df is None or matches_df.empty:
        return items

    now = pd.Timestamp.now(tz="UTC")
    upcoming = matches_df[matches_df["home_score"].isna()].copy()
    if "kickoff_ts" in upcoming.columns:
        upcoming = upcoming.sort_values("kickoff_ts").head(4)
        for _, r in upcoming.iterrows():
            ko = r.get("kickoff_ts")
            if pd.notna(ko):
                items.append(f"⏱ {r['home_team']} vs {r['away_team']} — {str(ko)[:16]} UTC")

    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        sharp = con.execute(
            """
            SELECT match_id, provider, captured_at FROM odds_snapshots
            WHERE sharp_money_alert = TRUE
            ORDER BY captured_at DESC LIMIT 3
            """
        ).df()
    for _, s in sharp.iterrows():
        items.append(f"⚡ Sharp money · {s['provider']} · {str(s['match_id'])[:12]}")

    for _, r in matches_df.head(20).iterrows():
        mid = str(r["match_id"])
        try:
            bundle = __import__("pollux_markets", fromlist=["load_market_bundle_from_db"]).load_market_bundle_from_db(mid)
            if not bundle or not bundle.get("consensus"):
                continue
            from pollux_tournament import hda_to_ml_codes, merge_match_probabilities
            from pollux_markets import detect_massive_edges
            m = merge_match_probabilities({}, bundle, match_id=mid)
            stack = hda_to_ml_codes(m.sources_used.get("pollux_stack", {}))
            edges = detect_massive_edges(bundle["consensus"], stack, threshold=0.10)
            for e in edges[:1]:
                items.append(
                    f"📈 EDGE {e['outcome']} · {r['home_team']} vs {r['away_team']} "
                    f"stack {e['stack']:.0%} vs mkt {e['consensus']:.0%}"
                )
        except Exception:
            continue
        if len(items) >= limit:
            break

    return items[:limit]


# ---------------------------------------------------------------------------
# Trading card PNG export
# ---------------------------------------------------------------------------


def generate_match_trading_card_png(
    *,
    home: str,
    away: str,
    prob_home: float,
    prob_draw: float,
    prob_away: float,
    verdict: str,
    edge_pct: float | None = None,
    competition: str = "",
) -> bytes | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None

    w, h = 800, 450
    img = Image.new("RGB", (w, h), "#0b0f19")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 60], fill="#141b2d")
    draw.rectangle([0, 58, w, 62], fill="#f59e0b")
    try:
        font_lg = ImageFont.truetype("arial.ttf", 28)
        font_md = ImageFont.truetype("arial.ttf", 18)
        font_sm = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    draw.text((20, 15), "POLLUXBOT CDM", fill="#f59e0b", font=font_sm)
    draw.text((20, 80), f"{home}  vs  {away}", fill="#e2e8f0", font=font_lg)
    draw.text((20, 125), competition[:60], fill="#94a3b8", font=font_sm)
    draw.text((20, 180), f"Verdict: {verdict}", fill="#fbbf24", font=font_md)
    draw.text((20, 220), f"H {prob_home:.0%}  ·  N {prob_draw:.0%}  ·  A {prob_away:.0%}", fill="#e2e8f0", font=font_md)
    if edge_pct is not None:
        draw.text((20, 260), f"Edge vs marché: {edge_pct:+.1%}", fill="#22c55e" if edge_pct > 0 else "#ef4444", font=font_md)
    draw.text((20, h - 40), "Simulation · PolluxBot CDM — pas un conseil de pari", fill="#64748b", font=font_sm)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
