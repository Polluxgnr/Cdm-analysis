"""PolluxBot CDM — tournament simulation, bracket, merged probabilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from pollux_data import compute_pool_standings

FR_BOOK_KEYS = ("betclic", "winamax")
POLLUX_BOOKS_SPLIT = 0.5


@dataclass
class MergedPrediction:
    prob_home: float
    prob_draw: float
    prob_away: float
    sources_used: dict[str, dict[str, float]]
    weights_applied: dict[str, float]
    reasoning: list[str]
    confidence: float
    pollux_layers: dict[str, dict[str, float]] = field(default_factory=dict)
    books_detail: dict[str, dict[str, float]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def _hda_to_vec(probs: dict[str, float]) -> np.ndarray:
    if "H" in probs:
        return np.array([float(probs["H"]), float(probs["D"]), float(probs["A"])])
    return np.array([float(probs["home"]), float(probs["draw"]), float(probs["away"])])


def _vec_to_hda(vec: np.ndarray) -> dict[str, float]:
    v = vec / max(vec.sum(), 1e-9)
    return {"home": float(v[0]), "draw": float(v[1]), "away": float(v[2])}


def hda_to_ml_codes(probs: dict[str, float]) -> dict[str, float]:
    """Normalize home/draw/away or H/D/A dict to H/D/A codes."""
    if "H" in probs:
        return {"H": float(probs["H"]), "D": float(probs["D"]), "A": float(probs["A"])}
    return {
        "H": float(probs.get("home", 1 / 3)),
        "D": float(probs.get("draw", 1 / 3)),
        "A": float(probs.get("away", 1 / 3)),
    }


def _is_uniform_prior(probs: dict[str, float], tol: float = 1e-5) -> bool:
    vec = _hda_to_vec(probs)
    return bool(np.allclose(vec, 1 / 3, atol=tol))


def _ml_probs_to_hda(ml_probs: dict[str, float]) -> dict[str, float]:
    return _vec_to_hda(_hda_to_vec(ml_probs))


def _average_hda(prob_dicts: list[dict[str, float]]) -> dict[str, float]:
    if not prob_dicts:
        return {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}
    keys = ("home", "draw", "away")
    out = {k: float(np.mean([p[k] for p in prob_dicts])) for k in keys}
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def _extract_fr_books(market_bundle: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    if not market_bundle:
        return {}
    devigged = market_bundle.get("1x2") or {}
    return {k: dict(devigged[k]) for k in FR_BOOK_KEYS if k in devigged}


def _compute_prediction_confidence(
    pollux_layer_detail: dict[str, dict[str, float]],
    books_detail: dict[str, dict[str, float]],
) -> float:
    """Confidence from inter-layer agreement + source coverage (not just input count)."""
    internal_keys = ("elo", "poisson", "classifier")
    layers = [pollux_layer_detail[k] for k in internal_keys if k in pollux_layer_detail]
    if len(layers) >= 2:
        vecs = np.array([_hda_to_vec(layer) for layer in layers])
        spread = float(np.mean(np.std(vecs, axis=0)))
        agreement = float(np.clip(1.0 - spread / 0.12, 0.25, 1.0))
    elif len(layers) == 1:
        agreement = 0.55
    else:
        agreement = 0.35
    coverage = min(len(layers), 3) / 3.0
    internal = 0.65 * agreement + 0.35 * coverage
    if books_detail:
        book_cov = min(len(books_detail), 2) / 2.0
        return float(0.55 * internal + 0.45 * (0.55 + 0.45 * book_cov))
    return float(internal * 0.88)


def merge_match_probabilities(
    ml_probs: dict[str, float],
    market_bundle: dict[str, Any] | None = None,
    *,
    match_id: str | None = None,
) -> MergedPrediction:
    """
    Fusion pro PolluxBot :
    1) Stack interne = moyenne Elo + Poisson (λ) + classifieur XGBoost/GBM
    2) Books FR = moyenne Betclic + Winamax (de-vig)
    3) Score final = 50 % stack Pollux + 50 % books FR (si books dispo)
    """
    layers = None
    pollux_layer_detail: dict[str, dict[str, float]] = {}
    if match_id:
        try:
            from pollux_models import compute_reflection_layers

            layers = compute_reflection_layers(match_id)
        except Exception:
            layers = None

    if layers is not None:
        pollux_layer_detail = {
            "elo": layers.elo,
            "poisson": layers.poisson,
            "classifier": layers.classifier,
        }
        pollux_stack = dict(layers.pollux_stack)
    elif ml_probs and not _is_uniform_prior(ml_probs):
        pollux_stack = _ml_probs_to_hda(ml_probs)
        pollux_layer_detail = {"ml_stored": pollux_stack}
    else:
        pollux_stack = {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}
        pollux_layer_detail = {}

    books_detail = _extract_fr_books(market_bundle)
    books_fr = _average_hda(list(books_detail.values())) if books_detail else None

    sources_used: dict[str, dict[str, float]] = {}
    for name, probs in pollux_layer_detail.items():
        sources_used[name] = probs
    for name, probs in books_detail.items():
        sources_used[name] = probs

    sources_used["pollux_stack"] = pollux_stack
    reasoning: list[str] = []
    weights: dict[str, float] = {}

    if books_fr:
        sources_used["books_fr"] = books_fr
        pollux_vec = _hda_to_vec(pollux_stack)
        books_vec = _hda_to_vec(books_fr)
        final_vec = POLLUX_BOOKS_SPLIT * pollux_vec + POLLUX_BOOKS_SPLIT * books_vec
        final_vec = final_vec / final_vec.sum()
        weights = {"pollux_stack": POLLUX_BOOKS_SPLIT, "books_fr": POLLUX_BOOKS_SPLIT}
        reasoning.append(
            f"Stack Pollux (moyenne Elo + Poisson + ML) {POLLUX_BOOKS_SPLIT:.0%} "
            f"· Books FR (Betclic + Winamax) {POLLUX_BOOKS_SPLIT:.0%}"
        )
        edge_h = final_vec[0] - books_vec[0]
        edge_d = final_vec[1] - books_vec[1]
        edge_a = final_vec[2] - books_vec[2]
        edges = [("domicile", edge_h, 0), ("nul", edge_d, 1), ("extérieur", edge_a, 2)]
        best = max(edges, key=lambda x: abs(x[1]))
        if abs(best[1]) >= 0.02:
            reasoning.append(
                f"Écart vs marché FR sur {best[0]} : "
                f"{'+' if best[1] > 0 else ''}{best[1]:.1%} "
                f"(final {final_vec[best[2]]:.1%} vs books {books_vec[best[2]]:.1%})"
            )
        if layers is not None:
            reasoning.append(
                f"λ Poisson {layers.lambda_home:.2f}–{layers.lambda_away:.2f} · "
                f"3 réflexions internes (Elo formule · Poisson · classifieur)"
            )
        book_names = " + ".join(books_detail)
        reasoning.append(f"Books actifs : {book_names}")
    else:
        final_vec = _hda_to_vec(pollux_stack)
        weights = {"pollux_stack": 1.0}
        reasoning.append("Pas de cotes Betclic/Winamax — 100 % stack Pollux (Elo + Poisson + ML)")
        if layers is not None:
            reasoning.append(
                f"λ {layers.lambda_home:.2f}–{layers.lambda_away:.2f} · "
                "comparaison interne Elo / Poisson / classifieur"
            )

    meta: dict[str, Any] = {}
    if layers is not None:
        meta["lambda_home"] = layers.lambda_home
        meta["lambda_away"] = layers.lambda_away
    if books_fr:
        meta["edge_home"] = float(final_vec[0] - _hda_to_vec(books_fr)[0])
        meta["edge_draw"] = float(final_vec[1] - _hda_to_vec(books_fr)[1])
        meta["edge_away"] = float(final_vec[2] - _hda_to_vec(books_fr)[2])

    sources_used["final"] = _vec_to_hda(final_vec)
    confidence = _compute_prediction_confidence(pollux_layer_detail, books_detail)

    return MergedPrediction(
        prob_home=float(final_vec[0]),
        prob_draw=float(final_vec[1]),
        prob_away=float(final_vec[2]),
        sources_used=sources_used,
        weights_applied=weights,
        reasoning=reasoning,
        confidence=float(confidence),
        pollux_layers=pollux_layer_detail,
        books_detail=books_detail,
        meta=meta,
    )


def formation_skeleton_slots(formation: str, team: str) -> list[dict[str, Any]]:
    """Placeholder XI from formation string (4-3-3 etc.) — compatible pitch renderer."""
    from pollux_data import parse_formation_lines

    lines = parse_formation_lines(formation)
    if not lines:
        lines = [1, 4, 3, 3]
    slots: list[dict[str, Any]] = []
    line_roles = ["GK", "DEF", "MID", "FWD"]
    for line_i, count in enumerate(lines):
        if line_i == 0:
            role_base = "GK"
        elif line_i == 1:
            role_base = "DEF"
        elif line_i >= len(lines) - 1 and len(lines) > 2:
            role_base = "FWD"
        else:
            role_base = "MID"
        for col_i in range(count):
            if line_i == 0:
                pname = f"{team} GK"
                role = "GK"
            else:
                role = role_base
                pname = f"{team} {role}{col_i + 1}"
            slots.append({
                "role": role,
                "player": pname,
                "player_name": pname,
                "ovr": "—",
                "line": line_i,
                "col": col_i,
                "line_size": count,
                "skeleton": True,
            })
    return slots[:11]


def heuristic_group_probs(
    teams: list[str],
    pts_map: dict[str, int],
) -> dict[str, dict[str, float]]:
    """Estimation rapide qualif / 1er — sans Monte Carlo (affichage instantané)."""
    ranked = sorted(teams, key=lambda t: -pts_map.get(t, 0))
    presets = [(0.55, 0.90), (0.28, 0.72), (0.12, 0.38), (0.05, 0.10)]
    out: dict[str, dict[str, float]] = {}
    for i, t in enumerate(ranked):
        p_win, p_qual = presets[min(i, len(presets) - 1)]
        out[t] = {"p_qualify": p_qual, "p_win_group": p_win}
    return out


def build_light_pool_tree(
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    league: str,
) -> list[dict[str, Any]]:
    """Classements + fixtures — instantané (pas de simulation MC)."""
    from datetime import date, timedelta

    pools = sorted({g for g in wc_groups.values() if g and g != "—"})
    as_of = date.today() + timedelta(days=1)
    tree: list[dict[str, Any]] = []

    for pool in pools:
        teams = sorted(t for t, g in wc_groups.items() if g == pool)
        pool_matches = overview[
            overview["home_team"].isin(teams) & overview["away_team"].isin(teams)
        ].sort_values("match_date")
        stand = compute_pool_standings(overview, teams, league, as_of)
        pts_map: dict[str, int] = {t: 0 for t in teams}
        if not stand.empty:
            for r in stand.itertuples(index=False):
                pts_map[str(r.team)] = int(r.points)
        sim = heuristic_group_probs(teams, pts_map)
        team_rows = [
            {
                "team": t,
                "points": pts_map.get(t, 0),
                "p_qualify": sim[t]["p_qualify"],
                "p_win_group": sim[t]["p_win_group"],
            }
            for t in teams
        ]
        team_rows.sort(key=lambda x: (-x["points"], -x["p_qualify"]))

        fixtures: list[dict[str, Any]] = []
        for m in pool_matches.itertuples(index=False):
            mid = str(m.match_id)
            finished = pd.notna(m.home_score) and pd.notna(m.away_score)
            score = f"{int(m.home_score)}-{int(m.away_score)}" if finished else "—"
            fixtures.append({
                "match_id": mid,
                "home": str(m.home_team),
                "away": str(m.away_team),
                "date": str(m.match_date)[:10],
                "score": score,
                "finished": finished,
            })

        n_played = int(pool_matches["home_score"].notna().sum()) if "home_score" in pool_matches.columns else 0
        tree.append({
            "pool": pool,
            "n_played": n_played,
            "n_total": len(pool_matches),
            "teams": team_rows,
            "fixtures": fixtures,
        })
    return tree


def simulate_group_qualification(
    matches: pd.DataFrame,
    teams: list[str],
    prob_lookup: dict[str, MergedPrediction],
    *,
    n_sims: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Monte Carlo group qualification from merged 1X2 probs + played results."""
    rng = np.random.default_rng(seed)
    played = matches.dropna(subset=["home_score", "away_score"])
    pts: dict[str, int] = {t: 0 for t in teams}
    gd: dict[str, int] = {t: 0 for t in teams}
    gf: dict[str, int] = {t: 0 for t in teams}
    played_count: dict[str, int] = {t: 0 for t in teams}

    for row in played.itertuples(index=False):
        h, a = str(row.home_team), str(row.away_team)
        if h not in teams or a not in teams:
            continue
        hs, aws = int(row.home_score), int(row.away_score)
        played_count[h] += 1
        played_count[a] += 1
        gf[h] += hs
        gf[a] += aws
        gd[h] += hs - aws
        gd[a] += aws - hs
        if hs > aws:
            pts[h] += 3
        elif hs == aws:
            pts[h] += 1
            pts[a] += 1
        else:
            pts[a] += 3

    remaining = matches[matches["home_score"].isna() | matches["away_score"].isna()]
    qual_counts = {t: 0 for t in teams}
    top2_counts = {t: 0 for t in teams}
    first_counts = {t: 0 for t in teams}

    for _ in range(n_sims):
        sim_pts = dict(pts)
        sim_gd = dict(gd)
        sim_gf = dict(gf)
        for row in remaining.itertuples(index=False):
            mid = str(row.match_id)
            mp = prob_lookup.get(mid)
            if mp is None:
                continue
            p = np.array([mp.prob_home, mp.prob_draw, mp.prob_away])
            p = p / p.sum()
            outcome = rng.choice(3, p=p)
            h, a = str(row.home_team), str(row.away_team)
            if h not in teams or a not in teams:
                continue
            if outcome == 0:
                sim_pts[h] = sim_pts.get(h, 0) + 3
                sim_gd[h] = sim_gd.get(h, 0) + 1
                sim_gd[a] = sim_gd.get(a, 0) - 1
                sim_gf[h] = sim_gf.get(h, 0) + 1
            elif outcome == 1:
                sim_pts[h] = sim_pts.get(h, 0) + 1
                sim_pts[a] = sim_pts.get(a, 0) + 1
            else:
                sim_pts[a] = sim_pts.get(a, 0) + 3
                sim_gd[a] = sim_gd.get(a, 0) + 1
                sim_gd[h] = sim_gd.get(h, 0) - 1
                sim_gf[a] = sim_gf.get(a, 0) + 1
        ranked = sorted(
            teams,
            key=lambda t: (sim_pts.get(t, 0), sim_gd.get(t, 0), sim_gf.get(t, 0)),
            reverse=True,
        )
        if ranked:
            for t in ranked[:2]:
                qual_counts[t] += 1
            first_counts[ranked[0]] += 1
            for t in ranked[:2]:
                top2_counts[t] += 1

    return {
        t: {
            "p_qualify": qual_counts[t] / n_sims,
            "p_top2": top2_counts[t] / n_sims,
            "p_win_group": first_counts[t] / n_sims,
            "played": played_count.get(t, 0),
        }
        for t in teams
    }


def tournament_simulation_seed(overview: pd.DataFrame) -> int:
    """Seed stable tant que les scores réels ne changent pas."""
    played = overview.dropna(subset=["home_score", "away_score"]).sort_values("match_id")
    parts = [
        f"{r.match_id}:{int(r.home_score)}-{int(r.away_score)}"
        for r in played.itertuples(index=False)
    ]
    sig = "|".join(parts) or "no_results"
    return int(hashlib.sha256(sig.encode()).hexdigest()[:8], 16)


def estimate_tournament_winner(
    qual_probs: dict[str, float],
    strength: dict[str, float],
    *,
    elo_map: dict[str, float] | None = None,
    n_sims: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Probabilités titre — déterministe (qualif × force × Elo), stable entre rechargements."""
    del n_sims, seed  # rétrocompat — plus de Monte Carlo aléatoire ici
    teams = list(qual_probs.keys())
    if not teams:
        return {}
    elo_map = elo_map or {}
    scores: dict[str, float] = {}
    for t in teams:
        q = max(float(qual_probs.get(t, 0.01)), 1e-4)
        s = max(float(strength.get(t, 0.35)), 0.05)
        e = max(float(elo_map.get(t, 1500.0)), 1200.0) / 1500.0
        scores[t] = (q ** 0.72) * (s ** 0.88) * (e ** 1.15)
    total = sum(scores.values()) or 1.0
    return {t: scores[t] / total for t in teams}


def strength_from_matches(matches_df: pd.DataFrame) -> dict[str, float]:
    """Force relative par équipe (points par match joué dans le périmètre)."""
    teams = set(matches_df["home_team"].astype(str)).union(matches_df["away_team"].astype(str))
    strength: dict[str, float] = {}
    for team in teams:
        pts = 0.0
        played = 0
        for row in matches_df.itertuples(index=False):
            if pd.isna(row.home_score) or pd.isna(row.away_score):
                continue
            hs, aws = int(row.home_score), int(row.away_score)
            if str(row.home_team) == team:
                played += 1
                if hs > aws:
                    pts += 3
                elif hs == aws:
                    pts += 1
            elif str(row.away_team) == team:
                played += 1
                if aws > hs:
                    pts += 3
                elif hs == aws:
                    pts += 1
        strength[team] = max(0.35, pts / max(played, 1) / 3.0)
    return strength


def build_pool_tree(
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    league: str,
    prob_lookup: dict[str, MergedPrediction],
    *,
    n_sims: int = 1500,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Arbre groupes CDM : classement, simulations qualification, fixtures fusionnées."""
    from datetime import date, timedelta

    if seed is None:
        seed = tournament_simulation_seed(overview)
    pools = sorted({g for g in wc_groups.values() if g and g != "—"})
    as_of = date.today() + timedelta(days=1)
    tree: list[dict[str, Any]] = []

    for pool in pools:
        teams = sorted(t for t, g in wc_groups.items() if g == pool)
        pool_matches = overview[
            overview["home_team"].isin(teams) & overview["away_team"].isin(teams)
        ].sort_values("match_date")
        pool_seed = (seed + abs(hash(pool)) % (2**31)) % (2**31)
        sim = simulate_group_qualification(
            pool_matches, teams, prob_lookup, n_sims=n_sims, seed=pool_seed
        )
        stand = compute_pool_standings(overview, teams, league, as_of)
        pts_map: dict[str, int] = {}
        if not stand.empty:
            for r in stand.itertuples(index=False):
                pts_map[str(r.team)] = int(r.points)

        team_rows = [
            {
                "team": t,
                "points": pts_map.get(t, 0),
                "p_qualify": sim[t]["p_qualify"],
                "p_win_group": sim[t]["p_win_group"],
            }
            for t in teams
        ]
        team_rows.sort(key=lambda x: (-x["points"], -x["p_qualify"]))

        fixtures: list[dict[str, Any]] = []
        for m in pool_matches.itertuples(index=False):
            mid = str(m.match_id)
            finished = pd.notna(m.home_score) and pd.notna(m.away_score)
            score = f"{int(m.home_score)}-{int(m.away_score)}" if finished else "—"
            fixtures.append({
                "match_id": mid,
                "home": str(m.home_team),
                "away": str(m.away_team),
                "date": str(m.match_date)[:10],
                "score": score,
                "finished": finished,
                "merged": prob_lookup.get(mid),
            })

        n_played = int(pool_matches["home_score"].notna().sum()) if "home_score" in pool_matches.columns else 0
        tree.append({
            "pool": pool,
            "n_played": n_played,
            "n_total": len(pool_matches),
            "teams": team_rows,
            "fixtures": fixtures,
        })
    return tree


def build_prob_lookup(
    matches_df: pd.DataFrame,
    *,
    market_by_match: dict[str, dict[str, Any]] | None = None,
    predict_fn: Callable[..., Any] | None = None,
) -> dict[str, MergedPrediction]:
    """Build merged prob lookup for all matches in frame."""
    markets = market_by_match or {}
    lookup: dict[str, MergedPrediction] = {}
    for m in matches_df.itertuples(index=False):
        mid = str(m.match_id)
        if predict_fn is not None:
            try:
                predict_fn(str(m.home_team), str(m.away_team), match_id=mid, persist=True)
            except Exception:
                pass
        lookup[mid] = merge_match_probabilities({}, markets.get(mid), match_id=mid)
    return lookup


def load_markets_from_snapshots(match_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Latest 1X2 devigged odds per match from DuckDB snapshots."""
    if not match_ids:
        return {}
    from pollux_markets import devig_1x2, _normalize_book_label
    from pollux_data import DataStore

    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        df = con.execute(
            """
            SELECT match_id, provider, odds_home, odds_draw, odds_away, captured_at
            FROM odds_snapshots
            WHERE market_type = '1x2' AND match_id IN (SELECT UNNEST(?))
            ORDER BY match_id, captured_at
            """,
            [match_ids],
        ).df()
    markets: dict[str, dict[str, Any]] = {}
    for mid in match_ids:
        sub = df[df["match_id"].astype(str) == str(mid)]
        if sub.empty:
            continue
        devigged: dict[str, dict[str, float]] = {}
        for provider, grp in sub.groupby("provider"):
            latest = grp.iloc[-1]
            if pd.notna(latest["odds_home"]) and pd.notna(latest["odds_draw"]) and pd.notna(latest["odds_away"]):
                label = _normalize_book_label(str(provider)) or str(provider)
                devigged[label] = devig_1x2(
                    (float(latest["odds_home"]), float(latest["odds_draw"]), float(latest["odds_away"])),
                )
        if devigged:
            fr_books = [devigged[k] for k in FR_BOOK_KEYS if k in devigged]
            consensus = _average_hda(fr_books) if fr_books else _average_hda(list(devigged.values()))
            markets[str(mid)] = {"1x2": devigged, "consensus": consensus}
    return markets


def prob_lookup_version(matches_df: pd.DataFrame) -> str:
    """Cache-bust key from match ids + scores + prediction row count."""
    from pollux_data import DataStore

    mdf = matches_df.sort_values("match_id")
    score_sig = "|".join(
        f"{getattr(r, 'match_id')}:{getattr(r, 'home_score')}:{getattr(r, 'away_score')}"
        for r in mdf.itertuples(index=False)
    )
    with DataStore().connection() as con:
        n_pred = int(con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
        n_snap = int(con.execute("SELECT COUNT(*) FROM odds_snapshots WHERE market_type='1x2'").fetchone()[0])
    raw = f"{len(mdf)}|{score_sig}|{n_pred}|{n_snap}|v3_stack5050"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ── CDM 2026 bracket (12 groupes → 32) ───────────────────────────────────────

QUAL_DISPLAY_THRESHOLD = 0.05

WC2026_WEST_POOLS = frozenset({"A", "B", "C", "D", "E", "F"})
WC2026_EAST_POOLS = frozenset({"G", "H", "I", "J", "K", "L"})

WC2026_R32_WEST: list[tuple[str, str, str]] = [
    ("W01", "2A", "2B"),
    ("W02", "1E", "3e"),
    ("W03", "1F", "2C"),
    ("W04", "1C", "2F"),
    ("W05", "1B", "3e"),
    ("W06", "2E", "2G"),
]
WC2026_R32_EAST: list[tuple[str, str, str]] = [
    ("E01", "1D", "3e"),
    ("E02", "1G", "3e"),
    ("E03", "2H", "2J"),
    ("E04", "1I", "2K"),
    ("E05", "1J", "2I"),
    ("E06", "1K", "2L"),
]


def _pool_sim_base(
    matches: pd.DataFrame,
    teams: list[str],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], pd.DataFrame]:
    """Points / diff / buts depuis les matchs déjà joués + fixtures restantes."""
    played = matches.dropna(subset=["home_score", "away_score"])
    pts: dict[str, int] = {t: 0 for t in teams}
    gd: dict[str, int] = {t: 0 for t in teams}
    gf: dict[str, int] = {t: 0 for t in teams}
    for row in played.itertuples(index=False):
        h, a = str(row.home_team), str(row.away_team)
        if h not in teams or a not in teams:
            continue
        hs, aws = int(row.home_score), int(row.away_score)
        gf[h] += hs
        gf[a] += aws
        gd[h] += hs - aws
        gd[a] += aws - hs
        if hs > aws:
            pts[h] += 3
        elif hs == aws:
            pts[h] += 1
            pts[a] += 1
        else:
            pts[a] += 3
    remaining = matches[matches["home_score"].isna() | matches["away_score"].isna()]
    return pts, gd, gf, remaining


def _apply_sim_outcome(
    outcome: int,
    h: str,
    a: str,
    sim_pts: dict[str, int],
    sim_gd: dict[str, int],
    sim_gf: dict[str, int],
) -> None:
    if outcome == 0:
        sim_pts[h] = sim_pts.get(h, 0) + 3
        sim_gd[h] = sim_gd.get(h, 0) + 1
        sim_gd[a] = sim_gd.get(a, 0) - 1
        sim_gf[h] = sim_gf.get(h, 0) + 1
    elif outcome == 1:
        sim_pts[h] = sim_pts.get(h, 0) + 1
        sim_pts[a] = sim_pts.get(a, 0) + 1
    else:
        sim_pts[a] = sim_pts.get(a, 0) + 3
        sim_gd[a] = sim_gd.get(a, 0) + 1
        sim_gd[h] = sim_gd.get(h, 0) - 1
        sim_gf[a] = sim_gf.get(a, 0) + 1


def _rank_pool(
    teams: list[str],
    sim_pts: dict[str, int],
    sim_gd: dict[str, int],
    sim_gf: dict[str, int],
) -> list[str]:
    return sorted(
        teams,
        key=lambda t: (sim_pts.get(t, 0), sim_gd.get(t, 0), sim_gf.get(t, 0)),
        reverse=True,
    )


def simulate_wc_group_stage(
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    prob_lookup: dict[str, MergedPrediction],
    *,
    n_sims: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Monte Carlo joint sur les 12 poules — assigne 1er/2e/3e qualifié par slot.
    Retourne slot_probs (code → {équipe: prob}), qual_probs, third_qual_probs.
    """
    pools = sorted({g for g in wc_groups.values() if g and g != "—"})
    pool_teams: dict[str, list[str]] = {
        p: sorted(t for t, g in wc_groups.items() if g == p) for p in pools
    }
    pool_matches: dict[str, pd.DataFrame] = {}
    pool_bases: dict[str, tuple] = {}
    for pool in pools:
        teams = pool_teams[pool]
        pm = overview[
            overview["home_team"].isin(teams) & overview["away_team"].isin(teams)
        ].sort_values("match_date")
        pool_matches[pool] = pm
        pool_bases[pool] = _pool_sim_base(pm, teams)

    rng = np.random.default_rng(seed)
    slot_counts: dict[str, dict[str, int]] = {}
    qual_counts: dict[str, int] = {}
    third_qual_counts: dict[str, int] = {}

    def _bump_slot(code: str, team: str) -> None:
        slot_counts.setdefault(code, {})
        slot_counts[code][team] = slot_counts[code].get(team, 0) + 1

    for _ in range(n_sims):
        sim_qual: set[str] = set()
        thirds_this_sim: list[tuple[str, str, int, int, int]] = []

        for pool in pools:
            teams = pool_teams[pool]
            base_pts, base_gd, base_gf, remaining = pool_bases[pool]
            sim_pts = dict(base_pts)
            sim_gd = dict(base_gd)
            sim_gf = dict(base_gf)
            for row in remaining.itertuples(index=False):
                mid = str(row.match_id)
                mp = prob_lookup.get(mid)
                if mp is None:
                    continue
                p = np.array([mp.prob_home, mp.prob_draw, mp.prob_away])
                p = p / max(p.sum(), 1e-9)
                outcome = int(rng.choice(3, p=p))
                h, a = str(row.home_team), str(row.away_team)
                if h not in teams or a not in teams:
                    continue
                _apply_sim_outcome(outcome, h, a, sim_pts, sim_gd, sim_gf)

            ranked = _rank_pool(teams, sim_pts, sim_gd, sim_gf)
            if ranked:
                _bump_slot(f"1{pool}", ranked[0])
                sim_qual.add(ranked[0])
                qual_counts[ranked[0]] = qual_counts.get(ranked[0], 0) + 1
            if len(ranked) > 1:
                _bump_slot(f"2{pool}", ranked[1])
                sim_qual.add(ranked[1])
                qual_counts[ranked[1]] = qual_counts.get(ranked[1], 0) + 1
            if len(ranked) > 2:
                t3 = ranked[2]
                thirds_this_sim.append((
                    pool,
                    t3,
                    sim_pts.get(t3, 0),
                    sim_gd.get(t3, 0),
                    sim_gf.get(t3, 0),
                ))

        top8_thirds = sorted(thirds_this_sim, key=lambda x: (x[2], x[3], x[4]), reverse=True)[:8]
        for pool, team, _, _, _ in top8_thirds:
            _bump_slot(f"3{pool}", team)
            sim_qual.add(team)
            qual_counts[team] = qual_counts.get(team, 0) + 1
            third_qual_counts[team] = third_qual_counts.get(team, 0) + 1

    slot_probs = {
        code: {t: c / n_sims for t, c in teams.items()}
        for code, teams in slot_counts.items()
    }
    all_teams = list(wc_groups.keys())
    qual_probs = {t: qual_counts.get(t, 0) / n_sims for t in all_teams}
    third_qual_probs = {t: third_qual_counts.get(t, 0) / n_sims for t in all_teams}

    return {
        "slot_probs": slot_probs,
        "qual_probs": qual_probs,
        "third_qual_probs": third_qual_probs,
        "n_sims": n_sims,
        "seed": seed,
    }


def _ko_win_prob(team_a: str, team_b: str, strength: dict[str, float]) -> float:
    sa = max(float(strength.get(team_a, 0.35)), 0.05)
    sb = max(float(strength.get(team_b, 0.35)), 0.05)
    return sa / (sa + sb)


def _best_slot_candidate(
    code: str,
    slot_probs: dict[str, dict[str, float]],
    qual_probs: dict[str, float],
    wc_groups: dict[str, str],
    *,
    side_pools: frozenset[str],
    threshold: float,
) -> tuple[str | None, float, list[tuple[str, float]], bool]:
    """Résout un code de slot (1A, 2B, 3e) → équipe affichable + candidats."""
    if code == "3e":
        cands: list[tuple[str, float]] = []
        for team, qp in qual_probs.items():
            pool = wc_groups.get(team, "")
            if pool not in side_pools:
                continue
            sp = slot_probs.get(f"3{pool}", {}).get(team, 0.0)
            combined = max(sp, qp * 0.25)
            if sp >= threshold or (sp > 0 and qp >= threshold):
                cands.append((team, sp))
        cands.sort(key=lambda x: -x[1])
        if not cands:
            return None, 0.0, [], True
        best_t, best_p = cands[0]
        pending = best_p < threshold
        return best_t if not pending else None, best_p, cands[:4], pending

    cands = [
        (t, p) for t, p in slot_probs.get(code, {}).items() if p >= threshold
    ]
    cands.sort(key=lambda x: -x[1])
    if not cands:
        all_c = sorted(slot_probs.get(code, {}).items(), key=lambda x: -x[1])
        if all_c and all_c[0][1] > 0:
            return None, all_c[0][1], all_c[:4], True
        return None, 0.0, [], True
    return cands[0][0], cands[0][1], cands[:4], False


def _build_r32_matchups(
    templates: list[tuple[str, str, str]],
    side: str,
    side_pools: frozenset[str],
    slot_probs: dict[str, dict[str, float]],
    qual_probs: dict[str, float],
    wc_groups: dict[str, str],
    strength: dict[str, float],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    matchups: list[dict[str, Any]] = []
    for mid, code_a, code_b in templates:
        ta, pa, ca, pend_a = _best_slot_candidate(
            code_a, slot_probs, qual_probs, wc_groups,
            side_pools=side_pools, threshold=threshold,
        )
        tb, pb, cb, pend_b = _best_slot_candidate(
            code_b, slot_probs, qual_probs, wc_groups,
            side_pools=side_pools, threshold=threshold,
        )
        visible = (
            pa >= threshold or pb >= threshold
            or any(p >= threshold for _, p in ca)
            or any(p >= threshold for _, p in cb)
        )
        prob_a_wins = prob_b_wins = None
        if ta and tb:
            prob_a_wins = _ko_win_prob(ta, tb, strength)
            prob_b_wins = 1.0 - prob_a_wins
        label_a = ta or ("Simulation en cours…" if pend_a else "Qualification en attente")
        label_b = tb or ("Simulation en cours…" if pend_b else "Qualification en attente")
        matchups.append({
            "id": mid,
            "side": side,
            "code_a": code_a,
            "code_b": code_b,
            "team_a": ta,
            "team_b": tb,
            "label_a": label_a,
            "label_b": label_b,
            "prob_a": pa,
            "prob_b": pb,
            "prob_a_wins": prob_a_wins,
            "prob_b_wins": prob_b_wins,
            "candidates_a": ca,
            "candidates_b": cb,
            "pending_a": pend_a,
            "pending_b": pend_b,
            "visible": visible,
        })
    return [m for m in matchups if m["visible"]]


def build_bracket_state(
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    prob_lookup: dict[str, MergedPrediction],
    strength: dict[str, float],
    *,
    n_sims: int = 800,
    seed: int | None = None,
    qual_threshold: float = QUAL_DISPLAY_THRESHOLD,
) -> dict[str, Any]:
    """État du bracket R32 issu du Monte Carlo groupes + probas 1/16."""
    if seed is None:
        seed = tournament_simulation_seed(overview)
    mc = simulate_wc_group_stage(
        overview, wc_groups, prob_lookup, n_sims=n_sims, seed=seed,
    )
    slot_probs = mc["slot_probs"]
    qual_probs = mc["qual_probs"]
    west = _build_r32_matchups(
        WC2026_R32_WEST, "west", WC2026_WEST_POOLS,
        slot_probs, qual_probs, wc_groups, strength, threshold=qual_threshold,
    )
    east = _build_r32_matchups(
        WC2026_R32_EAST, "east", WC2026_EAST_POOLS,
        slot_probs, qual_probs, wc_groups, strength, threshold=qual_threshold,
    )
    state = {
        "rounds": {"R32": {"west": west, "east": east}},
        "slot_probs": slot_probs,
        "qual_probs": qual_probs,
        "third_qual_probs": mc["third_qual_probs"],
        "n_sims": n_sims,
        "seed": seed,
        "qual_threshold": qual_threshold,
    }
    state["diagnostics"] = validate_bracket(state)
    return state


def validate_bracket(bracket_state: dict[str, Any]) -> dict[str, Any]:
    """Vérifie cohérence : Σ qualif ≈ 32, pas de double-assignation forte."""
    qual_probs = bracket_state.get("qual_probs") or {}
    slot_probs = bracket_state.get("slot_probs") or {}
    qual_sum = float(sum(qual_probs.values()))
    team_slots: dict[str, str] = {}
    orphans = 0
    for code, teams in slot_probs.items():
        if not code.startswith(("1", "2")):
            continue
        for team, prob in teams.items():
            if prob < 0.85:
                continue
            if team in team_slots and team_slots[team] != code:
                orphans += 1
            team_slots[team] = code
    ok = abs(qual_sum - 32.0) < 1.5 and orphans == 0
    return {
        "expected_qualifiers_sum": round(qual_sum, 2),
        "orphan_nodes": orphans,
        "ok": ok,
        "n_sims": bracket_state.get("n_sims", 0),
    }


def get_potential_opponents(
    team: str,
    bracket_state: dict[str, Any],
    wc_groups: dict[str, str],
    *,
    level: str = "R32",
) -> list[dict[str, Any]]:
    """Adversaires probables au tour demandé (cross-product slots liés)."""
    if level != "R32":
        return []
    pool = wc_groups.get(team, "")
    if not pool:
        return []
    slot_probs = bracket_state.get("slot_probs") or {}
    qual_probs = bracket_state.get("qual_probs") or {}
    threshold = float(bracket_state.get("qual_threshold", QUAL_DISPLAY_THRESHOLD))
    side_pools = WC2026_WEST_POOLS if pool in WC2026_WEST_POOLS else WC2026_EAST_POOLS
    templates = WC2026_R32_WEST if pool in WC2026_WEST_POOLS else WC2026_R32_EAST

    team_codes: list[str] = []
    for rank, prefix in ((1, "1"), (2, "2"), (3, "3")):
        sp = slot_probs.get(f"{prefix}{pool}", {}).get(team, 0.0)
        if sp >= threshold * 0.5 or qual_probs.get(team, 0) >= threshold:
            team_codes.append(f"{prefix}{pool}" if prefix != "3" else f"3{pool}")

    scenarios: dict[str, float] = {}
    for _mid, code_a, code_b in templates:
        my_code = None
        opp_code = None
        if code_a in team_codes or (code_a.startswith(("1", "2")) and code_a == f"1{pool}") or code_a == f"2{pool}":
            my_code, opp_code = code_a, code_b
        elif code_b in team_codes or code_b == f"2{pool}" or code_b == f"1{pool}":
            my_code, opp_code = code_b, code_a
        else:
            for c in team_codes:
                if c in (code_a, code_b):
                    my_code, opp_code = c, (code_b if c == code_a else code_a)
                    break
        if not opp_code:
            continue
        if opp_code == "3e":
            for t, qp in qual_probs.items():
                p_pool = wc_groups.get(t, "")
                if p_pool not in side_pools:
                    continue
                sp = slot_probs.get(f"3{p_pool}", {}).get(t, 0.0)
                if sp >= threshold:
                    scenarios[t] = max(scenarios.get(t, 0.0), sp)
        else:
            for t, sp in slot_probs.get(opp_code, {}).items():
                if sp >= threshold:
                    scenarios[t] = max(scenarios.get(t, 0.0), sp)

    return [
        {"opponent": t, "probability": p}
        for t, p in sorted(scenarios.items(), key=lambda x: -x[1])
    ]
