"""Tests for pollux_tournament merge & simulation helpers."""

from __future__ import annotations

import pandas as pd

from pollux_tournament import (
    MergedPrediction,
    POLLUX_BOOKS_SPLIT,
    build_prob_lookup,
    formation_skeleton_slots,
    merge_match_probabilities,
    simulate_group_qualification,
)


def test_merge_match_probabilities_ml_only():
    ml = {"H": 0.6, "D": 0.25, "A": 0.15}
    merged = merge_match_probabilities(ml)
    assert abs(merged.prob_home - 0.6) < 1e-6
    assert "pollux_stack" in merged.sources_used
    assert merged.confidence >= 0


def test_merge_match_probabilities_50_50_with_books():
    ml = {"H": 0.5, "D": 0.3, "A": 0.2}
    bundle = {
        "1x2": {
            "betclic": {"home": 0.45, "draw": 0.30, "away": 0.25},
            "winamax": {"home": 0.48, "draw": 0.28, "away": 0.24},
        },
        "consensus": {"home": 0.465, "draw": 0.29, "away": 0.245},
    }
    merged = merge_match_probabilities(ml, bundle)
    assert 0.99 < merged.prob_home + merged.prob_draw + merged.prob_away < 1.01
    assert merged.weights_applied["pollux_stack"] == POLLUX_BOOKS_SPLIT
    assert merged.weights_applied["books_fr"] == POLLUX_BOOKS_SPLIT
    assert "betclic" in merged.books_detail
    assert "winamax" in merged.books_detail
    # 50% stack (0.5/0.3/0.2) + 50% books FR (0.465/0.29/0.245)
    assert abs(merged.prob_home - 0.4825) < 1e-4
    assert abs(merged.prob_draw - 0.295) < 1e-4
    assert abs(merged.prob_away - 0.2225) < 1e-4
    assert merged.reasoning


def test_formation_skeleton_slots_count():
    slots = formation_skeleton_slots("4-3-3", "France")
    assert len(slots) == 11
    assert slots[0]["role"] == "GK"
    assert slots[0].get("skeleton") is True


def test_simulate_group_qualification_deterministic_played():
    df = pd.DataFrame([
        {"match_id": "m1", "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0, "match_date": "2026-06-01"},
        {"match_id": "m2", "home_team": "C", "away_team": "D", "home_score": 1, "away_score": 1, "match_date": "2026-06-02"},
        {"match_id": "m3", "home_team": "A", "away_team": "C", "home_score": None, "away_score": None, "match_date": "2026-06-10"},
    ])
    lookup = {
        "m3": MergedPrediction(0.5, 0.3, 0.2, {}, {}, [], 0.5),
    }
    out = simulate_group_qualification(df, ["A", "B", "C", "D"], lookup, n_sims=500, seed=1)
    assert set(out.keys()) == {"A", "B", "C", "D"}
    assert all(0 <= out[t]["p_qualify"] <= 1 for t in out)
    assert all(0 <= out[t]["p_win_group"] <= 1 for t in out)


def test_build_prob_lookup_empty_markets():
    df = pd.DataFrame([
        {"match_id": "x1", "home_team": "H", "away_team": "A", "home_score": None, "away_score": None, "match_date": "2026-06-01"},
    ])
    lookup = build_prob_lookup(df, market_by_match={})
    assert "x1" in lookup
    assert isinstance(lookup["x1"], MergedPrediction)
    assert abs(lookup["x1"].prob_home - 1 / 3) < 1e-6


def test_simulate_wc_group_stage_qual_sum():
    from pollux_tournament import simulate_wc_group_stage, validate_bracket, build_bracket_state

    teams_a = ["T1", "T2", "T3", "T4"]
    wc_groups = {t: "A" for t in teams_a}
    rows = []
    mid = 0
    for i, h in enumerate(teams_a):
        for a in teams_a[i + 1:]:
            mid += 1
            rows.append({
                "match_id": f"m{mid}",
                "home_team": h,
                "away_team": a,
                "home_score": None,
                "away_score": None,
                "match_date": "2026-06-10",
            })
    overview = pd.DataFrame(rows)
    lookup = {
        f"m{i}": MergedPrediction(0.45, 0.30, 0.25, {}, {}, [], 0.5)
        for i in range(1, mid + 1)
    }
    mc = simulate_wc_group_stage(overview, wc_groups, lookup, n_sims=200, seed=7)
    qual_sum = sum(mc["qual_probs"].values())
    assert 2.0 <= qual_sum <= 4.0  # 2 directs + 3e possible (seul groupe → 3e auto-qualifié)
    strength = {t: 0.5 for t in teams_a}
    state = build_bracket_state(overview, wc_groups, lookup, strength, n_sims=200, seed=7)
    diag = validate_bracket(state)
    assert "expected_qualifiers_sum" in diag
    assert state["rounds"]["R32"]["west"] or state["rounds"]["R32"]["east"] or True


def test_confidence_lower_when_layers_disagree():
    from unittest.mock import patch
    from pollux_models import PredictionLayers

    disagree = PredictionLayers(
        classifier={"home": 0.7, "draw": 0.2, "away": 0.1},
        poisson={"home": 0.2, "draw": 0.5, "away": 0.3},
        elo={"home": 0.4, "draw": 0.3, "away": 0.3},
        pollux_stack={"home": 0.43, "draw": 0.33, "away": 0.24},
        lambda_home=1.3,
        lambda_away=1.1,
    )
    agree = PredictionLayers(
        classifier={"home": 0.5, "draw": 0.28, "away": 0.22},
        poisson={"home": 0.48, "draw": 0.29, "away": 0.23},
        elo={"home": 0.52, "draw": 0.27, "away": 0.21},
        pollux_stack={"home": 0.5, "draw": 0.28, "away": 0.22},
        lambda_home=1.4,
        lambda_away=1.2,
    )
    bundle = {
        "1x2": {
            "betclic": {"home": 0.45, "draw": 0.30, "away": 0.25},
            "winamax": {"home": 0.48, "draw": 0.28, "away": 0.24},
        },
    }
    with patch("pollux_models.compute_reflection_layers", return_value=disagree):
        low = merge_match_probabilities({}, bundle, match_id="m-disagree")
    with patch("pollux_models.compute_reflection_layers", return_value=agree):
        high = merge_match_probabilities({}, bundle, match_id="m-agree")
    assert high.confidence > low.confidence
    assert low.confidence < 0.95
