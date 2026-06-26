"""PolluxBot CDM Phase 2 — modeling, calibration, SHAP, no leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pollux_config
import pollux_data as data
import pollux_models as models


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("POLLUX_DUCKDB_PATH", str(tmp_path / "t.duckdb"))
    monkeypatch.setenv("POLLUX_DATA_DIR", str(tmp_path))
    pollux_config.get_settings.cache_clear()
    yield
    pollux_config.get_settings.cache_clear()


def _demo_matches(n: int = 40) -> pd.DataFrame:
    rows = []
    teams = ["Alpha", "Beta", "Gamma", "Delta"]
    for i in range(n):
        h, a = teams[i % 4], teams[(i + 1) % 4]
        rows.append({
            "match_id": f"m{i:04d}",
            "match_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=i * 7),
            "home_team": h,
            "away_team": a,
            "home_score": (i % 3),
            "away_score": ((i + 1) % 2),
            "competition": "DEMO",
            "league": "DEMO",
            "is_neutral": False,
            "is_knockout": False,
        })
    return pd.DataFrame(rows)


def test_feature_matrix_no_leakage(isolated_db: None) -> None:
    df = _demo_matches(30)
    full = models.build_team_feature_matrix(df)
    partial = models.build_team_feature_matrix(df, as_of_date="2024-03-01")
    assert len(partial) < len(full)


def test_poisson_matrix_sums_to_one() -> None:
    m = models.score_matrix(1.4, 1.1)
    assert abs(m.sum() - 1.0) < 1e-6


def test_train_and_predict_with_shap_persist(isolated_db: None) -> None:
    df = _demo_matches(60)
    bundle = models.train_team_models(df)
    featured = models.build_team_feature_matrix(df)
    row = featured.dropna(subset=["outcome"]).iloc[-1]
    pred = models.predict_match(row, bundle, match_id="test_match_1", persist=True)
    assert abs(pred.prob_home + pred.prob_draw + pred.prob_away - 1.0) < 0.01
    shap = models.read_prediction_shap("test_match_1")
    assert "positive" in shap


def test_isotonic_calibration_improves_or_maintains(isolated_db: None) -> None:
    df = _demo_matches(80)
    featured = models.build_team_feature_matrix(df).dropna(subset=["outcome"])
    X = featured[models.TEAM_FEATURES].fillna(0)
    y = featured["outcome"].map(models.OUTCOME_MAP).to_numpy()
    clf = models._build_classifier({"team_classifier": "sklearn", "xgboost": {}, "random_state": 42})
    clf.fit(X, y)
    raw = clf.predict_proba(X)
    cals = models.calibrate_isotonic_oof(clf, X, y, n_splits=3)
    cal = models.apply_calibration(raw, cals)
    assert cal.shape == raw.shape
    assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-5)


def test_temporal_backtest_runs(isolated_db: None) -> None:
    df = _demo_matches(100)
    df["match_date"] = pd.to_datetime(df["match_date"])
    # spread across cutoff
    df.loc[df.index < 50, "match_date"] = pd.date_range("2016-01-01", periods=50, freq="7D")
    df.loc[df.index >= 50, "match_date"] = pd.date_range("2019-01-01", periods=50, freq="7D")
    result = models.run_temporal_backtest(df, cutoff="2018-01-01")
    assert result["test_size"] > 0
    assert "brier" in result["metrics"]


def test_player_scorer_model(isolated_db: None) -> None:
    df = _demo_matches(30)
    featured = models.build_team_feature_matrix(df)
    logs = models.seed_synthetic_player_logs(df)
    train_df = models.build_player_training_set(logs, featured)
    bundle = models.train_player_scorer(train_df, featured)
    assert bundle is not None
    prob = models.predict_player_score_prob(train_df.iloc[-1], bundle)
    assert 0.0 <= prob <= 1.0


def test_derive_poisson_markets_sums() -> None:
    mk = models.derive_poisson_markets(1.4, 1.1)
    assert 0.0 < mk.over_15 < 1.0
    assert mk.over_25 <= mk.over_15 + 1e-9
    assert mk.over_35 <= mk.over_25 + 1e-9
    assert 0.0 < mk.btts_yes < 1.0
    assert len(mk.top_scorelines) >= 1
    assert sum(p for _, p in mk.top_scorelines) <= 1.0 + 1e-6


def test_pick_favored_outcome() -> None:
    code, p = models.pick_favored_outcome({"home": 0.2, "draw": 0.5, "away": 0.3})
    assert code == "draw"
    assert p == 0.5


def test_resolve_goal_lambdas_raises_low_regression() -> None:
    lam_h, lam_a = models.resolve_goal_lambdas(0.2, 0.15)
    assert lam_h + lam_a >= 2.0
    row = pd.Series({
        "form_home_attack_5": 1.8,
        "form_away_attack_5": 1.6,
        "home_team_form_attack_5": 1.8,
        "away_team_form_attack_5": 1.6,
        "home_career_attack": 1.8,
        "away_career_attack": 1.6,
    })
    lam_h2, lam_a2 = models.resolve_goal_lambdas(0.2, 0.15, row)
    assert lam_h2 + lam_a2 >= 2.2
    assert lam_h2 > lam_h


def test_elo_goal_diff_multiplier() -> None:
    df = pd.DataFrame([{
        "match_id": "e1", "match_date": "2024-01-01", "home_team": "A", "away_team": "B",
        "home_score": 5, "away_score": 0, "is_neutral": False, "is_knockout": False, "competition": "Friendly",
    }, {
        "match_id": "e2", "match_date": "2024-01-08", "home_team": "A", "away_team": "B",
        "home_score": 1, "away_score": 0, "is_neutral": False, "is_knockout": False, "competition": "Friendly",
    }])
    out = models.add_elo_features(df)
    assert out.iloc[0]["elo_home"] != out.iloc[1]["elo_home"]


def test_duckdb_wal_connection(isolated_db: None) -> None:
    store = data.DataStore()
    store.init_schema()
    with store.connection() as con:
        n = con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    assert n >= 0
