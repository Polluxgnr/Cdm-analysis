"""PolluxBot CDM — tests marchés (de-vig, dropping odds)."""

from __future__ import annotations

from pathlib import Path

import pytest

import pollux_config
from pollux_markets import (
    demo_market_bundle,
    devig_1x2,
    devig_shin,
    detect_sharp_money,
    save_odds_snapshot,
    _oddsapi_draw_price,
    _oddsapi_pick_event,
    _oddsapi_price_for_team,
    _normalize_team,
)


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "test.duckdb"
    monkeypatch.setenv("POLLUX_DUCKDB_PATH", str(db))
    monkeypatch.setenv("POLLUX_DATA_DIR", str(tmp_path))
    pollux_config.get_settings.cache_clear()
    yield db
    pollux_config.get_settings.cache_clear()


def test_devig_multiplicative_sums_to_one() -> None:
    p = devig_1x2((2.0, 3.5, 4.0), method="multiplicative")
    assert abs(p["home"] + p["draw"] + p["away"] - 1.0) < 1e-6


def test_shin_devig() -> None:
    p = devig_shin((2.0, 3.5, 4.0))
    assert abs(sum(p) - 1.0) < 1e-4


def test_demo_bundle() -> None:
    b = demo_market_bundle()
    assert "1x2" in b
    assert b["demo"] is False


def test_save_snapshot(isolated_db: Path) -> None:
    save_odds_snapshot("m1", "betclic", "1x2", {"home": 2.0, "draw": 3.2, "away": 4.0}, is_opening=True)
    save_odds_snapshot("m1", "betclic", "1x2", {"home": 1.85, "draw": 3.2, "away": 4.3})
    r = detect_sharp_money("m1", "betclic")
    assert "opening" in r


def test_oddsapi_fuzzy_team_labels() -> None:
    prices = {
        "Bosnia and Herzegovina": 2.1,
        "Qatar": 3.4,
        "Draw": 3.2,
    }
    home = _oddsapi_price_for_team(prices, "Bosnia & Herz.")
    away = _oddsapi_price_for_team(prices, "Qatar")
    draw = _oddsapi_draw_price(prices)
    assert home == 2.1
    assert away == 3.4
    assert draw == 3.2


def test_normalize_team_aliases() -> None:
    assert _normalize_team("Türkiye") == _normalize_team("Turkey")
    assert _normalize_team("United States") == _normalize_team("USA")


def test_oddsapi_pick_event_turkey_usa() -> None:
    events = [
        {
            "home_team": "Turkey",
            "away_team": "USA",
            "commence_time": "2026-06-24T23:00:00Z",
        },
        {
            "home_team": "Portugal",
            "away_team": "Uzbekistan",
            "commence_time": "2026-06-23T19:00:00Z",
        },
    ]
    ev = _oddsapi_pick_event(events, "Türkiye", "United States", "2026-06-25")
    assert ev is not None
    assert ev["home_team"] == "Turkey"
    assert ev["away_team"] == "USA"


def test_detect_massive_edges_uses_stack_key() -> None:
    from pollux_markets import detect_massive_edges

    edges = detect_massive_edges(
        {"home": 0.55, "draw": 0.25, "away": 0.20},
        {"H": 0.39, "D": 0.30, "A": 0.31},
        threshold=0.08,
    )
    assert edges
    assert "stack" in edges[0]
    assert "ml" not in edges[0]
