"""Tests for pollux_analytics, pollux_media, pollux_newsfeed."""

from __future__ import annotations

import pandas as pd

from pollux_analytics import (
    conditional_poisson_probs,
    live_win_probability,
    pick_predicted_mvp,
    pickem_distance,
    render_radar_svg,
)
from pollux_media import youtube_search_url
from pollux_newsfeed import filter_news_for_teams


def test_live_win_probability_sums_to_one() -> None:
    h, d, a = live_win_probability(1.4, 1.1, 1, 0, 60)
    assert abs(h + d + a - 1.0) < 1e-6


def test_conditional_poisson_at_kickoff() -> None:
    h, d, a = conditional_poisson_probs(1.3, 1.0, 0, 0)
    assert h > d or a > d
    assert abs(h + d + a - 1.0) < 1e-6


def test_pickem_distance() -> None:
    assert pickem_distance(2, 1, 2, 1) == 0
    assert pickem_distance(3, 0, 2, 1) == 2


def test_pick_predicted_mvp() -> None:
    df = pd.DataFrame([
        {"player_name": "A", "xg_per90": 0.5, "xa_per90": 0.2, "p_play": 0.9, "goals_per90": 0.4},
        {"player_name": "B", "xg_per90": 0.1, "xa_per90": 0.1, "p_play": 0.5, "goals_per90": 0.05},
    ])
    mvp = pick_predicted_mvp(df)
    assert mvp is not None
    assert mvp["player"] == "A"


def test_pct_rank_orders_values() -> None:
    from pollux_analytics import _pct_rank

    pop = [1.0, 1.5, 2.0, 2.5, 3.0]
    assert _pct_rank(1.0, pop) < _pct_rank(3.0, pop)
    assert _pct_rank(3.0, pop, higher_is_better=False) < _pct_rank(1.0, pop, higher_is_better=False)


def test_raw_to_radar_axes_differentiates() -> None:
    from pollux_analytics import _raw_to_radar_axes

    pop = {
        "gf_pg": [0.8, 1.2, 1.5, 2.0, 2.5],
        "ga_pg": [0.5, 0.8, 1.0, 1.5, 2.0],
        "form_ppg": [0.0, 1.0, 1.5, 2.0, 3.0],
        "xg_pg": [0.6, 1.0, 1.4, 1.8, 2.2],
        "sca_pg": [5.0, 8.0, 10.0, 12.0, 15.0],
        "cards_pg": [1.0, 2.0, 2.5, 3.0, 4.0],
        "rest_days": [3.0, 4.0, 5.0, 6.0, 7.0],
    }
    strong = {"gf_pg": 2.5, "ga_pg": 0.5, "form_ppg": 3.0, "xg_pg": 2.2, "sca_pg": 15.0, "cards_pg": 1.0, "rest_days": 7.0}
    weak = {"gf_pg": 0.8, "ga_pg": 2.0, "form_ppg": 0.0, "xg_pg": 0.6, "sca_pg": 5.0, "cards_pg": 4.0, "rest_days": 3.0}
    r_strong = _raw_to_radar_axes(strong, pop)
    r_weak = _raw_to_radar_axes(weak, pop)
    assert r_strong["attack"] > r_weak["attack"]
    assert r_strong["defense"] > r_weak["defense"]
    assert r_strong != r_weak


def test_radar_svg_contains_svg() -> None:
    m = {"attack": 0.7, "defense": 0.5, "form": 0.6, "discipline": 0.8, "rest": 0.5, "possession": 0.55}
    svg = render_radar_svg(m, m, "Home", "Away")
    assert "<svg" in svg


def test_youtube_search_url() -> None:
    url = youtube_search_url("France", "Norway", "World Cup")
    assert "youtube.com" in url
    assert "France" in url or "France" in url.replace("+", " ")


def test_filter_news_for_teams() -> None:
    arts = [{"title": "France wins World Cup 2026 opener", "url": "http://x", "source": "Test"}]
    out = filter_news_for_teams(arts, ["France"], ["World Cup 2026"])
    assert len(out) == 1
