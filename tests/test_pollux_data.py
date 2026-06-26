"""PolluxBot CDM Phase 1 tests — no live FBref calls."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import pollux_config
import pollux_data as data


def _insert_matches(con, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    df = data.enrich_match_context(df)
    con.register("_m", df)
    con.execute(
        """
        INSERT OR REPLACE INTO matches (
            match_id, match_date, home_team, away_team, home_score, away_score,
            competition, league, venue, is_neutral, is_knockout,
            referee, home_rest_days, away_rest_days, rest_differential,
            referee_pen_rate, referee_card_rate, ingested_at
        )
        SELECT match_id, match_date, home_team, away_team, home_score, away_score,
               competition, league, venue, is_neutral, is_knockout,
               referee, home_rest_days, away_rest_days, rest_differential,
               referee_pen_rate, referee_card_rate, CURRENT_TIMESTAMP
        FROM _m
        """
    )


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "test.duckdb"
    monkeypatch.setenv("POLLUX_DUCKDB_PATH", str(db))
    monkeypatch.setenv("POLLUX_DATA_DIR", str(tmp_path))
    pollux_config.get_settings.cache_clear()
    yield db
    pollux_config.get_settings.cache_clear()


def test_schema_init(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    with store.connect() as con:
        tables = con.execute("SHOW TABLES").df()["name"].tolist()
    for t in ("matches", "standings_snapshots", "weather_snapshots", "sync_logs", "player_match_logs"):
        assert t in tables


def test_incremental_ingest_skips_existing(isolated_db: Path) -> None:
    def fake_fetch(league: str, season: str) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "date": "2025-09-01",
                "home": "TeamA",
                "away": "TeamB",
                "home_score": 1,
                "away_score": 0,
            },
            {
                "date": "2025-09-08",
                "home": "TeamC",
                "away": "TeamD",
                "home_score": 2,
                "away_score": 2,
            },
        ])

    n1 = data.ingest_matches_incremental(
        "TEST-League", "2526", sleep_fn=lambda _: None, schedule_fetcher=fake_fetch
    )
    assert n1 == 2
    n2 = data.ingest_matches_incremental(
        "TEST-League", "2526", sleep_fn=lambda _: None, schedule_fetcher=fake_fetch
    )
    assert n2 == 0


def test_incremental_enforces_delay(isolated_db: Path) -> None:
    calls: list[float] = []

    def fake_sleep(sec: float) -> None:
        calls.append(sec)

    def fake_fetch(league: str, season: str) -> pd.DataFrame:
        return pd.DataFrame([{"date": "2025-09-01", "home": "X", "away": "Y", "home_score": 1, "away_score": 0}])

    data.ingest_matches_incremental(
        "DELAY-League", "2526", sleep_fn=fake_sleep, schedule_fetcher=fake_fetch
    )
    assert len(calls) >= 1
    assert calls[0] == pytest.approx(3.0)


def test_compute_standings_no_leakage(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    league = "TEST-League"
    with store.connect() as con:
        _insert_matches(con, [
            {
                "match_id": data.make_match_id("2025-08-01", "Alpha FC", "Beta FC", league),
                "match_date": "2025-08-01",
                "home_team": "Alpha FC",
                "away_team": "Beta FC",
                "home_score": 2,
                "away_score": 1,
                "competition": league,
                "league": league,
                "venue": "Stade de France",
                "referee": "Ref A",
                "is_neutral": False,
                "is_knockout": False,
            },
            {
                "match_id": data.make_match_id("2025-08-29", "Beta FC", "Alpha FC", league),
                "match_date": "2025-08-29",
                "home_team": "Beta FC",
                "away_team": "Alpha FC",
                "home_score": 1,
                "away_score": 2,
                "competition": league,
                "league": league,
                "venue": "Stade de France",
                "referee": "Ref A",
                "is_neutral": False,
                "is_knockout": False,
            },
        ])
        matches = con.execute("SELECT * FROM matches").df()
    # Before last match day — Alpha should lead
    st = data.compute_standings(matches, league, "2025-08-29")
    assert not st.empty
    leader = st.iloc[0]["team"]
    assert leader == "Alpha FC"
    # Same-day match must not count
    st_same = data.compute_standings(matches, league, "2025-08-01")
    assert st_same.empty or st_same["played"].max() == 0


def test_calculate_match_stakes_league(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    league = "TEST-League"
    with store.connect() as con:
        _insert_matches(con, [
            {
                "match_id": data.make_match_id("2025-08-01", "Alpha FC", "Beta FC", league),
                "match_date": "2025-08-01",
                "home_team": "Alpha FC",
                "away_team": "Beta FC",
                "home_score": 2,
                "away_score": 1,
                "competition": league,
                "league": league,
                "venue": "Stade de France",
                "referee": "Ref A",
                "is_neutral": False,
                "is_knockout": False,
            },
        ])
    stakes = data.calculate_match_stakes(
        league, "2025-09-05", "Alpha FC", "Beta FC", competition=league
    )
    assert stakes.is_knockout is False
    assert "Alpha FC" in stakes.stakes_a
    assert "Beta FC" in stakes.stakes_b
  # standings snapshot persisted
    store = data.DataStore()
    with store.connect() as con:
        n = con.execute("SELECT COUNT(*) FROM standings_snapshots").fetchone()[0]
    assert n > 0


def test_calculate_match_stakes_knockout(isolated_db: Path) -> None:
    stakes = data.calculate_match_stakes(
        "INT", "2026-06-15", "France", "Argentina", competition="FIFA World Cup"
    )
    assert stakes.is_knockout is True
    assert "advance" in stakes.stakes_a.lower()


def test_fetch_weather_mock(isolated_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {
                "hourly": {
                    "temperature_2m": [18.5] * 24,
                    "precipitation": [0.2] * 24,
                    "wind_speed_10m": [12.0] * 24,
                }
            }

    class FakeClient:
        def get(self, url: str, params: dict | None = None) -> FakeResp:
            return FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr("pollux_data.httpx.Client", lambda **kw: FakeClient())
    kickoff = datetime(2026, 6, 15, 20, 0, tzinfo=timezone.utc)
    wx = data.fetch_weather(48.92, 2.36, kickoff)
    assert wx["temperature_c"] == pytest.approx(18.5)
    assert wx["precipitation_mm"] == pytest.approx(0.2)


def test_attach_weather_persists(isolated_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        data,
        "fetch_weather",
        lambda lat, lon, kickoff, client=None: {
            "temperature_c": 22.0,
            "precipitation_mm": 0.0,
            "wind_speed_kmh": 8.0,
            "raw": {},
        },
    )
    mid = data.make_match_id("2026-06-15", "France", "Argentina", "WC")
    data.save_weather_snapshot = data.save_weather_snapshot  # noqa
    data.save_weather_snapshot(mid, "Stade de France", {
        "temperature_c": 22.0, "precipitation_mm": 0.0, "wind_speed_kmh": 8.0, "raw": {},
    })
    store = data.DataStore()
    with store.connect() as con:
        n = con.execute("SELECT COUNT(*) FROM weather_snapshots").fetchone()[0]
    assert n == 1


def test_sync_logs_written(isolated_db: Path) -> None:
    data.sync_log("INFO", "test message", {"ok": True})
    logs = data.read_sync_logs(5)
    assert not logs.empty
    assert "test message" in logs.iloc[0]["message"]


def test_fatigue_and_referee_features(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    league = "TEST-League"
    with store.connect() as con:
        _insert_matches(con, [
            {
                "match_id": data.make_match_id("2025-08-01", "Alpha FC", "Beta FC", league),
                "match_date": "2025-08-01",
                "home_team": "Alpha FC",
                "away_team": "Beta FC",
                "home_score": 2,
                "away_score": 1,
                "competition": league,
                "league": league,
                "venue": "Stade de France",
                "referee": "Ref A",
                "is_neutral": False,
                "is_knockout": False,
            },
            {
                "match_id": data.make_match_id("2025-08-08", "Beta FC", "Alpha FC", league),
                "match_date": "2025-08-08",
                "home_team": "Beta FC",
                "away_team": "Alpha FC",
                "home_score": 0,
                "away_score": 0,
                "competition": league,
                "league": league,
                "venue": "Stade de France",
                "referee": "Ref A",
                "is_neutral": False,
                "is_knockout": False,
            },
        ])
        df = con.execute("SELECT home_rest_days, away_rest_days, rest_differential, referee_pen_rate FROM matches").df()
    assert not df.empty
    assert "rest_differential" in df.columns
    assert df["referee_pen_rate"].notna().all()


def test_auto_update_runs_without_network(isolated_db: Path) -> None:
    def fake_fetch(league: str, season: str) -> pd.DataFrame:
        return pd.DataFrame([{
            "date": "2025-10-01", "home": "H", "away": "A", "home_score": 1, "away_score": 1,
        }])

    results = data.auto_update(sleep_fn=lambda _: None, schedule_fetcher=fake_fetch)
    assert isinstance(results, dict)
    assert sum(results.values()) >= 1


def test_parse_formation_and_fifa_card() -> None:
    assert data.parse_formation_lines("4-3-3") == [1, 4, 3, 3]
    assert data.parse_formation_lines("bad") == [1, 4, 3, 3]
    card = data.build_player_fifa_card({
        "player_name": "Test Striker",
        "team": "France",
        "appearances": 5,
        "goals": 4,
        "minutes": 400,
        "g_per90": 0.9,
        "xg_per90": 0.55,
        "xa_per90": 0.2,
        "sca_per90": 2.5,
        "is_penalty_taker": True,
    })
    assert 45 <= card["ovr"] <= 99
    assert card["position"] in {"ST", "CM", "CB", "GK", "ATT", "MID", "DEF"}
    assert card.get("role") in {"FWD", "MID", "DEF", "GK"}
    assert card["SHO"] >= card["DEF"] or card["position"] in {"ST", "ATT"}


def test_map_lineup_to_pitch_lines() -> None:
    players = [
        {"player_name": "GK1", "role": "GK", "ovr": 80},
        {"player_name": "D1", "role": "CB", "ovr": 75},
        {"player_name": "D2", "role": "CB", "ovr": 74},
        {"player_name": "D3", "role": "LB", "ovr": 73},
        {"player_name": "D4", "role": "RB", "ovr": 72},
        {"player_name": "M1", "role": "CM", "ovr": 78},
        {"player_name": "M2", "role": "CM", "ovr": 77},
        {"player_name": "M3", "role": "CAM", "ovr": 79},
        {"player_name": "F1", "role": "LW", "ovr": 82},
        {"player_name": "F2", "role": "ST", "ovr": 85},
        {"player_name": "F3", "role": "RW", "ovr": 81},
    ]
    slots = data.map_lineup_to_pitch_lines(players, "4-3-3")
    assert len(slots) == 11
    assert slots[0]["line"] == 0
    assert sum(1 for s in slots if s["line"] == 1) == 4
    assert sum(1 for s in slots if s["line"] == 3) == 3


def test_project_lineup_from_squad() -> None:
    squad = pd.DataFrame([
        {
            "player_name": f"P{i}", "team": "France", "appearances": 3, "goals": g,
            "minutes": 270 - i * 5, "total_xg": 0.3 * g, "total_xa": 0.1,
            "total_sca": 2, "avg_xg": 0.1, "avg_xa": 0.05, "is_penalty_taker": 0,
            "xg_per90": 0.1, "xa_per90": 0.05, "sca_per90": 1.5, "g_per90": 0.2,
            "attack_score": g * 0.5,
        }
        for i, g in enumerate([0, 0, 1, 2, 3, 0, 0, 1, 0, 2, 1, 0, 0, 1, 0])
    ])
    lineup = data.project_lineup_for_formation(squad, "4-3-3")
    assert len(lineup) == 11
    assert any(p["role"] == "GK" for p in lineup)


def test_row_cell_extracts_scalar() -> None:
    import pandas as pd

    row = pd.Series({"team": pd.Series(["France", "France"]), "player": "Mbappé"})
    assert data._row_cell(row, "team", "Team") == "France"
    assert data._row_cell(row, "player") == "Mbappé"
    bad = pd.Series({"team": "Czechia\nName: 0, dtype: str"})
    assert data._row_cell(bad, "team") == ""


def test_matches_needing_player_logs_sql(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT INTO matches (
                match_id, match_date, home_team, away_team, home_score, away_score,
                competition, league, is_neutral, is_knockout
            ) VALUES
            ('m1', '2026-06-01', 'A', 'B', 1, 0, 'INT-World Cup', 'INT-World Cup', false, false),
            ('m2', '2026-06-02', 'C', 'D', 2, 1, 'INT-World Cup', 'INT-World Cup', false, false)
            """
        )
    need = data.matches_needing_player_logs("INT-World Cup", limit=10)
    assert "m1" in need and "m2" in need


def test_matches_needing_fbref_details_sql(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT INTO matches (
                match_id, match_date, home_team, away_team, home_score, away_score,
                competition, league, is_neutral, is_knockout
            ) VALUES
            ('m1', '2026-06-01', 'A', 'B', 1, 0, 'INT-World Cup', 'INT-World Cup', false, false),
            ('m2', '2026-06-02', 'C', 'D', 2, 1, 'INT-World Cup', 'INT-World Cup', false, false)
            """
        )
        con.execute(
            """
            INSERT INTO match_events (event_id, match_id, team, minute, event_type)
            VALUES ('e1', 'm2', 'C', '10', 'goal')
            """
        )
        con.execute(
            """
            INSERT INTO match_lineups (
                lineup_id, match_id, team, player_name, jersey_number, position, is_starter, minutes
            ) VALUES ('l1', 'm2', 'C', 'P1', 1, 'GK', true, 90)
            """
        )
    need = data.matches_needing_fbref_details("INT-World Cup", limit=10)
    assert "m1" in need
    assert "m2" in need


def test_get_data_coverage(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT INTO matches (
                match_id, match_date, home_team, away_team, home_score, away_score,
                competition, league, is_neutral, is_knockout
            ) VALUES
            ('m1', '2026-06-01', 'A', 'B', 1, 0, 'INT-World Cup', 'INT-World Cup', false, false)
            """
        )
    cov = data.get_data_coverage("INT-World Cup")
    assert cov["matches_played"] == 1
    assert cov["matches_needing_player_logs"] >= 1


def test_fbref_player_metrics_from_performance_cols() -> None:
    import pandas as pd

    row = pd.Series({
        "Performance_Gls": 2,
        "Performance_Ast": 1,
        "Performance_Sh": 8,
        "Performance_SoT": 3,
        "Performance_Crs": 1,
    })
    m = data._fbref_player_metrics(row)
    assert m["goals"] == 2
    assert m["xg"] > 0
    assert m["xa"] > 0
    assert m["sca"] > 0


def test_parse_fbref_game_label() -> None:
    d, h, a = data._parse_fbref_game_label("2026-06-22 France-Iraq")
    assert d == "2026-06-22"
    assert h == "France"
    assert a == "Iraq"
    assert data._parse_fbref_game_label("bad") == (None, "", "")


def test_safe_bool_handles_na() -> None:
    import pandas as pd

    assert data._safe_bool(pd.NA, default=True) is True
    assert data._safe_bool(pd.NA, default=False) is False
    assert data._safe_bool(0, default=True) is False


def test_purge_orphan_player_logs(isolated_db: Path) -> None:
    store = data.DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT INTO matches (
                match_id, match_date, home_team, away_team, home_score, away_score,
                competition, league, is_neutral, is_knockout
            ) VALUES
            ('m1', '2026-06-01', 'A', 'B', 1, 0, 'INT-World Cup', 'INT-World Cup', false, false)
            """
        )
        con.execute(
            """
            INSERT INTO player_match_logs (
                log_id, match_id, match_date, player_name, team,
                minutes, goals, xg, xa, sca, is_penalty_taker
            ) VALUES
            ('orphan1', 'ghost_mid', '2000-01-01', 'P1', 'A', 90, 0, 0, 0, 0, false),
            ('good1', 'm1', '2026-06-01', 'P2', 'A', 90, 0, 0, 0, 0, false)
            """
        )
    n = data.purge_orphan_player_logs("INT-World Cup")
    assert n == 1
    with store.connection() as con:
        left = con.execute("SELECT log_id FROM player_match_logs ORDER BY log_id").fetchall()
    assert left == [("good1",)]


def test_ingest_player_logs_uses_game_id(isolated_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = data.DataStore()
    store.init_schema()
    league = "INT-World Cup"
    mid = "france_iraq_mid"
    with store.connection() as con:
        con.execute(
            """
            INSERT INTO matches (
                match_id, match_date, home_team, away_team, home_score, away_score,
                competition, league, fbref_game_id, is_neutral, is_knockout
            ) VALUES (?, '2026-06-22', 'France', 'Iraq', 2, 0, ?, ?, '31f1f241', false, false)
            """,
            [mid, league, league],
        )

    class FakeReader:
        def read_player_match_stats(self):
            import pandas as pd

            return pd.DataFrame(
                [
                    {
                        "game": "2026-06-22 France-Iraq",
                        "team": "France",
                        "player": "Kylian Mbappé",
                        "game_id": "31f1f241",
                        "min": 90,
                        "xG": 0.5,
                        "xA": 0.2,
                        "SCA": 3,
                        "Goals": 1,
                    }
                ]
            )

    class FakeFBref:
        def __init__(self, **kwargs):
            pass

        def read_player_match_stats(self):
            return FakeReader().read_player_match_stats()

    import types

    fake_sd = types.ModuleType("soccerdata")
    fake_sd.FBref = FakeFBref
    monkeypatch.delitem(sys.modules, "soccerdata", raising=False)
    monkeypatch.setitem(sys.modules, "soccerdata", fake_sd)
    monkeypatch.setattr(data, "matches_needing_player_logs", lambda *a, **k: [mid])

    n = data.ingest_player_logs_incremental(
        league, "2026", sleep_fn=lambda _: None, max_new_rows=50,
    )
    assert n == 1
    with store.connection() as con:
        row = con.execute(
            "SELECT match_id, match_date, player_name FROM player_match_logs"
        ).fetchone()
    assert row[0] == mid
    assert str(row[1]) == "2026-06-22"
    assert row[2] == "Kylian Mbappé"


def test_infer_world_cup_groups_official_draw() -> None:
    """Chaque groupe officiel FIFA = exactement 4 équipes (pas de fusion par connectivité)."""
    rows = []
    for pool, teams in data.WC2026_OFFICIAL_GROUPS.items():
        for i, h in enumerate(teams):
            for a in teams[i + 1:]:
                rows.append({
                    "home_team": h,
                    "away_team": a,
                    "league": "INT-World Cup",
                    "competition": "FIFA World Cup",
                    "is_knockout": False,
                })
    # Match inter-groupes erroné (ne doit pas fusionner A et B)
    rows.append({
        "home_team": "Mexico",
        "away_team": "Canada",
        "league": "INT-World Cup",
        "competition": "FIFA World Cup",
        "is_knockout": False,
    })
    df = pd.DataFrame(rows)
    groups = data.infer_world_cup_groups(df)
    by_pool: dict[str, set[str]] = {}
    for team, g in groups.items():
        by_pool.setdefault(g, set()).add(team)
    for pool, official in data.WC2026_OFFICIAL_GROUPS.items():
        got = {data.normalize_wc_team_name(t) for t in by_pool.get(pool, set())}
        want = {data.normalize_wc_team_name(t) for t in official}
        assert got == want, f"Groupe {pool}: got {got} want {want}"
    assert len(by_pool) == 12
