"""PolluxBot CDM — DuckDB, FBref, météo, enjeux, fatigue, arbitre."""

from __future__ import annotations

__all__ = [
    "DataStore",
    "MatchStakes",
    "attach_weather_to_match",
    "auto_update",
    "calculate_match_stakes",
    "compute_pool_standings",
    "compute_standings",
    "enrich_match_context",
    "fetch_prediction_history",
    "load_stored_prediction",
    "StoredMatchPrediction",
    "fetch_weather",
    "get_match_features",
    "get_match_player_logs",
    "get_match_events",
    "get_match_lineups",
    "get_tournament_highlights",
    "purge_corrupted_player_logs",
    "purge_orphan_player_logs",
    "relink_player_logs",
    "refresh_player_log_stats",
    "get_data_coverage",
    "sync_fbref_game_ids",
    "ingest_match_fbref_details",
    "matches_needing_player_logs",
    "matches_needing_fbref_details",
    "get_next_opponents",
    "get_team_recent_matches",
    "get_team_squad_profile",
    "get_team_top_players",
    "get_team_usual_formation",
    "get_team_form_summary",
    "get_expected_minutes",
    "get_team_dossier",
    "normalize_wc_team_name",
    "WC2026_OFFICIAL_GROUPS",
    "refresh_team_dossiers",
    "get_db_revision",
    "build_player_fifa_card",
    "normalize_player_position",
    "position_bucket",
    "project_lineup_for_formation",
    "parse_formation_lines",
    "get_system_health",
    "get_weather_for_match",
    "impute_player_row",
    "infer_world_cup_groups",
    "ingest_matches_incremental",
    "ingest_player_logs_incremental",
    "list_matches_filtered",
    "list_recent_matches",
    "make_match_id",
    "read_sync_logs",
    "refresh_match_context_features",
    "refresh_match_scores",
    "register_sync_callback",
    "save_weather_snapshot",
    "stadium_coordinates",
    "sync_log",
]

import hashlib
import json
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import duckdb
import httpx
import numpy as np
import pandas as pd
from loguru import logger

from pollux_config import COUNTRY_CAPITALS, ENGINE_CONFIG, STADIUMS, Settings, default_formation_for_team, get_settings, venue_timezone

# Thread-safe DuckDB access (WAL + retry on lock)
_DB_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# DuckDB schema
# ---------------------------------------------------------------------------

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS teams (
    team_id VARCHAR PRIMARY KEY,
    display_name VARCHAR NOT NULL,
    league VARCHAR,
    metadata_json VARCHAR
);

CREATE TABLE IF NOT EXISTS matches (
    match_id VARCHAR PRIMARY KEY,
    match_date DATE NOT NULL,
    kickoff_ts TIMESTAMP,
    home_team VARCHAR NOT NULL,
    away_team VARCHAR NOT NULL,
    home_score INTEGER,
    away_score INTEGER,
    competition VARCHAR NOT NULL,
    league VARCHAR,
    venue VARCHAR,
    is_neutral BOOLEAN DEFAULT FALSE,
    is_knockout BOOLEAN DEFAULT FALSE,
    formation_home VARCHAR,
    formation_away VARCHAR,
    referee VARCHAR,
    home_rest_days INTEGER,
    away_rest_days INTEGER,
    rest_differential INTEGER,
    referee_pen_rate DOUBLE,
    referee_card_rate DOUBLE,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS player_match_logs (
    log_id VARCHAR PRIMARY KEY,
    match_id VARCHAR NOT NULL,
    match_date DATE NOT NULL,
    player_name VARCHAR NOT NULL,
    team VARCHAR NOT NULL,
    minutes INTEGER DEFAULT 0,
    goals INTEGER DEFAULT 0,
    xg DOUBLE DEFAULT 0,
    xa DOUBLE DEFAULT 0,
    sca DOUBLE DEFAULT 0,
    is_penalty_taker BOOLEAN DEFAULT FALSE,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS standings_snapshots (
    snapshot_id VARCHAR PRIMARY KEY,
    league VARCHAR NOT NULL,
    as_of_date DATE NOT NULL,
    team VARCHAR NOT NULL,
    played INTEGER NOT NULL,
    won INTEGER NOT NULL,
    drawn INTEGER NOT NULL,
    lost INTEGER NOT NULL,
    goals_for INTEGER NOT NULL,
    goals_against INTEGER NOT NULL,
    goal_diff INTEGER NOT NULL,
    points INTEGER NOT NULL,
    rank INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS weather_snapshots (
    snapshot_id VARCHAR PRIMARY KEY,
    match_id VARCHAR NOT NULL,
    captured_at TIMESTAMP NOT NULL,
    venue VARCHAR,
    temperature_c DOUBLE,
    precipitation_mm DOUBLE,
    wind_speed_kmh DOUBLE,
    raw_json VARCHAR
);

CREATE TABLE IF NOT EXISTS sync_logs (
    log_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    level VARCHAR NOT NULL,
    message VARCHAR NOT NULL,
    context_json VARCHAR
);

CREATE TABLE IF NOT EXISTS agent_memory (
    entry_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    agent_name VARCHAR NOT NULL,
    proposal_text VARCHAR NOT NULL,
    context_json VARCHAR,
    status VARCHAR DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id VARCHAR PRIMARY KEY,
    match_id VARCHAR NOT NULL,
    predicted_at TIMESTAMP NOT NULL,
    as_of_date DATE NOT NULL,
    prob_home DOUBLE NOT NULL,
    prob_draw DOUBLE NOT NULL,
    prob_away DOUBLE NOT NULL,
    lambda_home DOUBLE,
    lambda_away DOUBLE,
    predicted_outcome VARCHAR,
    shap_json VARCHAR,
    model_version VARCHAR,
    actual_outcome VARCHAR,
    brier_score DOUBLE
);

CREATE TABLE IF NOT EXISTS player_scorer_predictions (
    prediction_id VARCHAR PRIMARY KEY,
    match_id VARCHAR NOT NULL,
    player_name VARCHAR NOT NULL,
    team VARCHAR,
    predicted_at TIMESTAMP NOT NULL,
    prob_score DOUBLE NOT NULL,
    shap_json VARCHAR,
    model_version VARCHAR,
    actual_scored BOOLEAN
);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    snapshot_id VARCHAR PRIMARY KEY,
    match_id VARCHAR NOT NULL,
    provider VARCHAR NOT NULL,
    market_type VARCHAR NOT NULL,
    captured_at TIMESTAMP NOT NULL,
    odds_home DOUBLE,
    odds_draw DOUBLE,
    odds_away DOUBLE,
    ah_line DOUBLE,
    ah_home_odds DOUBLE,
    ah_away_odds DOUBLE,
    is_opening BOOLEAN DEFAULT FALSE,
    sharp_money_alert BOOLEAN DEFAULT FALSE,
    raw_json VARCHAR
);

CREATE TABLE IF NOT EXISTS team_dossiers (
    dossier_id VARCHAR PRIMARY KEY,
    team VARCHAR NOT NULL,
    league VARCHAR,
    competition VARCHAR,
    formation VARCHAR,
    payload_json VARCHAR NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


# ---------------------------------------------------------------------------
# Data store
# ---------------------------------------------------------------------------


class DataStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self._path = self.settings.duckdb_path
        self._wal_initialized = False

    def _enable_wal(self, con: duckdb.DuckDBPyConnection) -> None:
        """Thread lock + WAL pragma (best-effort; DuckDB may ignore SQLite-only pragmas)."""
        if not self._wal_initialized:
            try:
                con.execute("PRAGMA journal_mode=WAL;")
            except duckdb.Error:
                pass
            try:
                con.execute("PRAGMA threads=4")
            except duckdb.Error:
                pass
            self._wal_initialized = True

    @contextmanager
    def connection(self, max_retries: int = 5):
        """Thread-safe connection with exponential backoff on connect failures."""
        with _DB_LOCK:
            delay = 0.15
            last_err: Exception | None = None
            con: duckdb.DuckDBPyConnection | None = None
            for attempt in range(max_retries):
                try:
                    con = duckdb.connect(str(self._path))
                    self._enable_wal(con)
                    break
                except (duckdb.Error, OSError) as exc:
                    last_err = exc
                    if attempt < max_retries - 1:
                        time.sleep(delay)
                        delay *= 2
            else:
                msg = (
                    f"DuckDB connect failed after {max_retries} retries — "
                    f"ferme Streamlit (Ctrl+C dans le terminal streamlit) et tout ingest en cours, "
                    f"puis relance. Fichier : {self._path}"
                )
                raise RuntimeError(msg) from last_err
            try:
                yield con  # type: ignore[misc]
            finally:
                con.close()

    def wait_until_unlocked(self, timeout_s: float = 120.0, poll_s: float = 2.0) -> bool:
        """Poll until DuckDB file is not locked by another process (CLI backfill)."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                with self.connection(max_retries=1):
                    return True
            except RuntimeError:
                time.sleep(poll_s)
        return False

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Legacy direct connect — prefer connection() context manager."""
        con = duckdb.connect(str(self._path))
        self._enable_wal(con)
        return con

    def init_schema(self) -> None:
        with self.connection() as con:
            con.execute(SCHEMA_DDL)
            for stmt in _SCHEMA_MIGRATIONS:
                try:
                    con.execute(stmt)
                except duckdb.Error:
                    pass
            _repair_player_match_logs_schema(con)

    def existing_match_ids(self, league: str | None = None) -> set[str]:
        self.init_schema()
        clause = f"WHERE league = '{league}'" if league else ""
        with self.connection() as con:
            df = con.execute(f"SELECT match_id FROM matches {clause}").df()
        return set(df["match_id"].tolist()) if not df.empty else set()

    def max_match_date(self, league: str) -> date | None:
        self.init_schema()
        with self.connection() as con:
            row = con.execute(
                "SELECT MAX(match_date) FROM matches WHERE league = ?", [league]
            ).fetchone()
        if row and row[0]:
            return pd.Timestamp(row[0]).date()
        return None


_MATCH_INSERT_SQL = """
INSERT OR REPLACE INTO matches (
    match_id, match_date, kickoff_ts, home_team, away_team,
    home_score, away_score, competition, league, venue,
    is_neutral, is_knockout, formation_home, formation_away, ingested_at
)
SELECT match_id, match_date, kickoff_ts, home_team, away_team,
       home_score, away_score, competition, league, venue,
       is_neutral, is_knockout, NULL, NULL, CURRENT_TIMESTAMP
FROM {reg}
"""

_SCHEMA_MIGRATIONS = [
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS league VARCHAR",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS kickoff_ts TIMESTAMP",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS formation_home VARCHAR",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS formation_away VARCHAR",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS is_knockout BOOLEAN DEFAULT FALSE",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS referee VARCHAR",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS home_rest_days INTEGER",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS away_rest_days INTEGER",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS rest_differential INTEGER",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS referee_pen_rate DOUBLE",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS referee_card_rate DOUBLE",
    "ALTER TABLE player_match_logs ADD COLUMN IF NOT EXISTS sca DOUBLE DEFAULT 0",
    "ALTER TABLE player_match_logs ADD COLUMN IF NOT EXISTS position VARCHAR",
    """CREATE TABLE IF NOT EXISTS player_match_logs_v2 (
        log_id VARCHAR PRIMARY KEY,
        match_id VARCHAR NOT NULL,
        match_date DATE NOT NULL,
        player_name VARCHAR NOT NULL,
        team VARCHAR NOT NULL,
        minutes INTEGER DEFAULT 0,
        goals INTEGER DEFAULT 0,
        xg DOUBLE DEFAULT 0,
        xa DOUBLE DEFAULT 0,
        sca DOUBLE DEFAULT 0,
        is_penalty_taker BOOLEAN DEFAULT FALSE,
        ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS team_dossiers (
        dossier_id VARCHAR PRIMARY KEY,
        team VARCHAR NOT NULL,
        league VARCHAR,
        competition VARCHAR,
        formation VARCHAR,
        payload_json VARCHAR NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    "ALTER TABLE matches ADD COLUMN IF NOT EXISTS fbref_game_id VARCHAR",
    """CREATE TABLE IF NOT EXISTS match_events (
        event_id VARCHAR PRIMARY KEY,
        match_id VARCHAR NOT NULL,
        fbref_game_id VARCHAR,
        team VARCHAR,
        minute VARCHAR,
        score VARCHAR,
        player1 VARCHAR,
        player2 VARCHAR,
        event_type VARCHAR
    )""",
    """CREATE TABLE IF NOT EXISTS match_lineups (
        lineup_id VARCHAR PRIMARY KEY,
        match_id VARCHAR NOT NULL,
        fbref_game_id VARCHAR,
        team VARCHAR NOT NULL,
        player_name VARCHAR NOT NULL,
        jersey_number INTEGER,
        position VARCHAR,
        is_starter BOOLEAN DEFAULT TRUE,
        minutes INTEGER DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS match_highlights (
        match_id VARCHAR PRIMARY KEY,
        video_id VARCHAR NOT NULL,
        title VARCHAR,
        channel VARCHAR,
        duration_sec INTEGER,
        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS news_articles (
        article_id VARCHAR PRIMARY KEY,
        scope_key VARCHAR NOT NULL,
        title VARCHAR NOT NULL,
        source VARCHAR,
        published_at TIMESTAMP,
        url VARCHAR NOT NULL,
        thumbnail_url VARCHAR,
        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS pickem_guesses (
        guess_id VARCHAR PRIMARY KEY,
        session_id VARCHAR NOT NULL,
        match_id VARCHAR NOT NULL,
        score_home INTEGER NOT NULL,
        score_away INTEGER NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS live_probability_ticks (
        tick_id VARCHAR PRIMARY KEY,
        match_id VARCHAR NOT NULL,
        minute INTEGER NOT NULL,
        score_home INTEGER NOT NULL,
        score_away INTEGER NOT NULL,
        prob_home DOUBLE NOT NULL,
        prob_draw DOUBLE NOT NULL,
        prob_away DOUBLE NOT NULL,
        captured_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS sync_cooldowns (
        job_key VARCHAR PRIMARY KEY,
        last_run TIMESTAMP NOT NULL
    )""",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS replay_video_id VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS replay_title VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS replay_channel VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS replay_duration_sec INTEGER",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS preview_video_id VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS preview_title VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS preview_channel VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS highlight_views BIGINT",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS highlight_published VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS replay_views BIGINT",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS replay_published VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS preview_views BIGINT",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS preview_published VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS analyse_video_id VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS analyse_title VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS analyse_channel VARCHAR",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS analyse_duration_sec INTEGER",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS analyse_views BIGINT",
    "ALTER TABLE match_highlights ADD COLUMN IF NOT EXISTS analyse_published VARCHAR",
]


def _repair_player_match_logs_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Fix legacy DBs where ingested_at column type was corrupted (BOOLEAN)."""
    try:
        info = con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = 'player_match_logs'"
        ).df()
    except duckdb.Error:
        return
    if info.empty:
        return
    ing = info[info["column_name"] == "ingested_at"]
    if ing.empty or "BOOLEAN" not in str(ing["data_type"].iloc[0]).upper():
        return
    try:
        con.execute(
            """
            CREATE OR REPLACE TABLE player_match_logs_fixed AS
            SELECT log_id, match_id, match_date, player_name, team,
                   minutes, goals, xg, xa, sca, is_penalty_taker,
                   CURRENT_TIMESTAMP AS ingested_at
            FROM player_match_logs
            """
        )
        con.execute("DROP TABLE player_match_logs")
        con.execute("ALTER TABLE player_match_logs_fixed RENAME TO player_match_logs")
        logger.info("player_match_logs schema repaired (ingested_at → TIMESTAMP)")
    except duckdb.Error as exc:
        logger.warning("player_match_logs repair skipped: %s", exc)


# ---------------------------------------------------------------------------
# Sync logging (UI terminal feed)
# ---------------------------------------------------------------------------

_SYNC_CALLBACKS: list[Callable[[str, str], None]] = []


def register_sync_callback(fn: Callable[[str, str], None]) -> None:
    if fn not in _SYNC_CALLBACKS:
        _SYNC_CALLBACKS.append(fn)


def clear_sync_callbacks() -> None:
    _SYNC_CALLBACKS.clear()


def sync_log(level: str, message: str, context: dict[str, Any] | None = None) -> None:
    log_level = {"WARN": "WARNING", "ERR": "ERROR"}.get(level.upper(), level.upper())
    logger.log(log_level, message)
    for cb in _SYNC_CALLBACKS:
        cb(level, message)
    store = DataStore()
    store.init_schema()
    row = pd.DataFrame([{
        "log_id": str(uuid.uuid4())[:12],
        "created_at": datetime.now(timezone.utc),
        "level": level.upper(),
        "message": message,
        "context_json": json.dumps(context or {}),
    }])
    with store.connection() as con:
        con.register("_log", row)
        con.execute("INSERT INTO sync_logs SELECT * FROM _log")


def read_sync_logs(limit: int = 50) -> pd.DataFrame:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        return con.execute(
            "SELECT * FROM sync_logs ORDER BY created_at DESC LIMIT ?", [limit]
        ).df()


def get_match_features(match_id: str) -> pd.Series | None:
    """Single-match feature row for inference (joins latest weather + stored context)."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            """
            WITH wx AS (
                SELECT match_id, temperature_c, precipitation_mm, wind_speed_kmh,
                       ROW_NUMBER() OVER (PARTITION BY match_id ORDER BY captured_at DESC) AS rn
                FROM weather_snapshots
                WHERE match_id = ?
            )
            SELECT
                m.*,
                COALESCE(wx.temperature_c, 15.0) AS temperature_c,
                COALESCE(wx.precipitation_mm, 0.0) AS precipitation_mm,
                COALESCE(wx.wind_speed_kmh, 10.0) AS wind_speed_kmh
            FROM matches m
            LEFT JOIN wx ON wx.match_id = m.match_id AND wx.rn = 1
            WHERE m.match_id = ?
            LIMIT 1
            """,
            [match_id, match_id],
        ).df()
    if row.empty:
        return None
    s = row.iloc[0]
    for k, default in {
        "is_neutral": False,
        "is_knockout": False,
        "home_rest_days": 7,
        "away_rest_days": 7,
        "rest_differential": 0,
        "referee_pen_rate": 0.15,
        "referee_card_rate": 3.5,
    }.items():
        if k not in row.columns or pd.isna(s.get(k)):
            s[k] = default
    return s


# ---------------------------------------------------------------------------
# Match ID helpers
# ---------------------------------------------------------------------------


def make_match_id(match_date: str, home: str, away: str, competition: str) -> str:
    key = f"{match_date}|{home}|{away}|{competition}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Standings & stakes
# ---------------------------------------------------------------------------


def compute_standings(
    matches: pd.DataFrame,
    league: str,
    as_of_date: date | str,
) -> pd.DataFrame:
    """Points table using only matches strictly before as_of_date (no leakage)."""
    cutoff = pd.Timestamp(as_of_date).date()
    df = matches.copy()
    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    df = df[(df["match_date"] < cutoff) & (df["league"] == league)]
    df = df.dropna(subset=["home_score", "away_score"])

    cfg = ENGINE_CONFIG.get("league_format", {})
    fmt = cfg.get(league, cfg.get("default", {}))
    pw = int(fmt.get("points_per_win", 3))
    pd_pts = int(fmt.get("points_per_draw", 1))

    records: dict[str, dict[str, int]] = {}

    def _init(team: str) -> None:
        if team not in records:
            records[team] = dict(
                played=0, won=0, drawn=0, lost=0,
                goals_for=0, goals_against=0, points=0,
            )

    for row in df.itertuples(index=False):
        h, a = row.home_team, row.away_team
        hs, aws = int(row.home_score), int(row.away_score)
        _init(h)
        _init(a)
        records[h]["played"] += 1
        records[a]["played"] += 1
        records[h]["goals_for"] += hs
        records[h]["goals_against"] += aws
        records[a]["goals_for"] += aws
        records[a]["goals_against"] += hs
        if hs > aws:
            records[h]["won"] += 1
            records[h]["points"] += pw
            records[a]["lost"] += 1
        elif hs < aws:
            records[a]["won"] += 1
            records[a]["points"] += pw
            records[h]["lost"] += 1
        else:
            records[h]["drawn"] += 1
            records[a]["drawn"] += 1
            records[h]["points"] += pd_pts
            records[a]["points"] += pd_pts

    rows = []
    for team, s in records.items():
        gd = s["goals_for"] - s["goals_against"]
        rows.append({**s, "team": team, "goal_diff": gd, "league": league})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out = out.sort_values(["points", "goal_diff", "goals_for"], ascending=False)
    out["rank"] = range(1, len(out) + 1)
    return out


def save_standings_snapshot(standings: pd.DataFrame, as_of_date: date | str) -> int:
    if standings.empty:
        return 0
    store = DataStore()
    store.init_schema()
    snap_date = pd.Timestamp(as_of_date).date()
    batch = []
    for row in standings.itertuples(index=False):
        batch.append({
            "snapshot_id": str(uuid.uuid4())[:12],
            "league": row.league,
            "as_of_date": snap_date,
            "team": row.team,
            "played": int(row.played),
            "won": int(row.won),
            "drawn": int(row.drawn),
            "lost": int(row.lost),
            "goals_for": int(row.goals_for),
            "goals_against": int(row.goals_against),
            "goal_diff": int(row.goal_diff),
            "points": int(row.points),
            "rank": int(row.rank),
        })
    df = pd.DataFrame(batch)
    with store.connection() as con:
        con.register("_st", df)
        con.execute("INSERT INTO standings_snapshots SELECT * FROM _st")
    return len(df)


@dataclass
class MatchStakes:
    league: str
    match_date: str
    team_a: str
    team_b: str
    is_knockout: bool
    stakes_a: str
    stakes_b: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "league": self.league,
            "match_date": self.match_date,
            "team_a": self.team_a,
            "team_b": self.team_b,
            "is_knockout": self.is_knockout,
            "stakes_a": self.stakes_a,
            "stakes_b": self.stakes_b,
            "summary": self.summary,
        }


def _is_knockout_competition(league: str, competition: str) -> bool:
    knockouts = ENGINE_CONFIG.get("knockout_competitions", [])
    return competition in knockouts or "knockout" in league.lower()


def _stakes_for_team(
    team: str,
    standings: pd.DataFrame,
    league: str,
    opponent: str,
) -> str:
    if standings.empty or team not in standings["team"].values:
        return f"{team}: insufficient standings history before match date."

    cfg = ENGINE_CONFIG.get("league_format", {})
    fmt = cfg.get(league, cfg.get("default", {}))
    qual_slots = int(fmt.get("qualification_slots", 2))
    rel_slots = int(fmt.get("relegation_slots", 3))
    n_teams = len(standings)

    row = standings[standings["team"] == team].iloc[0]
    rank = int(row["rank"])
    pts = int(row["points"])
    gd = int(row["goal_diff"])
    leader_pts = int(standings.iloc[0]["points"])
    qual_cutoff_rank = qual_slots
    rel_cutoff_rank = n_teams - rel_slots + 1

    parts: list[str] = [f"{team} is rank {rank} with {pts} pts (GD {gd:+d})."]

    if rank <= qual_cutoff_rank:
        gap_to_hold = max(0, pts - int(standings.iloc[qual_slots]["points"]) if qual_slots < n_teams else 0)
        parts.append(f"Holding a qualification spot — protect lead ({gap_to_hold} pt cushion).")
    elif rank == qual_cutoff_rank + 1:
        target = int(standings.iloc[qual_slots - 1]["points"])
        need = target - pts + 1
        parts.append(f"Needs ~{need} pts to reach top-{qual_slots} qualification zone.")
    elif rank >= rel_cutoff_rank:
        safe_pts = int(standings.iloc[rel_cutoff_rank - 2]["points"]) if rel_cutoff_rank > 2 else leader_pts
        need = safe_pts - pts + 1
        parts.append(f"Relegation danger — likely needs positive result; ~{need} pts to reach safety.")
    else:
        parts.append("Mid-table — marginal stakes unless late-season gap closes.")

    parts.append(f"Next opponent: {opponent}.")
    return " ".join(parts)


# Tirage officiel CDM 2026 — 12 groupes × 4 équipes (FIFA, déc. 2025)
WC2026_OFFICIAL_GROUPS: dict[str, tuple[str, ...]] = {
    "A": ("Mexico", "South Africa", "Korea Republic", "Czechia"),
    "B": ("Canada", "Bosnia & Herz.", "Qatar", "Switzerland"),
    "C": ("Brazil", "Morocco", "Haiti", "Scotland"),
    "D": ("United States", "Paraguay", "Australia", "Türkiye"),
    "E": ("Germany", "Curaçao", "Ivory Coast", "Ecuador"),
    "F": ("Netherlands", "Japan", "Sweden", "Tunisia"),
    "G": ("Belgium", "Egypt", "Iran", "New Zealand"),
    "H": ("Spain", "Cape Verde", "Saudi Arabia", "Uruguay"),
    "I": ("France", "Senegal", "Iraq", "Norway"),
    "J": ("Argentina", "Algeria", "Austria", "Jordan"),
    "K": ("Portugal", "Congo DR", "Uzbekistan", "Colombia"),
    "L": ("England", "Croatia", "Ghana", "Panama"),
}

WC2026_TEAM_ALIASES: dict[str, str] = {
    "south korea": "Korea Republic",
    "korea rep": "Korea Republic",
    "korea republic": "Korea Republic",
    "bosnia and herzegovina": "Bosnia & Herz.",
    "bosnia & herzegovina": "Bosnia & Herz.",
    "bosnia-herzegovina": "Bosnia & Herz.",
    "united states": "United States",
    "usa": "United States",
    "turkey": "Türkiye",
    "turkiye": "Türkiye",
    "curacao": "Curaçao",
    "curaçao": "Curaçao",
    "cape verde": "Cape Verde",
    "cabo verde": "Cape Verde",
    "ivory coast": "Ivory Coast",
    "côte d'ivoire": "Ivory Coast",
    "dr congo": "Congo DR",
    "democratic republic of the congo": "Congo DR",
    "congo dr": "Congo DR",
    "ir iran": "Iran",
    "iran": "Iran",
    "czech republic": "Czechia",
    "czechia": "Czechia",
    "england": "England",
    "scotland": "Scotland",
    "wales": "Wales",
}


def normalize_wc_team_name(name: str) -> str:
    """Nom canonique pour rapprochement tirage FIFA ↔ libellés FBref."""
    raw = str(name).strip()
    key = raw.lower()
    return WC2026_TEAM_ALIASES.get(key, raw)


def _wc_team_in_db(canonical: str, db_teams: set[str]) -> str | None:
    canon = normalize_wc_team_name(canonical).lower()
    for db_t in db_teams:
        if normalize_wc_team_name(db_t).lower() == canon:
            return db_t
        if db_t.lower() == canonical.lower():
            return db_t
    return None


def _infer_wc_groups_from_fixtures(
    gs: pd.DataFrame,
    remaining: set[str],
    *,
    used_labels: set[str],
) -> dict[str, str]:
    """Fallback : regroupe par adversaires de poule (composantes de taille 4)."""
    from collections import defaultdict
    from itertools import combinations

    opp: dict[str, set[str]] = defaultdict(set)
    for row in gs.itertuples(index=False):
        h, a = str(row.home_team), str(row.away_team)
        if h in remaining and a in remaining:
            opp[h].add(a)
            opp[a].add(h)

    labels = [c for c in "ABCDEFGHIJKL" if c not in used_labels]
    out: dict[str, str] = {}
    unassigned = set(remaining)

    while unassigned and labels:
        seed = min(unassigned)
        pool_opp = sorted(opp.get(seed, set()) & unassigned)
        quartet: list[str] = [seed]
        if len(pool_opp) >= 3:
            best_score = -1
            best_combo: tuple[str, ...] = tuple(pool_opp[:3])
            for combo in combinations(pool_opp, 3):
                q = {seed, *combo}
                score = sum(len(opp[t] & q) for t in q)
                if score > best_score:
                    best_score = score
                    best_combo = combo
            quartet.extend(best_combo)
        else:
            quartet.extend(pool_opp[: max(0, 3 - len(quartet))])
        while len(quartet) < 4 and unassigned - set(quartet):
            quartet.append(min(unassigned - set(quartet)))
        label = labels.pop(0)
        for t in quartet[:4]:
            if t in unassigned:
                out[t] = label
                unassigned.discard(t)
    return out


# Bracket R32 CDM 2026 (12 groupes) — affichage simplifié des croisements
WC2026_KO_OUTLOOK: dict[str, dict[str, str]] = {
    "A": {"1st": "2e groupe B (bracket ouest)", "2nd": "1er groupe E ou 3e pool E/F/G/H", "3rd": "8e de finale selon rang 3e"},
    "B": {"1st": "2e groupe A ou 3e pool", "2nd": "1er groupe F ou 3e pool", "3rd": "8e de finale selon rang 3e"},
    "C": {"1st": "2e groupe F (bracket ouest)", "2nd": "1er groupe E", "3rd": "8e de finale selon rang 3e"},
    "D": {"1st": "2e groupe G ou 3e pool", "2nd": "1er groupe H", "3rd": "8e de finale selon rang 3e"},
    "E": {"1st": "2e groupe F ou 3e pool A-D", "2nd": "1er groupe C", "3rd": "8e de finale selon rang 3e"},
    "F": {"1st": "2e groupe C", "2nd": "1er groupe E", "3rd": "8e de finale selon rang 3e"},
    "G": {"1st": "2e groupe H", "2nd": "1er groupe D", "3rd": "8e de finale selon rang 3e"},
    "H": {"1st": "2e groupe G", "2nd": "1er groupe J", "3rd": "8e de finale selon rang 3e"},
    "I": {"1st": "2e groupe J ou K (bracket est)", "2nd": "1er groupe G ou H", "3rd": "8e de finale selon rang 3e"},
    "J": {"1st": "2e groupe I", "2nd": "1er groupe H", "3rd": "8e de finale selon rang 3e"},
    "K": {"1st": "2e groupe L", "2nd": "1er groupe I", "3rd": "8e de finale selon rang 3e"},
    "L": {"1st": "2e groupe K", "2nd": "1er groupe J", "3rd": "8e de finale selon rang 3e"},
}


def _wc_pool_standings_before(
    matches_df: pd.DataFrame,
    pool: str,
    teams: list[str],
    mdate: date,
) -> list[dict[str, Any]]:
    """Classement intra-groupe strictement avant la date du match."""
    pool_df = matches_df[
        matches_df["home_team"].isin(teams) & matches_df["away_team"].isin(teams)
    ].copy()
    pool_df = pool_df[pd.to_datetime(pool_df["match_date"]).dt.date < mdate]
    pool_df = pool_df.dropna(subset=["home_score", "away_score"])
    pts: dict[str, int] = {t: 0 for t in teams}
    gd: dict[str, int] = {t: 0 for t in teams}
    gf: dict[str, int] = {t: 0 for t in teams}
    played: dict[str, int] = {t: 0 for t in teams}
    for row in pool_df.itertuples(index=False):
        h, a = str(row.home_team), str(row.away_team)
        if h not in teams or a not in teams:
            continue
        hs, aws = int(row.home_score), int(row.away_score)
        played[h] += 1
        played[a] += 1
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
    rows = [
        {"team": t, "points": pts[t], "gd": gd[t], "gf": gf[t], "played": played[t]}
        for t in teams
    ]
    rows.sort(key=lambda r: (-r["points"], -r["gd"], -r["gf"], r["team"]))
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows


def _wc_remaining_group_matches(
    matches_df: pd.DataFrame,
    team: str,
    teams: list[str],
    mdate: date,
    *,
    include_today: bool = True,
) -> int:
    pool_df = matches_df[
        matches_df["home_team"].isin(teams) & matches_df["away_team"].isin(teams)
    ]
    pool_df = pool_df[pool_df["home_score"].isna() | pool_df["away_score"].isna()]
    if not include_today:
        pool_df = pool_df[pd.to_datetime(pool_df["match_date"]).dt.date > mdate]
    else:
        pool_df = pool_df[pd.to_datetime(pool_df["match_date"]).dt.date >= mdate]
    n = 0
    for row in pool_df.itertuples(index=False):
        if str(row.home_team) == team or str(row.away_team) == team:
            n += 1
    return n


def analyze_wc_group_match_impact(
    team_home: str,
    team_away: str,
    mdate: date,
    matches_df: pd.DataFrame,
    wc_groups: dict[str, str],
    *,
    group_sim: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Scénarios qualification : points, écart de buts, élimination, adversaire R32."""
    pool = wc_groups.get(team_home, "—")
    if pool == "—" or wc_groups.get(team_away) != pool:
        return {
            "scenarios": [],
            "summary_html": "",
            "pool_header_html": "",
            "scenarios_html": "",
        }
    teams = sorted(t for t, g in wc_groups.items() if g == pool)
    stand = _wc_pool_standings_before(matches_df, pool, teams, mdate)
    by_team = {r["team"]: r for r in stand}
    group_sim = group_sim or {}
    scenarios: list[str] = []

    def _outcome_lines(team: str, opp: str, outcome: str) -> tuple[int, int]:
        r = by_team.get(team, {"points": 0, "gd": 0, "gf": 0})
        pts, gd = r["points"], r["gd"]
        if outcome == "win":
            return pts + 3, gd + 1
        if outcome == "draw":
            return pts + 1, gd
        return pts, gd - 1

    for team, opp in ((team_home, team_away), (team_away, team_home)):
        r = by_team.get(team, {"points": 0, "gd": 0, "gf": 0, "rank": 4, "played": 0})
        rem = _wc_remaining_group_matches(matches_df, team, teams, mdate)
        max_pts = r["points"] + rem * 3
        sim = group_sim.get(team, {})
        p_qual = sim.get("p_qualify", 0.0)
        ko = WC2026_KO_OUTLOOK.get(pool, {})
        lines: list[str] = [
            f"<b>{team}</b> — {r['points']} pts · diff. buts {r['gd']:+d} · "
            f"{r['played']}/3 joués · qualif. sim. {p_qual:.0%}",
        ]
        for label, outcome in (("Victoire", "win"), ("Nul", "draw"), ("Défaite", "loss")):
            if outcome == "loss":
                n_pts, n_gd = r["points"], r["gd"] - 1
            else:
                n_pts, n_gd = _outcome_lines(team, opp, outcome)
            rank_after = 1
            for other in teams:
                if other == team:
                    continue
                o = by_team.get(other, {"points": 0, "gd": 0})
                if o["points"] > n_pts or (o["points"] == n_pts and o["gd"] > n_gd):
                    rank_after += 1
            finish = "1er" if rank_after == 1 else ("2e" if rank_after == 2 else ("3e" if rank_after == 3 else "4e"))
            ko_key = "1st" if rank_after == 1 else ("2nd" if rank_after == 2 else "3rd")
            ko_txt = ko.get(ko_key, "8e selon classement")
            elim = rank_after > 2 and n_pts + max(0, rem - 1) * 3 < 4
            flag = " 🔴 éliminatoire" if elim and outcome == "loss" else ""
            need = ""
            if rank_after > 2 and outcome != "win":
                leader_pts = stand[0]["points"] if stand else 6
                need_pts = max(0, leader_pts - n_pts + 1)
                if need_pts > 0:
                    need = f" · besoin ~{need_pts} pt(s) de plus"
            lines.append(
                f"  • {label} → {n_pts} pts (diff. {n_gd:+d}) · "
                f"~{finish} du groupe{flag}{need}<br>"
                f"    <span style='color:#94a3b8'>R32 : {ko_txt}</span>"
            )
        scenarios.append("<div class='enjeux-scenario'>" + "<br>".join(lines) + "</div>")

    diff_pts = 0
    if len(stand) >= 2:
        diff_pts = stand[0]["points"] - stand[1]["points"]
    header = (
        f"<div class='enjeux-pool-head'>Groupe <b>{pool}</b> — écart 1er/2e : "
        f"<b>{diff_pts}</b> pt(s) · 2 qualifiés + meilleurs 3e</div>"
    )
    scenarios_html = "".join(scenarios)
    return {
        "pool": pool,
        "standings": stand,
        "scenarios": scenarios,
        "pool_header_html": header,
        "scenarios_html": scenarios_html,
        "summary_html": header + scenarios_html,
    }


def _calculate_wc_match_stakes(
    team_a: str,
    team_b: str,
    mdate: date,
    matches_df: pd.DataFrame,
    wc_groups: dict[str, str],
    group_sim: dict[str, dict[str, float]],
) -> MatchStakes:
    """Enjeux CDM : classement groupe, chances qualif, contexte match."""
    ga = wc_groups.get(team_a, "—")
    gb = wc_groups.get(team_b, "—")
    league = "INT-World Cup"
    impact = analyze_wc_group_match_impact(
        team_a, team_b, mdate, matches_df, wc_groups, group_sim=group_sim,
    )
    stand = impact.get("standings") or []
    pts: dict[str, int] = {r["team"]: r["points"] for r in stand}

    def _team_stake(team: str, opp: str) -> str:
        pool = wc_groups.get(team, "—")
        p = pts.get(team, 0)
        r = next((x for x in stand if x["team"] == team), {})
        gd = r.get("gd", 0)
        sim = group_sim.get(team, {})
        p_qual = sim.get("p_qualify", 0.0)
        p_win = sim.get("p_win_group", 0.0)
        parts = [f"**{team}** (grp {pool}) — {p} pts · diff. {gd:+d}"]
        if p_qual:
            parts.append(f"qualif. {p_qual:.0%}")
        if p_win:
            parts.append(f"1er {p_win:.0%}")
        ko = WC2026_KO_OUTLOOK.get(pool, {})
        if ko:
            parts.append(f"si 1er → {ko.get('1st', 'R32')}")
        parts.append(f"vs {opp}.")
        return " · ".join(parts)

    same_group = ga == gb and ga != "—"
    if same_group:
        summary = (
            f"Match de poule **groupe {ga}** — {team_a} vs {team_b} "
            f"({mdate.isoformat()}). Enjeu direct qualification (top 2 + meilleurs 3e)."
        )
    else:
        summary = (
            f"CDM 2026 — {team_a} (grp {ga}) vs {team_b} (grp {gb}) · {mdate.isoformat()}."
        )
    return MatchStakes(
        league=league,
        match_date=str(mdate),
        team_a=team_a,
        team_b=team_b,
        is_knockout=False,
        stakes_a=_team_stake(team_a, team_b),
        stakes_b=_team_stake(team_b, team_a),
        summary=summary,
    )


def calculate_match_stakes(
    league: str,
    match_date: str | date,
    team_a: str,
    team_b: str,
    *,
    competition: str | None = None,
    matches_df: pd.DataFrame | None = None,
    wc_groups: dict[str, str] | None = None,
    group_sim: dict[str, dict[str, float]] | None = None,
) -> MatchStakes:
    """Compute enjeux using standings strictly before match_date."""
    comp = competition or league
    is_ko = _is_knockout_competition(league, comp)
    mdate = pd.Timestamp(match_date).date()
    as_of = mdate

    if matches_df is None:
        store = DataStore()
        store.init_schema()
        with store.connection() as con:
            matches_df = con.execute("SELECT * FROM matches").df()

    if is_ko:
        summary = (
            f"Knockout fixture ({comp}): {team_a} vs {team_b}. "
            "Winner advances; draws may go to extra time depending on competition rules."
        )
        return MatchStakes(
            league=league,
            match_date=str(mdate),
            team_a=team_a,
            team_b=team_b,
            is_knockout=True,
            stakes_a=f"{team_a} must win to advance in knockout phase.",
            stakes_b=f"{team_b} must win to advance in knockout phase.",
            summary=summary,
        )

    if league == "INT-World Cup" or "World Cup" in str(comp):
        return _calculate_wc_match_stakes(
            team_a, team_b, mdate, matches_df, wc_groups or {}, group_sim or {},
        )

    standings = compute_standings(matches_df, league, as_of)
    save_standings_snapshot(standings, as_of)

    sa = _stakes_for_team(team_a, standings, league, team_b)
    sb = _stakes_for_team(team_b, standings, league, team_a)
    summary = f"League stakes ({league}, as of day before {mdate}): {team_a} vs {team_b}."

    return MatchStakes(
        league=league,
        match_date=str(mdate),
        team_a=team_a,
        team_b=team_b,
        is_knockout=False,
        stakes_a=sa,
        stakes_b=sb,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Weather (Open-Meteo — free, no API key)
# ---------------------------------------------------------------------------


def stadium_coordinates(venue: str, country: str | None = None) -> tuple[float, float, str]:
    entry = STADIUMS.get(venue)
    if entry:
        return float(entry["lat"]), float(entry["lon"]), str(entry.get("city", ""))
    cap = COUNTRY_CAPITALS.get(country or "", COUNTRY_CAPITALS.get("default", {"lat": 48.8566, "lon": 2.3522}))
    return float(cap["lat"]), float(cap["lon"]), str(country or "fallback")


def fetch_weather(
    lat: float,
    lon: float,
    kickoff: datetime,
    *,
    timezone: str = "UTC",
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query Open-Meteo for hourly weather at kickoff (free API)."""
    base = ENGINE_CONFIG.get("open_meteo_base", "https://api.open-meteo.com/v1/forecast")
    tz = timezone or "UTC"
    try:
        ko = kickoff if kickoff.tzinfo else kickoff.replace(tzinfo=ZoneInfo("UTC"))
        local_ko = ko.astimezone(ZoneInfo(tz))
    except Exception:
        local_ko = kickoff
    day = local_ko.strftime("%Y-%m-%d")
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
        "start_date": day,
        "end_date": day,
        "timezone": tz,
    }
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=30.0)
    try:
        resp = client.get(base, params=params)
        resp.raise_for_status()
        data = resp.json()
    finally:
        if own_client:
            client.close()

    hour_idx = int(local_ko.hour)
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    temps = hourly.get("temperature_2m", [])
    prec = hourly.get("precipitation", [])
    wind = hourly.get("wind_speed_10m", [])
    target = f"{day}T{hour_idx:02d}:00"
    idx = times.index(target) if target in times else min(hour_idx, len(temps) - 1) if temps else 0
    return {
        "temperature_c": float(temps[idx]) if temps else None,
        "precipitation_mm": float(prec[idx]) if prec else None,
        "wind_speed_kmh": float(wind[idx]) if wind else None,
        "raw": data,
    }


def save_weather_snapshot(
    match_id: str,
    venue: str,
    weather: dict[str, Any],
) -> str:
    store = DataStore()
    store.init_schema()
    sid = str(uuid.uuid4())[:12]
    row = pd.DataFrame([{
        "snapshot_id": sid,
        "match_id": match_id,
        "captured_at": datetime.now(timezone.utc),
        "venue": venue,
        "temperature_c": weather.get("temperature_c"),
        "precipitation_mm": weather.get("precipitation_mm"),
        "wind_speed_kmh": weather.get("wind_speed_kmh"),
        "raw_json": json.dumps(weather.get("raw", {})),
    }])
    with store.connection() as con:
        con.register("_wx", row)
        con.execute("INSERT INTO weather_snapshots SELECT * FROM _wx")
    return sid


def attach_weather_to_match(
    match_id: str,
    venue: str,
    kickoff: datetime,
) -> dict[str, Any]:
    lat, lon, city = stadium_coordinates(venue)
    tz_name = venue_timezone(venue) or "UTC"
    sync_log("INFO", f"Fetching Open-Meteo weather for {venue} ({city})...")
    wx = fetch_weather(lat, lon, kickoff, timezone=tz_name)
    save_weather_snapshot(match_id, venue, wx)
    sync_log("INFO", f"Weather: {wx['temperature_c']}°C, rain {wx['precipitation_mm']}mm, wind {wx['wind_speed_kmh']}km/h")
    return wx


# ---------------------------------------------------------------------------
# FBref HTTP disk cache (dev / anti-ban)
# ---------------------------------------------------------------------------

_FBREF_CACHE: Any = None


def _fbref_cache():
    global _FBREF_CACHE
    if _FBREF_CACHE is None:
        from diskcache import Cache
        path = get_settings().data_dir / ".fbref_cache"
        path.mkdir(parents=True, exist_ok=True)
        _FBREF_CACHE = Cache(str(path))
    return _FBREF_CACHE


def _cache_get(key: str) -> Any:
    return _fbref_cache().get(key)


def _cache_set(key: str, value: Any, expire: int = 86400) -> None:
    _fbref_cache().set(key, value, expire=expire)


# ---------------------------------------------------------------------------
# Incremental FBref ingestion (soccerdata)
# ---------------------------------------------------------------------------


def _parse_fbref_score(val: Any) -> tuple[int | None, int | None]:
    """Parse FBref score cell e.g. '2–1', '2-1', or separate goals."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None, None
    if isinstance(val, (int, float)) and not pd.isna(val):
        return int(val), None
    s = str(val).strip()
    if not s or s in {"–", "—", "-", "TBD", "Postponed"}:
        return None, None
    m = re.match(r"^\s*(\d+)\s*[–\-—]\s*(\d+)\s*$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def _parse_schedule_kickoff(
    match_date: Any,
    time_val: Any,
    venue: str | None = None,
) -> pd.Timestamp | None:
    """Combine FBref date + local stadium time → naive UTC timestamp."""
    if match_date is None or (isinstance(match_date, float) and pd.isna(match_date)):
        return None
    if time_val is None or (isinstance(time_val, float) and pd.isna(time_val)):
        return None
    t = str(time_val).strip()
    if not t or t in {"TBD", "—", "-", "nan", "None"}:
        return None
    m = re.match(r"^(\d{1,2}):(\d{2})", t)
    if not m:
        m = re.match(r"^(\d{1,2}):(\d{2})\s*(AM|PM)$", t, re.I)
        if m:
            hh = int(m.group(1)) % 12
            if m.group(3).upper() == "PM":
                hh += 12
            mm = int(m.group(2))
        else:
            return None
    else:
        hh = int(m.group(1))
        mm = int(m.group(2))
    base = pd.Timestamp(match_date)
    local = pd.Timestamp(year=base.year, month=base.month, day=base.day, hour=hh, minute=mm)
    tz_name = venue_timezone(venue)
    if tz_name:
        try:
            aware = local.tz_localize(ZoneInfo(tz_name))
            return aware.tz_convert(ZoneInfo("UTC")).tz_localize(None)
        except Exception:
            pass
    return local


def _normalize_fbref_schedule(schedule: pd.DataFrame, league: str) -> pd.DataFrame:
    """Map soccerdata schedule to canonical matches schema."""
    df = schedule.reset_index() if isinstance(schedule.index, pd.MultiIndex) else schedule.copy()
    col_map = {
        "date": "match_date",
        "home": "home_team",
        "away": "away_team",
        "home_xg": "home_xg",
        "away_xg": "away_xg",
    }
    for old, new in col_map.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    if "match_date" not in df.columns and "date" in df.columns:
        df["match_date"] = df["date"]
    df["match_date"] = pd.to_datetime(df["match_date"])

    # Kickoff time (if provided) → store in `kickoff_ts`.
    # soccerdata schedules can provide a separate `time` column; otherwise `match_date` may already include hours.
    if "kickoff_ts" not in df.columns:
        time_col = None
        for c in ("time", "Time", "kickoff", "Kickoff", "kickoff_time", "Kickoff Time", "start_time", "Start Time"):
            if c in df.columns:
                time_col = c
                break
        if time_col is not None:
            venues = df["venue"].tolist() if "venue" in df.columns else [None] * len(df)
            df["kickoff_ts"] = [
                _parse_schedule_kickoff(dv, tv, ven)
                for dv, tv, ven in zip(df["match_date"].tolist(), df[time_col].tolist(), venues)
            ]
        else:
            # Some schedules already put an hour inside the `date` column; keep it when present.
            try:
                dt = pd.to_datetime(df["match_date"], errors="coerce")
                has_time = (dt.dt.hour.fillna(0) != 0) | (dt.dt.minute.fillna(0) != 0)
                df["kickoff_ts"] = pd.NaT
                df.loc[has_time, "kickoff_ts"] = dt.loc[has_time]
            except Exception:
                df["kickoff_ts"] = pd.NaT
    df["league"] = league
    df["competition"] = league
    if "home_score" not in df.columns:
        for c in ("home_goals", "score_home"):
            if c in df.columns:
                df["home_score"] = df[c]
    if "away_score" not in df.columns:
        for c in ("away_goals", "score_away"):
            if c in df.columns:
                df["away_score"] = df[c]
    if "score" in df.columns:
        if "home_score" not in df.columns:
            df["home_score"] = None
        if "away_score" not in df.columns:
            df["away_score"] = None
        for idx, val in df["score"].items():
            hs, aws = _parse_fbref_score(val)
            if hs is not None and aws is not None:
                df.at[idx, "home_score"] = hs
                df.at[idx, "away_score"] = aws
    if "venue" not in df.columns:
        for c in ("Venue", "stadium"):
            if c in df.columns:
                df["venue"] = df[c]
    if "round" in df.columns and "group_name" not in df.columns:
        df["group_name"] = df["round"].astype(str)
    field_map = ENGINE_CONFIG.get("fbref_field_map", {})
    for src, dst in field_map.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df[src]
    if "referee" not in df.columns:
        for c in ("Referee", "referee", "Official"):
            if c in df.columns:
                df["referee"] = df[c].astype(str)
                break
    for side, prefix in (("home", "home"), ("away", "away")):
        pen_col = field_map.get(f"{prefix}_penalties")
        card_col = field_map.get(f"{prefix}_cards")
        if pen_col and pen_col in df.columns:
            df[f"penalties_{side}"] = pd.to_numeric(df[pen_col], errors="coerce").fillna(0)
        if card_col and card_col in df.columns:
            df[f"cards_{side}"] = pd.to_numeric(df[card_col], errors="coerce").fillna(0)
    df["match_id"] = df.apply(
        lambda r: make_match_id(
            str(r["match_date"].date()),
            str(r.get("home_team", r.get("home", ""))),
            str(r.get("away_team", r.get("away", ""))),
            league,
        ),
        axis=1,
    )
    if "game_id" in df.columns:
        df["fbref_game_id"] = df["game_id"].astype(str).replace({"nan": None, "None": None})
    return df


def ingest_matches_incremental(
    league: str,
    season: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    schedule_fetcher: Callable[[str, str], pd.DataFrame] | None = None,
) -> int:
    """Pull only new matches for league/season; 3s delay enforced between FBref hits."""
    store = DataStore()
    store.init_schema()
    existing = store.existing_match_ids(league)
    max_date = store.max_match_date(league)
    delay = get_settings().fbref_delay()

    sync_log(
        "INFO",
        f"FBref incremental ingest: {league} {season} "
        f"({len(existing)} existing, max_date={max_date})",
    )

    if schedule_fetcher is not None:
        sleep_fn(delay)
        sync_log("INFO", f"Sleeping {delay}s before FBref request...")
        raw = schedule_fetcher(league, season)
    else:
        raw = _fetch_fbref_schedule(league, season, sleep_fn=sleep_fn)

    if raw is None or raw.empty:
        sync_log("WARN", f"No schedule returned for {league} {season}")
        return 0

    df = _normalize_fbref_schedule(raw, league)
    if max_date is not None:
        df = df[pd.to_datetime(df["match_date"]).dt.date > max_date]
    new_df = df[~df["match_id"].isin(existing)].copy()
    if new_df.empty:
        sync_log("INFO", f"{league}: no new matches to ingest")
        return refresh_match_scores(league, season, sleep_fn=sleep_fn, schedule_fetcher=schedule_fetcher)

    cols = [
        "match_id", "match_date", "kickoff_ts", "home_team", "away_team",
        "home_score", "away_score", "competition", "league", "venue",
    ]
    for c in cols:
        if c not in new_df.columns:
            new_df[c] = None
    if "home_team" not in new_df.columns and "home" in new_df.columns:
        new_df["home_team"] = new_df["home"]
        new_df["away_team"] = new_df["away"]

    batch = new_df[cols].copy()
    batch["is_neutral"] = False
    batch["is_knockout"] = False

    if "referee" in new_df.columns:
        batch["referee"] = new_df["referee"].values

    with store.connection() as con:
        con.register("_m", batch)
        con.execute(_MATCH_INSERT_SQL.format(reg="_m"))
    refresh_match_context_features(league)
    sync_log("INFO", f"Ingested {len(batch)} new matches for {league}")
    refresh_match_scores(league, season, sleep_fn=sleep_fn, schedule_fetcher=schedule_fetcher)
    return len(batch)


def refresh_match_scores(
    league: str,
    season: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    schedule_fetcher: Callable[[str, str], pd.DataFrame] | None = None,
) -> int:
    """Update home_score/away_score on existing rows from latest FBref schedule."""
    store = DataStore()
    store.init_schema()
    delay = get_settings().fbref_delay()

    if schedule_fetcher is not None:
        sleep_fn(delay)
        raw = schedule_fetcher(league, season)
    else:
        raw = _fetch_fbref_schedule(league, season, sleep_fn=sleep_fn)

    if raw is None or raw.empty:
        return 0

    df = _normalize_fbref_schedule(raw, league)

    updated = 0
    with store.connection() as con:
        # kickoff_ts backfill (if schedule provides time)
        try:
            kt = df.dropna(subset=["kickoff_ts"]).copy() if "kickoff_ts" in df.columns else pd.DataFrame()
            if kt is not None and not kt.empty:
                for r in kt.itertuples(index=False):
                    # set kickoff_ts when missing or different
                    con.execute(
                        """
                        UPDATE matches
                        SET kickoff_ts = ?
                        WHERE match_id = ?
                          AND (kickoff_ts IS NULL OR kickoff_ts IS DISTINCT FROM ?)
                        """,
                        [pd.Timestamp(r.kickoff_ts).to_pydatetime(), str(r.match_id), pd.Timestamp(r.kickoff_ts).to_pydatetime()],
                    )
        except Exception:
            pass
        if "fbref_game_id" in df.columns:
            gid_df = df.dropna(subset=["fbref_game_id"]).copy()
            for row in gid_df.itertuples(index=False):
                gid = str(getattr(row, "fbref_game_id", "") or "").strip()
                if not gid or gid in ("nan", "None"):
                    continue
                con.execute(
                    """
                    UPDATE matches
                    SET fbref_game_id = ?
                    WHERE match_id = ?
                      AND (fbref_game_id IS NULL OR TRIM(fbref_game_id) = '')
                    """,
                    [gid, str(row.match_id)],
                )
        scored = df.dropna(subset=["home_score", "away_score"]).copy()
        if scored.empty:
            sync_log("INFO", f"{league}: aucun score à synchroniser")
            return 0
        for row in scored.itertuples(index=False):
            res = con.execute(
                """
                UPDATE matches
                SET home_score = ?, away_score = ?
                WHERE match_id = ?
                  AND (home_score IS DISTINCT FROM ? OR away_score IS DISTINCT FROM ?)
                RETURNING match_id
                """,
                [
                    int(row.home_score), int(row.away_score), str(row.match_id),
                    int(row.home_score), int(row.away_score),
                ],
            ).fetchall()
            updated += len(res)

    if updated:
        refresh_match_context_features(league)
        sync_log("INFO", f"{league}: {updated} score(s) mis à jour depuis FBref")
    return updated


def sync_league_scores(league: str = "INT-World Cup") -> int:
    """Public helper — refresh scores for one league from FBref."""
    season = fbref_season_for_league(league)
    sync_log("INFO", f"Sync scores {league} {season}")
    return refresh_match_scores(league, season)


def _fetch_fbref_schedule(
    league: str,
    season: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame | None:
    cache_key = f"fbref_schedule:{league}:{season}"
    cached = _cache_get(cache_key)
    if cached is not None:
        sync_log("INFO", f"FBref cache hit for {league} {season}")
        return cached

    delay = get_settings().fbref_delay()
    try:
        import soccerdata as sd
    except ImportError:
        sync_log("WARN", "soccerdata not installed — pip install soccerdata")
        return None
    sleep_fn(delay)
    sync_log("INFO", f"Sleeping {delay}s before FBref request...")
    try:
        reader = sd.FBref(leagues=league, seasons=season)
        sleep_fn(delay)
        schedule = reader.read_schedule()
        if schedule is not None and not schedule.empty:
            _cache_set(cache_key, schedule)
        return schedule
    except Exception as exc:
        sync_log("WARN", f"FBref fetch failed for {league}: {exc}")
        return None


def _flatten_soccerdata_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten soccerdata MultiIndex columns (e.g. ('team','') → 'team')."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "_".join(str(p) for p in col if str(p)).strip("_") or str(col[0])
            for col in out.columns
        ]
    return out


def _parse_fbref_game_label(label: str) -> tuple[str | None, str, str]:
    """Parse FBref game label: '2026-06-11 Korea Republic-Czechia'."""
    m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(.+?)-(.+)$", str(label or "").strip())
    if not m:
        return None, "", ""
    return m.group(1), m.group(2).strip(), m.group(3).strip()


def _safe_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return bool(val)


def _safe_int(val: Any, default: int = 0) -> int:
    n = pd.to_numeric(val, errors="coerce")
    if pd.isna(n):
        return default
    return int(n)


def _row_num(row: pd.Series, *keys: str, default: float = 0.0) -> float:
    """Extract a numeric scalar from a soccerdata row."""
    col_keys: list[Any] = []
    for key in keys:
        col_keys.append(key)
        for col in row.index:
            if isinstance(col, tuple) and col and col[0] == key:
                col_keys.append(col)
    for k in col_keys:
        if k not in row.index:
            continue
        val = row[k]
        if isinstance(val, pd.Series):
            vv = val.dropna()
            val = vv.iloc[0] if not vv.empty else None
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        try:
            if pd.isna(val):
                continue
        except (TypeError, ValueError):
            pass
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    return default


def _fbref_player_metrics(row: pd.Series) -> dict[str, float | int]:
    """Map FBref player-match row → goals, xg, xa, sca (CDM table often lacks xG columns)."""
    goals = int(_row_num(row, "Performance_Gls", "Goals", "goals", "Gls", default=0))
    ast = int(_row_num(row, "Performance_Ast", "Assists", "Ast", default=0))
    sh = int(_row_num(row, "Performance_Sh", "Sh", default=0))
    sot = int(_row_num(row, "Performance_SoT", "SoT", default=0))
    crs = int(_row_num(row, "Performance_Crs", "Crs", default=0))

    xg = _row_num(row, "xG", "xg", "Expected_xG", "Performance_xG", default=0.0)
    if xg <= 0 and (sh or sot):
        xg = round(sh * 0.10 + sot * 0.35, 3)

    xa = _row_num(row, "xA", "xa", "Expected_xA", "Performance_xA", default=0.0)
    if xa <= 0 and ast:
        xa = round(ast * 0.28, 3)

    sca = _row_num(row, "SCA", "sca", "Performance_SCA", default=0.0)
    if sca <= 0:
        sca = float(sh + ast + crs)

    return {"goals": goals, "xg": xg, "xa": xa, "sca": sca}


def _row_cell(row: pd.Series, *keys: str, default: str = "") -> str:
    """Extract a scalar string from a soccerdata row (duplicate cols → Series)."""
    for key in keys:
        col_keys: list[Any] = [key]
        for col in row.index:
            if isinstance(col, tuple) and col and col[0] == key:
                col_keys.append(col)
        for k in col_keys:
            if k not in row.index:
                continue
            val = row[k]
            if isinstance(val, pd.Series):
                vv = val.dropna()
                val = vv.iloc[0] if not vv.empty else None
            if val is None or (isinstance(val, float) and pd.isna(val)):
                continue
            text = str(val).strip()
            if text and "dtype: str" not in text and text.lower() != "nan":
                return text
    return default


def purge_corrupted_player_logs() -> int:
    """Remove rows where team/player was corrupted by Series stringification."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        n = int(
            con.execute(
                """
                SELECT COUNT(*) FROM player_match_logs
                WHERE team LIKE '%dtype: str%'
                   OR player_name LIKE '%dtype: str%'
                """
            ).fetchone()[0]
        )
        if n:
            con.execute(
                """
                DELETE FROM player_match_logs
                WHERE team LIKE '%dtype: str%'
                   OR player_name LIKE '%dtype: str%'
                """
            )
            sync_log("INFO", f"Purge {n} lignes player_match_logs corrompues")
        return n


def purge_orphan_player_logs(league: str | None = None) -> int:
    """Remove player logs whose match_id is absent from matches (bad FBref linkage)."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        if league:
            res = con.execute(
                """
                DELETE FROM player_match_logs
                WHERE match_id NOT IN (SELECT match_id FROM matches WHERE league = ?)
                RETURNING log_id
                """,
                [league],
            ).fetchall()
        else:
            res = con.execute(
                """
                DELETE FROM player_match_logs
                WHERE match_id NOT IN (SELECT match_id FROM matches)
                RETURNING log_id
                """,
            ).fetchall()
    n = len(res)
    if n:
        sync_log("INFO", f"Purge {n} player_match_logs orphelins (match_id inconnu)")
    return n


def relink_player_logs(league: str, season: str | None = None) -> int:
    """Re-attach orphaned player logs via FBref game_id (uses soccerdata cache)."""
    season = season or fbref_season_for_league(league)
    try:
        import soccerdata as sd
    except ImportError:
        return 0

    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        gid_map = {
            str(r[1]).strip(): (str(r[0]), r[2])
            for r in con.execute(
                """
                SELECT match_id, fbref_game_id, match_date
                FROM matches
                WHERE league = ? AND fbref_game_id IS NOT NULL AND TRIM(fbref_game_id) != ''
                """,
                [league],
            ).fetchall()
            if r[1] and str(r[1]).strip() not in ("", "nan", "None")
        }
        orphans = con.execute(
            """
            SELECT log_id, player_name, team
            FROM player_match_logs p
            WHERE NOT EXISTS (
                SELECT 1 FROM matches m WHERE m.match_id = p.match_id AND m.league = ?
            )
            """,
            [league],
        ).df()

    if orphans.empty or not gid_map:
        return 0

    try:
        reader = sd.FBref(leagues=league, seasons=season)
        stats = reader.read_player_match_stats()
    except Exception as exc:
        sync_log("WARN", f"relink_player_logs: {exc}")
        return 0
    if stats is None or stats.empty:
        return 0

    df = _flatten_soccerdata_columns(stats.reset_index())
    player_gid: dict[tuple[str, str], tuple[str, Any]] = {}
    for _, r in df.iterrows():
        gid = _row_cell(r, "game_id")
        player = _row_cell(r, "player", "Player")
        team = _row_cell(r, "team", "Team")
        if not gid or not player or not team:
            continue
        game_label = _row_cell(r, "game")
        parsed_date, _, _ = _parse_fbref_game_label(game_label)
        mdate = pd.to_datetime(parsed_date).date() if parsed_date else None
        player_gid[(player, team)] = (gid, mdate)

    n = 0
    with store.connection() as con:
        for row in orphans.itertuples(index=False):
            key = (str(row.player_name), str(row.team))
            if key not in player_gid:
                continue
            gid, mdate = player_gid[key]
            if gid not in gid_map:
                continue
            new_mid, db_date = gid_map[gid]
            new_date = mdate or db_date
            new_lid = hashlib.sha256(f"{new_mid}|{row.player_name}".encode()).hexdigest()[:16]
            if new_lid != row.log_id:
                con.execute("DELETE FROM player_match_logs WHERE log_id = ?", [new_lid])
            con.execute(
                """
                UPDATE player_match_logs
                SET match_id = ?, match_date = ?, log_id = ?
                WHERE log_id = ?
                """,
                [new_mid, new_date, new_lid, row.log_id],
            )
            n += 1
    if n:
        sync_log("INFO", f"relink_player_logs: {n} lignes rattachées à {league}")
    return n


def refresh_player_log_stats(
    league: str,
    season: str | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Backfill goals/xG/xA/SCA on existing player_match_logs from cached FBref stats."""
    from pollux_markets import _normalize_team

    season = season or fbref_season_for_league(league)
    try:
        import soccerdata as sd
    except ImportError:
        return 0

    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        gid_map = {
            str(r[1]).strip(): str(r[0])
            for r in con.execute(
                """
                SELECT match_id, fbref_game_id FROM matches
                WHERE league = ? AND fbref_game_id IS NOT NULL AND TRIM(fbref_game_id) != ''
                """,
                [league],
            ).fetchall()
            if r[1] and str(r[1]).strip() not in ("", "nan", "None")
        }
        db_matches = con.execute(
            "SELECT match_id, match_date, home_team, away_team FROM matches WHERE league = ?",
            [league],
        ).df()

    norm_lookup: dict[str, str] = {}
    if not db_matches.empty:
        for row in db_matches.itertuples(index=False):
            d = str(pd.Timestamp(row.match_date).date())
            h = _normalize_team(str(row.home_team))
            a = _normalize_team(str(row.away_team))
            mid = str(row.match_id)
            norm_lookup[f"{d}|{h}|{a}"] = mid
            norm_lookup[f"{d}|{a}|{h}"] = mid

    def _resolve_mid_from_row(r: pd.Series) -> str | None:
        gid = _row_cell(r, "game_id")
        if gid and gid in gid_map:
            return gid_map[gid]
        game_label = _row_cell(r, "game")
        team = _row_cell(r, "team", "Team")
        if game_label and team:
            parsed_date, side_a, side_b = _parse_fbref_game_label(game_label)
            if parsed_date:
                nt = _normalize_team(team)
                for side, opp in ((side_a, side_b), (side_b, side_a)):
                    if _normalize_team(side) != nt:
                        continue
                    key = f"{parsed_date}|{_normalize_team(side)}|{_normalize_team(opp)}"
                    if key in norm_lookup:
                        return norm_lookup[key]
        return None

    try:
        reader = sd.FBref(leagues=league, seasons=season)
        sleep_fn(get_settings().fbref_delay())
        stats = reader.read_player_match_stats()
    except Exception as exc:
        sync_log("WARN", f"refresh_player_log_stats: {exc}")
        return 0
    if stats is None or stats.empty:
        return 0

    df = _flatten_soccerdata_columns(stats.reset_index() if isinstance(stats.index, pd.MultiIndex) else stats.copy())
    updates: list[tuple] = []
    for _, r in df.iterrows():
        player = _row_cell(r, "player", "Player")
        if not player:
            continue
        mid = _resolve_mid_from_row(r)
        if not mid:
            continue
        m = _fbref_player_metrics(r)
        updates.append((int(m["goals"]), float(m["xg"]), float(m["xa"]), float(m["sca"]), mid, player))

    if not updates:
        return 0
    n = 0
    with store.connection() as con:
        for goals, xg, xa, sca, mid, player in updates:
            res = con.execute(
                """
                UPDATE player_match_logs
                SET goals = ?, xg = ?, xa = ?, sca = ?
                WHERE match_id = ? AND player_name = ?
                RETURNING log_id
                """,
                [goals, xg, xa, sca, mid, player],
            ).fetchall()
            n += len(res)
    if n:
        sync_log("INFO", f"refresh_player_log_stats: {n} lignes mises à jour ({league})")
    return n


def matches_needing_player_logs(league: str, limit: int = 50) -> list[str]:
    """Finished matches in DB with no (valid) player logs yet."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        df = con.execute(
            """
            SELECT m.match_id
            FROM matches m
            WHERE m.league = ?
              AND m.home_score IS NOT NULL
              AND m.away_score IS NOT NULL
              AND (
                SELECT COUNT(*) FROM player_match_logs p
                WHERE p.match_id = m.match_id
                  AND p.team NOT LIKE '%dtype: str%'
              ) < 8
            ORDER BY m.match_date DESC
            LIMIT ?
            """,
            [league, limit],
        ).df()
    return [str(x) for x in df["match_id"].tolist()] if not df.empty else []


def matches_needing_fbref_details(league: str, limit: int = 100) -> list[str]:
    """Finished matches missing FBref events or lineups."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        df = con.execute(
            """
            SELECT m.match_id
            FROM matches m
            WHERE m.league = ?
              AND m.home_score IS NOT NULL
              AND m.away_score IS NOT NULL
              AND (
                (SELECT COUNT(*) FROM match_events e WHERE e.match_id = m.match_id) < 1
                OR (SELECT COUNT(*) FROM match_lineups l WHERE l.match_id = m.match_id) < 8
              )
            ORDER BY m.match_date DESC
            LIMIT ?
            """,
            [league, limit],
        ).df()
    return [str(x) for x in df["match_id"].tolist()] if not df.empty else []


def ingest_player_logs_incremental(
    league: str,
    season: str,
    match_ids: list[str] | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_new_rows: int | None = 2000,
) -> int:
    """Incremental player match logs from FBref (delta only).

    Note: FBref player stats scan every match in the season (~380 for PL).
    soccerdata caches progress — safe to Ctrl+C and resume. Expect 60+ minutes full run.
    """
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning, module="soccerdata")
    from pollux_markets import _normalize_team

    delay = get_settings().fbref_delay()
    try:
        import soccerdata as sd
    except ImportError:
        sync_log("WARN", "soccerdata not installed — pip install -e .[ingest]")
        return 0

    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        existing_logs = con.execute("SELECT log_id FROM player_match_logs").df()
        db_matches = con.execute(
            "SELECT match_id, match_date, home_team, away_team FROM matches WHERE league = ?",
            [league],
        ).df()
    existing_ids = set(existing_logs["log_id"].tolist()) if not existing_logs.empty else set()

    sync_log(
        "INFO",
        f"Player logs ingest {league} {season} — FBref full scan (cached). max_new_rows={max_new_rows}",
    )
    sleep_fn(delay)
    sync_log("INFO", f"Sleeping {delay}s before FBref player stats request...")
    try:
        reader = sd.FBref(leagues=league, seasons=season)
        sleep_fn(delay)
        stats = reader.read_player_match_stats()
    except KeyboardInterrupt:
        sync_log("WARN", "Player logs ingest interrupted — soccerdata cache preserved, re-run to resume")
        raise
    except Exception as exc:
        sync_log("WARN", f"Player stats fetch failed: {exc}")
        return 0

    if stats is None or stats.empty:
        return 0

    df = _flatten_soccerdata_columns(stats.reset_index() if isinstance(stats.index, pd.MultiIndex) else stats.copy())
    purge_corrupted_player_logs()
    priority_mids = set(matches_needing_player_logs(league, limit=72))
    if match_ids:
        priority_mids |= set(match_ids)

    match_lookup: dict[str, str] = {}
    norm_lookup: dict[str, str] = {}
    gid_lookup: dict[str, tuple[str, Any]] = {}
    if not db_matches.empty:
        with store.connection() as con:
            gid_rows = con.execute(
                """
                SELECT match_id, match_date, fbref_game_id
                FROM matches
                WHERE league = ? AND fbref_game_id IS NOT NULL AND TRIM(fbref_game_id) != ''
                """,
                [league],
            ).df()
        for row in gid_rows.itertuples(index=False):
            gid = str(row.fbref_game_id).strip()
            if gid:
                gid_lookup[gid] = (str(row.match_id), row.match_date)
        for row in db_matches.itertuples(index=False):
            d = str(pd.Timestamp(row.match_date).date())
            h = _normalize_team(str(row.home_team))
            a = _normalize_team(str(row.away_team))
            mid = str(row.match_id)
            match_lookup[f"{d}|{h}|{a}"] = mid
            match_lookup[f"{d}|{a}|{h}"] = mid
            norm_lookup[f"{d}|{h}|{a}"] = mid
            norm_lookup[f"{d}|{a}|{h}"] = mid

    def _resolve_mid(mdate: Any, team: str, opponent: str) -> str:
        d = str(pd.Timestamp(mdate).date())
        t = _normalize_team(team)
        o = _normalize_team(opponent)
        key = f"{d}|{t}|{o}"
        if key in norm_lookup:
            return norm_lookup[key]
        rev = f"{d}|{o}|{t}"
        if rev in norm_lookup:
            return norm_lookup[rev]
        return make_match_id(d, team, opponent, league)

    def _resolve_mid_from_row(r: pd.Series) -> tuple[str, Any]:
        gid = _row_cell(r, "game_id")
        if gid and gid in gid_lookup:
            mid, mdate = gid_lookup[gid]
            return mid, mdate

        game_label = _row_cell(r, "game")
        team = _row_cell(r, "team", "Team")
        if game_label and team:
            parsed_date, side_a, side_b = _parse_fbref_game_label(game_label)
            if parsed_date:
                nt = _normalize_team(team)
                for side, opp in ((side_a, side_b), (side_b, side_a)):
                    if _normalize_team(side) != nt:
                        continue
                    key = f"{parsed_date}|{_normalize_team(side)}|{_normalize_team(opp)}"
                    if key in norm_lookup:
                        return norm_lookup[key], pd.to_datetime(parsed_date).date()
                    rev = f"{parsed_date}|{_normalize_team(opp)}|{_normalize_team(side)}"
                    if rev in norm_lookup:
                        return norm_lookup[rev], pd.to_datetime(parsed_date).date()

        mdate = pd.to_datetime(_scalar(r.get("date", r.get("Date", "2000-01-01")))).date()
        opponent = _row_cell(r, "opponent", "Opponent", "opp", "Opp", default="unknown")
        return _resolve_mid(mdate, team or "", opponent), mdate

    pending: list[dict[str, Any]] = []
    priority_pending: list[dict[str, Any]] = []

    def _scalar(v: Any) -> Any:
        if isinstance(v, pd.Series):
            vv = v.dropna()
            return vv.iloc[0] if not vv.empty else None
        return v

    for _, r in df.iterrows():
        player = _row_cell(r, "player", "Player")
        team = _row_cell(r, "team", "Team")
        if not player or not team:
            continue
        mid, mdate = _resolve_mid_from_row(r)
        if match_ids and mid not in match_ids and mid not in priority_mids:
            continue
        lid = hashlib.sha256(f"{mid}|{player}".encode()).hexdigest()[:16]
        if lid in existing_ids:
            continue
        minutes = int(_row_num(r, "min", "Minutes", default=0))
        metrics = _fbref_player_metrics(r)
        pos = normalize_player_position(_row_cell(r, "position", "Pos", "pos"))
        payload = {
            "log_id": lid,
            "match_id": mid,
            "match_date": mdate,
            "player_name": player,
            "team": team,
            "minutes": minutes,
            "goals": int(metrics["goals"]),
            "xg": float(metrics["xg"]),
            "xa": float(metrics["xa"]),
            "sca": float(metrics["sca"]),
            "is_penalty_taker": False,
            "position": pos or None,
        }
        if mid in priority_mids:
            priority_pending.append(payload)
        else:
            pending.append(payload)

    rows = (priority_pending + pending)[: max_new_rows or 10_000]
    if not rows:
        sync_log("INFO", "No new player logs to insert")
        return 0
    out = pd.DataFrame(rows)
    with store.connection() as con:
        con.register("_p", out)
        con.execute(
            """
            INSERT OR REPLACE INTO player_match_logs (
                log_id, match_id, match_date, player_name, team,
                minutes, goals, xg, xa, sca, is_penalty_taker, position, ingested_at
            )
            SELECT log_id, match_id, match_date, player_name, team,
                   minutes, goals, xg, xa, sca, CAST(is_penalty_taker AS BOOLEAN),
                   position, CAST(CURRENT_TIMESTAMP AS TIMESTAMP)
            FROM _p
            """
        )
    sync_log("INFO", f"Ingested {len(out)} new player match logs (xG/xA/SCA)")
    return len(out)


# ---------------------------------------------------------------------------
# Auto-update radar
# ---------------------------------------------------------------------------


def fbref_season_for_league(league: str, when: datetime | None = None) -> str:
    """Season code for soccerdata FBref (international = year, clubs = 2526)."""
    when = when or datetime.now(timezone.utc)
    if league.startswith("INT-"):
        return str(when.year)
    return fbref_season_label(when)


def fbref_season_label(when: datetime | None = None) -> str:
    """FBref season code e.g. 2526 for 2025-26 (Aug-Jul)."""
    when = when or datetime.now(timezone.utc)
    y = when.year
    if when.month < 8:
        start, end = y - 1, y
    else:
        start, end = y, y + 1
    return f"{str(start)[-2:]}{str(end)[-2:]}"


def auto_update(
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    schedule_fetcher: Callable[[str, str], pd.DataFrame] | None = None,
) -> dict[str, int]:
    """On startup: ingest incremental FBref deltas for configured leagues."""
    cfg = ENGINE_CONFIG
    leagues = cfg.get("fbref_leagues", ["ENG-Premier League"])
    results: dict[str, int] = {}
    sync_log("INFO", "Auto-update radar started")
    for league in leagues:
        try:
            season = fbref_season_for_league(league)
            n = ingest_matches_incremental(
                league, season, sleep_fn=sleep_fn, schedule_fetcher=schedule_fetcher
            )
            results[league] = n
        except Exception as exc:
            sync_log("WARN", f"Auto-update failed for {league}: {exc}")
            results[league] = 0
    sync_log("INFO", f"Auto-update complete: {results}")
    return results


# ---------------------------------------------------------------------------
# Fatigue & referee context (killer features)
# ---------------------------------------------------------------------------


def compute_rest_days(matches: pd.DataFrame) -> pd.DataFrame:
    """Per-match rest days since each team's previous official fixture."""
    df = matches.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values("match_date")
    last_seen: dict[str, pd.Timestamp] = {}
    home_rest, away_rest = [], []

    for row in df.itertuples(index=False):
        md = pd.Timestamp(row.match_date)
        h, a = row.home_team, row.away_team
        hr = (md - last_seen[h]).days if h in last_seen else 7
        ar = (md - last_seen[a]).days if a in last_seen else 7
        home_rest.append(int(max(0, hr)))
        away_rest.append(int(max(0, ar)))
        last_seen[h] = md
        last_seen[a] = md

    df["home_rest_days"] = home_rest
    df["away_rest_days"] = away_rest
    df["rest_differential"] = df["home_rest_days"] - df["away_rest_days"]
    return df


def compute_referee_stats(matches: pd.DataFrame) -> pd.DataFrame:
    """Rolling referee penalty/card rates (strictly pre-match, no leakage)."""
    df = matches.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values("match_date")

    if "referee" not in df.columns:
        df["referee"] = None
    if "penalties_home" not in df.columns:
        df["penalties_home"] = 0
        df["penalties_away"] = 0
    if "cards_home" not in df.columns:
        df["cards_home"] = 0
        df["cards_away"] = 0

    ref_history: dict[str, list[tuple[float, float]]] = {}
    pen_rates, card_rates = [], []

    for row in df.itertuples(index=False):
        ref = getattr(row, "referee", None) or "unknown"
        hist = ref_history.get(ref, [])
        if hist:
            pen_rates.append(float(np.mean([h[0] for h in hist])))
            card_rates.append(float(np.mean([h[1] for h in hist])))
        else:
            pen_rates.append(0.15)
            card_rates.append(3.5)

        pens = float(getattr(row, "penalties_home", 0) + getattr(row, "penalties_away", 0))
        cards = float(getattr(row, "cards_home", 0) + getattr(row, "cards_away", 0))
        hist.append((pens, cards))
        ref_history[ref] = hist[-20:]

    df["referee_pen_rate"] = pen_rates
    df["referee_card_rate"] = card_rates
    return df


def enrich_match_context(matches: pd.DataFrame) -> pd.DataFrame:
    """Add fatigue + referee columns for modeling."""
    out = compute_rest_days(matches)
    out = compute_referee_stats(out)
    return out


def refresh_match_context_features(league: str | None = None) -> int:
    """Recompute rest_differential and referee rolling stats for stored matches."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        if league:
            df = con.execute("SELECT * FROM matches WHERE league = ? ORDER BY match_date", [league]).df()
        else:
            df = con.execute("SELECT * FROM matches ORDER BY match_date").df()
    if df.empty:
        return 0
    enriched = enrich_match_context(df)
    upd_cols = [
        "match_id", "referee", "home_rest_days", "away_rest_days",
        "rest_differential", "referee_pen_rate", "referee_card_rate",
    ]
    upd = enriched[upd_cols].copy()
    with store.connection() as con:
        con.register("_ctx", upd)
        con.execute(
            """
            UPDATE matches SET
                referee = _ctx.referee,
                home_rest_days = _ctx.home_rest_days,
                away_rest_days = _ctx.away_rest_days,
                rest_differential = _ctx.rest_differential,
                referee_pen_rate = _ctx.referee_pen_rate,
                referee_card_rate = _ctx.referee_card_rate
            FROM _ctx
            WHERE matches.match_id = _ctx.match_id
            """
        )
    sync_log("INFO", f"Refreshed context features for {len(upd)} matches")
    return len(upd)


# ---------------------------------------------------------------------------
# UI / dashboard queries
# ---------------------------------------------------------------------------


def _weather_snapshot_usable(temp: Any, precip: Any, wind: Any) -> bool:
    """Reject empty or all-zero placeholders stored by mistake."""
    if temp is None:
        return False
    try:
        t = float(temp)
    except (TypeError, ValueError):
        return False
    p = float(precip or 0)
    w = float(wind or 0)
    if t == 0.0 and p == 0.0 and w == 0.0:
        return False
    return True


def get_weather_for_match(match_id: str) -> dict[str, Any]:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            """
            SELECT temperature_c, precipitation_mm, wind_speed_kmh, venue
            FROM weather_snapshots WHERE match_id = ?
            ORDER BY captured_at DESC LIMIT 1
            """,
            [match_id],
        ).fetchone()
    if not row or not _weather_snapshot_usable(row[0], row[1], row[2]):
        return {
            "temperature_c": None,
            "precipitation_mm": None,
            "wind_speed_kmh": None,
            "venue": (row[3] if row else None) or "—",
            "available": False,
        }
    return {
        "temperature_c": row[0],
        "precipitation_mm": row[1],
        "wind_speed_kmh": row[2],
        "venue": row[3] or "—",
        "available": True,
    }


def ensure_weather_for_match(
    match_id: str,
    venue: str | None,
    kickoff: datetime,
) -> dict[str, Any]:
    """Fetch Open-Meteo once if no snapshot exists."""
    wx = get_weather_for_match(match_id)
    if wx.get("available"):
        return wx
    clean = str(venue or "").strip()
    if not clean or clean in {"—", "-", "nan"}:
        return {**wx, "available": False}
    try:
        return {**attach_weather_to_match(match_id, clean, kickoff), "available": True}
    except Exception as exc:
        sync_log("WARN", f"Weather fetch failed for {match_id}: {exc}")
        return {**wx, "available": False}


WC_EDITION_HISTORY: list[dict[str, Any]] = [
    {"year": 2022, "host": "Qatar", "winner": "Argentina", "runner_up": "France", "score": "3-3 (4-2 t.a.b.)", "goals": 172},
    {"year": 2018, "host": "Russia", "winner": "France", "runner_up": "Croatia", "score": "4-2", "goals": 169},
    {"year": 2014, "host": "Brazil", "winner": "Germany", "runner_up": "Argentina", "score": "1-0", "goals": 171},
    {"year": 2010, "host": "South Africa", "winner": "Spain", "runner_up": "Netherlands", "score": "1-0", "goals": 145},
    {"year": 2006, "host": "Germany", "winner": "Italy", "runner_up": "France", "score": "1-1 (5-3 t.a.b.)", "goals": 147},
    {"year": 2002, "host": "Japan / South Korea", "winner": "Brazil", "runner_up": "Germany", "score": "2-0", "goals": 161},
    {"year": 1998, "host": "France", "winner": "France", "runner_up": "Brazil", "score": "3-0", "goals": 171},
]


def count_past_matches_missing_scores(league: str = "INT-World Cup") -> int:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            """
            SELECT COUNT(*) FROM matches
            WHERE league = ?
              AND (home_score IS NULL OR away_score IS NULL)
              AND (
                match_date < CURRENT_DATE
                OR (kickoff_ts IS NOT NULL AND kickoff_ts < NOW() - INTERVAL '3 hours')
              )
            """,
            [league],
        ).fetchone()
    return int(row[0] or 0) if row else 0


def list_recent_matches(
    limit: int = 30,
    *,
    league: str | None = None,
    competition: str | None = None,
) -> pd.DataFrame:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        where = []
        params: list[Any] = []
        if league:
            where.append("league = ?")
            params.append(league)
        if competition:
            where.append("competition = ?")
            params.append(competition)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        params.append(limit)
        return con.execute(
            f"SELECT * FROM matches {clause} ORDER BY match_date DESC LIMIT ?",
            params,
        ).df()


def infer_world_cup_groups(matches_df: pd.DataFrame) -> dict[str, str]:
    """Groupes A–L : tirage officiel FIFA 2026, puis fallback adversaires de poule."""
    gs = matches_df[
        matches_df["league"].astype(str).str.contains("World Cup", case=False, na=False)
        & (~matches_df["is_knockout"].fillna(False))
    ]
    if gs.empty:
        return {}

    db_teams: set[str] = set()
    for row in gs.itertuples(index=False):
        db_teams.add(str(row.home_team))
        db_teams.add(str(row.away_team))

    groups: dict[str, str] = {}
    for label, official in WC2026_OFFICIAL_GROUPS.items():
        for canon in official:
            db_name = _wc_team_in_db(canon, db_teams)
            if db_name:
                groups[db_name] = label

    remaining = db_teams - set(groups.keys())
    if remaining:
        groups.update(
            _infer_wc_groups_from_fixtures(gs, remaining, used_labels=set(groups.values())),
        )
    return groups


def get_next_opponents(
    team: str,
    from_date: date | str,
    *,
    league: str | None = None,
    competition: str | None = None,
    limit: int = 3,
) -> list[dict[str, str]]:
    """Upcoming fixtures for a team after from_date."""
    store = DataStore()
    store.init_schema()
    cutoff = pd.Timestamp(from_date).date()
    where = ["match_date > ?", "(home_team = ? OR away_team = ?)"]
    params: list[Any] = [cutoff, team, team]
    if league:
        where.append("league = ?")
        params.append(league)
    if competition:
        where.append("competition = ?")
        params.append(competition)
    params.append(limit)
    with store.connection() as con:
        df = con.execute(
            f"""
            SELECT match_date, home_team, away_team, venue, league
            FROM matches
            WHERE {" AND ".join(where)}
            ORDER BY match_date ASC
            LIMIT ?
            """,
            params,
        ).df()
    out: list[dict[str, str]] = []
    for row in df.itertuples(index=False):
        opp = row.away_team if row.home_team == team else row.home_team
        ha = "H" if row.home_team == team else "A"
        out.append({
            "date": str(row.match_date)[:10],
            "opponent": str(opp),
            "home_away": ha,
            "venue": str(row.venue or "—"),
        })
    return out


def get_team_recent_matches(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
    limit: int = 5,
    before_date: date | str | None = None,
    after_date: date | str | None = None,
) -> pd.DataFrame:
    """Past or future fixtures for a team (with scores when played)."""
    store = DataStore()
    store.init_schema()
    where = ["(home_team = ? OR away_team = ?)"]
    params: list[Any] = [team, team]
    if league:
        where.append("league = ?")
        params.append(league)
    if competition:
        where.append("competition = ?")
        params.append(competition)
    if before_date is not None:
        where.append("match_date < ?")
        params.append(pd.Timestamp(before_date).date())
    if after_date is not None:
        where.append("match_date > ?")
        params.append(pd.Timestamp(after_date).date())
    order = "DESC" if before_date is not None or after_date is None else "ASC"
    params.append(limit)
    with store.connection() as con:
        return con.execute(
            f"""
            SELECT match_id, match_date, home_team, away_team, home_score, away_score, venue, league
            FROM matches
            WHERE {" AND ".join(where)}
            ORDER BY match_date {order}
            LIMIT ?
            """,
            params,
        ).df()


def get_match_player_logs(
    match_id: str,
    *,
    home_team: str | None = None,
    away_team: str | None = None,
    match_date: str | None = None,
) -> pd.DataFrame:
    from pollux_markets import _normalize_team

    store = DataStore()
    store.init_schema()
    cols = "player_name, team, minutes, goals, xg, xa, sca, is_penalty_taker"

    def _filter_teams(df: pd.DataFrame, h: str, a: str) -> pd.DataFrame:
        if df.empty:
            return df
        nh, na = _normalize_team(h), _normalize_team(a)
        mask = df["team"].astype(str).map(_normalize_team).isin({nh, na})
        out = df[mask]
        return out if not out.empty else df

    with store.connection() as con:
        df = con.execute(
            f"SELECT {cols} FROM player_match_logs WHERE match_id = ? ORDER BY minutes DESC, goals DESC",
            [match_id],
        ).df()
        if not df.empty:
            return df
        if home_team and away_team and match_date:
            d = str(pd.Timestamp(match_date).date())
            df = con.execute(
                f"""
                SELECT {cols} FROM player_match_logs
                WHERE match_date = ? AND team IN (?, ?)
                  AND match_id IN (
                    SELECT match_id FROM matches
                    WHERE match_date = ? AND home_team = ? AND away_team = ?
                  )
                ORDER BY minutes DESC, goals DESC
                """,
                [d, home_team, away_team, d, home_team, away_team],
            ).df()
            if not df.empty:
                return df
            df = con.execute(
                f"""
                SELECT {cols} FROM player_match_logs
                WHERE match_date = ? AND team IN (?, ?)
                ORDER BY minutes DESC, goals DESC
                """,
                [d, home_team, away_team],
            ).df()
            if not df.empty:
                return _filter_teams(df, home_team, away_team)
            df = con.execute(
                f"""
                SELECT {cols} FROM player_match_logs p
                JOIN matches m ON m.match_id = p.match_id
                WHERE m.match_date = ?
                ORDER BY minutes DESC, goals DESC
                """,
                [d],
            ).df()
            if not df.empty:
                return _filter_teams(df, home_team, away_team)
    return pd.DataFrame()


def get_team_top_players(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
    limit: int = 8,
) -> pd.DataFrame:
    """Aggregate player stats for a team within a competition."""
    from pollux_markets import _normalize_team

    store = DataStore()
    store.init_schema()
    nt = _normalize_team(team)
    where = ["p.team NOT LIKE '%dtype: str%'"]
    params: list[Any] = []
    if league:
        where.append("m.league = ?")
        params.append(league)
    if competition:
        where.append("m.competition = ?")
        params.append(competition)
    params.append(max(limit * 4, 32))
    with store.connection() as con:
        df = con.execute(
            f"""
            SELECT
                p.player_name,
                p.team,
                COUNT(*) AS appearances,
                SUM(p.goals) AS goals,
                SUM(p.minutes) AS minutes,
                ROUND(AVG(p.xg), 3) AS avg_xg
            FROM player_match_logs p
            JOIN matches m ON m.match_id = p.match_id
            WHERE {" AND ".join(where)}
            GROUP BY p.player_name, p.team
            ORDER BY goals DESC, avg_xg DESC, minutes DESC
            LIMIT ?
            """,
            params,
        ).df()
    if df.empty:
        return df
    df = df[df["team"].astype(str).map(_normalize_team) == nt]
    return df.head(limit)


def sync_fbref_game_ids(league: str, season: str | None = None) -> int:
    """Backfill matches.fbref_game_id depuis le calendrier FBref (cache soccerdata)."""
    season = season or fbref_season_for_league(league)
    raw = _fetch_fbref_schedule(league, season, sleep_fn=time.sleep)
    if raw is None or raw.empty:
        return 0
    df = _normalize_fbref_schedule(raw, league)
    if "fbref_game_id" not in df.columns:
        return 0
    n = 0
    store = DataStore()
    with store.connection() as con:
        for row in df.dropna(subset=["fbref_game_id"]).itertuples(index=False):
            gid = str(row.fbref_game_id).strip()
            if not gid or gid in ("nan", "None"):
                continue
            res = con.execute(
                """
                UPDATE matches
                SET fbref_game_id = ?
                WHERE match_id = ?
                  AND (fbref_game_id IS NULL OR TRIM(fbref_game_id) = '')
                RETURNING match_id
                """,
                [gid, str(row.match_id)],
            ).fetchall()
            n += len(res)
    if n:
        sync_log("INFO", f"{league}: {n} fbref_game_id liés depuis le calendrier")
    return n


def resolve_fbref_game_id(
    home_team: str,
    away_team: str,
    match_date: str,
    league: str = "INT-World Cup",
    season: str | None = None,
    *,
    match_id: str | None = None,
) -> str | None:
    """Map internal match to FBref game_id via DB ou calendrier cache."""
    if match_id:
        store = DataStore()
        with store.connection() as con:
            row = con.execute(
                "SELECT fbref_game_id FROM matches WHERE match_id = ?",
                [match_id],
            ).fetchone()
            if row and row[0] and str(row[0]).strip() not in ("", "nan", "None"):
                return str(row[0]).strip()

    from pollux_markets import _team_name_match_score

    try:
        import soccerdata as sd
    except ImportError:
        return None
    season = season or fbref_season_for_league(league)
    try:
        reader = sd.FBref(leagues=league, seasons=season)
        sched = reader.read_schedule(force_cache=True).reset_index()
    except Exception as exc:
        sync_log("WARN", f"FBref schedule for game_id: {exc}")
        return None
    if sched.empty:
        return None
    target = str(pd.Timestamp(match_date).date())
    best_gid, best_score = None, 0
    for row in sched.itertuples(index=False):
        raw_date = getattr(row, "date", None) or getattr(row, "Date", None) or getattr(row, "match_date", None)
        if raw_date is None:
            continue
        if str(pd.Timestamp(raw_date).date()) != target:
            continue
        h = str(getattr(row, "home_team", None) or getattr(row, "home", "") or "")
        a = str(getattr(row, "away_team", None) or getattr(row, "away", "") or "")
        score = _team_name_match_score(home_team, h) + _team_name_match_score(away_team, a)
        if score > best_score:
            best_score = score
            best_gid = str(getattr(row, "game_id", "") or getattr(row, "game", "") or "")
    if best_score < 12 or not best_gid or best_gid in ("nan", "None", ""):
        return None
    store = DataStore()
    with store.connection() as con:
        con.execute(
            """
            UPDATE matches SET fbref_game_id = ?
            WHERE home_team = ? AND away_team = ? AND match_date = ?
            """,
            [best_gid, home_team, away_team, target],
        )
    return best_gid


def ingest_match_fbref_details(match_id: str) -> dict[str, int]:
    """Fetch lineups + events from FBref for a finished match."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            "SELECT home_team, away_team, match_date, league, fbref_game_id, home_score FROM matches WHERE match_id = ?",
            [match_id],
        ).fetchone()
    if not row or row[5] is None:
        return {"events": 0, "lineups": 0}
    home, away, mdate, league, gid, _ = row
    league = league or "INT-World Cup"
    if not gid:
        gid = resolve_fbref_game_id(
            str(home), str(away), str(mdate), str(league), match_id=match_id,
        )
    if not gid:
        return {"events": 0, "lineups": 0}
    try:
        import soccerdata as sd
    except ImportError:
        return {"events": 0, "lineups": 0}
    season = fbref_season_for_league(str(league))
    reader = sd.FBref(leagues=str(league), seasons=season)
    n_events = n_lineups = 0
    try:
        ev = reader.read_events(match_id=str(gid), force_cache=True)
        if ev is not None and not ev.empty:
            ev = ev.reset_index() if isinstance(ev.index, pd.MultiIndex) else ev.copy()
            rows = []
            for i, r in ev.iterrows():
                eid = hashlib.sha256(f"{match_id}|{i}|{r.get('player1','')}".encode()).hexdigest()[:16]
                rows.append({
                    "event_id": eid,
                    "match_id": match_id,
                    "fbref_game_id": gid,
                    "team": str(r.get("team", "")),
                    "minute": str(r.get("minute", "")),
                    "score": str(r.get("score", "")),
                    "player1": str(r.get("player1", "")),
                    "player2": str(r.get("player2", "") or ""),
                    "event_type": str(r.get("event_type", "")),
                })
            if rows:
                out = pd.DataFrame(rows)
                with store.connection() as con:
                    con.register("_ev", out)
                    con.execute(
                        """
                        INSERT OR REPLACE INTO match_events
                        SELECT event_id, match_id, fbref_game_id, team, minute, score,
                               player1, player2, event_type FROM _ev
                        """
                    )
                n_events = len(rows)
    except Exception as exc:
        sync_log("WARN", f"FBref events {match_id}: {exc}")
    try:
        lu = reader.read_lineup(match_id=str(gid), force_cache=True)
        if lu is not None and not lu.empty:
            lu = _flatten_soccerdata_columns(lu.reset_index() if isinstance(lu.index, pd.MultiIndex) else lu.copy())
            rows = []
            for i, r in lu.iterrows():
                pname = _row_cell(r, "player", "Player")
                if not pname or pname == "Bench":
                    continue
                lid = hashlib.sha256(f"{match_id}|{pname}|{r.get('team','')}".encode()).hexdigest()[:16]
                rows.append({
                    "lineup_id": lid,
                    "match_id": match_id,
                    "fbref_game_id": gid,
                    "team": _row_cell(r, "team", "Team"),
                    "player_name": pname,
                    "jersey_number": _safe_int(r.get("jersey_number", 0)),
                    "position": normalize_player_position(_row_cell(r, "position", "Pos")) or None,
                    "is_starter": _safe_bool(r.get("is_starter", pd.NA), default=True),
                    "minutes": _safe_int(r.get("minutes_played", r.get("Min", 0))),
                })
            if rows:
                out = pd.DataFrame(rows)
                with store.connection() as con:
                    con.register("_lu", out)
                    con.execute(
                        """
                        INSERT OR REPLACE INTO match_lineups
                        SELECT lineup_id, match_id, fbref_game_id, team, player_name,
                               jersey_number, position, is_starter, minutes FROM _lu
                        """
                    )
                n_lineups = len(rows)
    except Exception as exc:
        sync_log("WARN", f"FBref lineup {match_id}: {exc}")
    if n_events or n_lineups:
        sync_log("INFO", f"FBref détail match {match_id}: {n_events} events, {n_lineups} lineup rows")
    return {"events": n_events, "lineups": n_lineups}


def get_match_events(match_id: str) -> pd.DataFrame:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        df = con.execute(
            """
            SELECT team, minute, score, player1, player2, event_type
            FROM match_events WHERE match_id = ?
            ORDER BY minute
            """,
            [match_id],
        ).df()
    return df


def get_match_lineups(match_id: str) -> pd.DataFrame:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        return con.execute(
            """
            SELECT team, player_name, jersey_number, position, is_starter, minutes
            FROM match_lineups WHERE match_id = ?
            ORDER BY is_starter DESC, minutes DESC, jersey_number
            """,
            [match_id],
        ).df()


def get_tournament_highlights(
    league: str = "INT-World Cup",
    *,
    top_scorers: int = 5,
    top_scorelines: int = 5,
) -> dict[str, pd.DataFrame]:
    """Top buteurs CDM + plus gros écarts de score."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        scorers = con.execute(
            """
            SELECT p.player_name, p.team, SUM(p.goals) AS goals,
                   SUM(p.minutes) AS minutes, ROUND(SUM(p.xg), 2) AS xg
            FROM player_match_logs p
            JOIN matches m ON m.match_id = p.match_id
            WHERE m.league = ? AND p.team NOT LIKE '%dtype: str%'
            GROUP BY p.player_name, p.team
            HAVING SUM(p.goals) > 0
            ORDER BY goals DESC, xg DESC
            LIMIT ?
            """,
            [league, top_scorers],
        ).df()
        scorelines = con.execute(
            """
            SELECT home_team, away_team, match_date,
                   home_score, away_score,
                   ABS(home_score - away_score) AS margin,
                   home_score + away_score AS total_goals
            FROM matches
            WHERE league = ? AND home_score IS NOT NULL
            ORDER BY margin DESC, total_goals DESC
            LIMIT ?
            """,
            [league, top_scorelines],
        ).df()
    return {"top_scorers": scorers, "biggest_wins": scorelines}


def get_data_coverage(league: str = "INT-World Cup") -> dict[str, Any]:
    """Synthèse couverture données pour audit / UI."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        played = int(
            con.execute(
                """
                SELECT COUNT(*) FROM matches
                WHERE league = ? AND home_score IS NOT NULL
                """,
                [league],
            ).fetchone()[0]
        )
        with_logs = int(
            con.execute(
                """
                SELECT COUNT(*) FROM (
                  SELECT m.match_id FROM matches m
                  JOIN player_match_logs p ON p.match_id = m.match_id
                  WHERE m.league = ?
                    AND m.home_score IS NOT NULL
                    AND p.team NOT LIKE '%dtype: str%'
                  GROUP BY m.match_id
                  HAVING COUNT(p.log_id) >= 8
                ) t
                """,
                [league],
            ).fetchone()[0]
        )
        corrupt = int(
            con.execute(
                "SELECT COUNT(*) FROM player_match_logs WHERE team LIKE '%dtype: str%'"
            ).fetchone()[0]
        )
        events_matches = int(
            con.execute("SELECT COUNT(DISTINCT match_id) FROM match_events").fetchone()[0]
        )
        lineup_matches = int(
            con.execute("SELECT COUNT(DISTINCT match_id) FROM match_lineups").fetchone()[0]
        )
        with_gid = int(
            con.execute(
                """
                SELECT COUNT(*) FROM matches
                WHERE league = ? AND fbref_game_id IS NOT NULL AND TRIM(fbref_game_id) != ''
                """,
                [league],
            ).fetchone()[0]
        )
        odds_matches = int(
            con.execute("SELECT COUNT(DISTINCT match_id) FROM odds_snapshots").fetchone()[0]
        )
    need = len(matches_needing_player_logs(league, limit=200))
    return {
        "league": league,
        "matches_played": played,
        "matches_with_player_logs": with_logs,
        "matches_needing_player_logs": need,
        "corrupt_player_rows": corrupt,
        "matches_with_events": events_matches,
        "matches_with_lineups": lineup_matches,
        "matches_with_fbref_gid": with_gid,
        "matches_with_odds_snapshots": odds_matches,
        "player_log_coverage_pct": round(100.0 * with_logs / played, 1) if played else 0.0,
    }


def backfill_cdm_data(
    *,
    player_batch: int = 500,
    match_details: bool = True,
    league: str = "INT-World Cup",
) -> dict[str, Any]:
    """One-shot loader: purge bad logs, ingest players, FBref events/lineups."""
    from pollux_sync import quick_fbref_sync

    out: dict[str, Any] = {
        "purged": purge_corrupted_player_logs() + purge_orphan_player_logs(league),
    }
    season = fbref_season_for_league(league)
    out["fbref"] = quick_fbref_sync("cdm", league)
    out["fbref_game_ids"] = sync_fbref_game_ids(league, season)
    out["players_ingested"] = ingest_player_logs_incremental(
        league, season, max_new_rows=player_batch
    )
    out["player_stats_refreshed"] = refresh_player_log_stats(league, season)
    if match_details:
        details = []
        for mid in matches_needing_fbref_details(league, limit=20):
            details.append(ingest_match_fbref_details(mid))
        out["match_details"] = details
    return out


def parse_formation_lines(formation: str) -> list[int]:
    """Return outfield line counts + implicit GK, e.g. '4-3-3' -> [1, 4, 3, 3]."""
    nums = [int(x) for x in re.findall(r"\d+", str(formation or ""))]
    if not nums or sum(nums) != 10:
        return [1, 4, 3, 3]
    return [1] + nums


def get_team_usual_formation(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
    limit: int = 8,
) -> str:
    """Most frequent formation for a team from stored match rows."""
    store = DataStore()
    store.init_schema()
    where = ["(home_team = ? OR away_team = ?)"]
    params: list[Any] = [team, team]
    if league:
        where.append("league = ?")
        params.append(league)
    if competition:
        where.append("competition = ?")
        params.append(competition)
    params.append(limit)
    with store.connection() as con:
        rows = con.execute(
            f"""
            SELECT formation_home, formation_away, home_team, away_team
            FROM matches
            WHERE {" AND ".join(where)}
              AND (formation_home IS NOT NULL OR formation_away IS NOT NULL)
            ORDER BY match_date DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    counts: dict[str, int] = {}
    for fh, fa, ht, at in rows:
        if str(ht) == team and fh and str(fh).strip() not in {"", "—", "None"}:
            fmt = str(fh).strip()
            counts[fmt] = counts.get(fmt, 0) + 1
        if str(at) == team and fa and str(fa).strip() not in {"", "—", "None"}:
            fmt = str(fa).strip()
            counts[fmt] = counts.get(fmt, 0) + 1
    if counts:
        return max(counts, key=counts.get)
    return default_formation_for_team(team)


def get_team_form_summary(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Recent finished-match form: W-D-L, goals, points."""
    past = get_team_recent_matches(
        team, league=league, competition=competition, limit=limit, before_date=date.today() + timedelta(days=1),
    )
    w = d = l = gf = ga = 0
    for r in past.itertuples(index=False):
        if pd.isna(r.home_score) or pd.isna(r.away_score):
            continue
        hs, aws = int(r.home_score), int(r.away_score)
        if r.home_team == team:
            gf += hs
            ga += aws
            if hs > aws:
                w += 1
            elif hs == aws:
                d += 1
            else:
                l += 1
        else:
            gf += aws
            ga += hs
            if aws > hs:
                w += 1
            elif aws == hs:
                d += 1
            else:
                l += 1
    played = w + d + l
    pts = w * 3 + d
    form_chars: list[str] = []
    for r in past.itertuples(index=False):
        if pd.isna(r.home_score) or pd.isna(r.away_score):
            continue
        hs, aws = int(r.home_score), int(r.away_score)
        if r.home_team == team:
            form_chars.append("W" if hs > aws else "D" if hs == aws else "L")
        else:
            form_chars.append("W" if aws > hs else "D" if aws == hs else "L")
    return {
        "played": played,
        "won": w,
        "drawn": d,
        "lost": l,
        "goals_for": gf,
        "goals_against": ga,
        "goal_diff": gf - ga,
        "points": pts,
        "form_str": "".join(form_chars[:5]),
    }


def get_team_squad_profile(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
    limit: int = 23,
) -> pd.DataFrame:
    """Full squad with per-90 attacking metrics for FIFA-style cards."""
    store = DataStore()
    store.init_schema()
    where = ["p.team = ?"]
    params: list[Any] = [team]
    if league:
        where.append("m.league = ?")
        params.append(league)
    if competition:
        where.append("m.competition = ?")
        params.append(competition)
    params.append(limit)
    with store.connection() as con:
        df = con.execute(
            f"""
            WITH pos_agg AS (
                SELECT player_name, team, position,
                       SUM(COALESCE(minutes, 0)) AS pos_mins,
                       COUNT(*) AS pos_n
                FROM match_lineups
                WHERE position IS NOT NULL AND TRIM(position) <> ''
                GROUP BY player_name, team, position
            ),
            pos_best AS (
                SELECT player_name, team, position,
                       ROW_NUMBER() OVER (
                           PARTITION BY player_name, team
                           ORDER BY pos_mins DESC, pos_n DESC
                       ) AS rn
                FROM pos_agg
            ),
            lineup_pos AS (
                SELECT player_name, team, position AS lineup_position
                FROM pos_best WHERE rn = 1
            )
            SELECT
                p.player_name,
                p.team,
                COALESCE(
                    NULLIF(TRIM(MAX(p.position)), ''),
                    NULLIF(TRIM(MAX(lp.lineup_position)), '')
                ) AS position,
                COUNT(*) AS appearances,
                SUM(p.goals) AS goals,
                SUM(p.minutes) AS minutes,
                SUM(p.xg) AS total_xg,
                SUM(p.xa) AS total_xa,
                SUM(p.sca) AS total_sca,
                ROUND(AVG(p.xg), 3) AS avg_xg,
                ROUND(AVG(p.xa), 3) AS avg_xa,
                MAX(CAST(p.is_penalty_taker AS INTEGER)) AS is_penalty_taker
            FROM player_match_logs p
            JOIN matches m ON m.match_id = p.match_id
            LEFT JOIN lineup_pos lp
                ON lp.player_name = p.player_name AND lp.team = p.team
            WHERE {" AND ".join(where)}
            GROUP BY p.player_name, p.team
            ORDER BY minutes DESC, goals DESC, total_xg DESC
            LIMIT ?
            """,
            params,
        ).df()
    if df.empty:
        return df
    mins = df["minutes"].clip(lower=1)
    df["xg_per90"] = (df["total_xg"] / mins * 90).round(3)
    df["xa_per90"] = (df["total_xa"] / mins * 90).round(3)
    df["sca_per90"] = (df["total_sca"] / mins * 90).round(2)
    df["g_per90"] = (df["goals"] / mins * 90).round(3)
    df["attack_score"] = (df["g_per90"] * 2.2 + df["xg_per90"] * 1.8 + df["xa_per90"] * 0.9).round(3)
    if "position" in df.columns:
        df["position"] = df["position"].map(lambda x: normalize_player_position(x) or "")
    return df


_POSITION_ALIASES: dict[str, str] = {
    "G": "GK", "GK": "GK", "GOALKEEPER": "GK",
    "CB": "CB", "LB": "LB", "RB": "RB", "LWB": "LWB", "RWB": "RWB",
    "SW": "CB", "DF": "CB", "DEF": "CB", "D": "CB",
    "CDM": "CDM", "DM": "CDM", "CM": "CM", "CAM": "CAM", "AM": "CAM",
    "LM": "LM", "RM": "RM", "MF": "CM", "MID": "CM", "M": "CM",
    "LW": "LW", "RW": "RW", "ST": "ST", "CF": "CF", "FW": "ST", "F": "ST",
    "ATT": "ST", "FORWARD": "ST",
}


def normalize_player_position(pos_raw: Any) -> str:
    """Map FBref / lineup labels to a short tactical code (GK, CB, CM, LW…)."""
    if pos_raw is None or (isinstance(pos_raw, float) and pd.isna(pos_raw)):
        return ""
    raw = str(pos_raw).strip().upper()
    if not raw or raw in {"NAN", "NONE", "—", "-"}:
        return ""
    if "," in raw:
        raw = raw.split(",")[0].strip()
    for sep in ("-", "/", "·", " "):
        if sep in raw and len(raw.split(sep)[0]) <= 4:
            raw = raw.split(sep)[0].strip()
            break
    if raw in _POSITION_ALIASES:
        return _POSITION_ALIASES[raw]
    if raw.startswith(("GK", "GOAL")):
        return "GK"
    for code in ("LWB", "RWB", "CB", "LB", "RB", "CDM", "CAM", "CM", "LM", "RM", "LW", "RW", "CF", "ST"):
        if raw.startswith(code):
            return code
    if raw.startswith(("DF", "DEF", "D")):
        return "CB"
    if raw.startswith(("MF", "MID", "M")):
        return "CM"
    if raw.startswith(("FW", "F", "ATT")):
        return "ST"
    return raw[:3] if len(raw) <= 4 else raw


def position_bucket(pos_raw: Any) -> str:
    """GK / DEF / MID / FWD buckets for XI projection."""
    pos = normalize_player_position(pos_raw)
    if pos == "GK":
        return "GK"
    if pos in {"CB", "LB", "RB", "LWB", "RWB"}:
        return "DEF"
    if pos in {"CDM", "CM", "CAM", "LM", "RM"}:
        return "MID"
    if pos in {"LW", "RW", "ST", "CF"}:
        return "FWD"
    raw = str(pos_raw or "").strip().upper()
    if raw.startswith(("GK", "G")):
        return "GK"
    if raw.startswith(("DF", "D", "CB", "LB", "RB")):
        return "DEF"
    if raw.startswith(("MF", "M", "CM", "DM", "AM")):
        return "MID"
    if raw.startswith(("FW", "F", "ST", "LW", "RW")):
        return "FWD"
    return "MID"


def build_player_fifa_card(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Derive FIFA-style OVR + six stats from available match logs."""
    r = row if isinstance(row, dict) else row.to_dict()
    mins = max(float(r.get("minutes", 0) or 0), 1.0)
    apps = max(int(r.get("appearances", 1) or 1), 1)
    g90 = float(r.get("g_per90", (float(r.get("goals", 0) or 0) / mins * 90)))
    xg90 = float(r.get("xg_per90", float(r.get("avg_xg", 0) or 0) * 90 / (mins / apps)))
    xa90 = float(r.get("xa_per90", float(r.get("avg_xa", 0) or 0) * 90 / (mins / apps)))
    sca90 = float(r.get("sca_per90", float(r.get("total_sca", 0) or 0) / mins * 90))
    mins_share = min(1.0, mins / (apps * 78))

    sho = int(np.clip(58 + g90 * 22 + xg90 * 38, 45, 99))
    pas = int(np.clip(55 + xa90 * 32 + sca90 * 4.5, 45, 99))
    dri = int(np.clip(54 + sca90 * 5.5 + xa90 * 12, 45, 99))
    pac = int(np.clip(52 + sca90 * 3.8 + g90 * 10, 45, 96))
    def_ = int(np.clip(68 - g90 * 8 - xg90 * 6 + mins_share * 12, 45, 92))
    phy = int(np.clip(58 + mins_share * 28 + apps * 0.4, 48, 94))

    if bool(r.get("is_penalty_taker")):
        sho = min(99, sho + 4)
    ovr = int(round(0.22 * sho + 0.18 * pas + 0.16 * dri + 0.14 * def_ + 0.15 * phy + 0.15 * pac))

    pos_raw = str(r.get("pos", r.get("position", "")) or "")
    tactical = normalize_player_position(pos_raw)
    role = position_bucket(tactical or pos_raw)
    if not tactical:
        if def_ >= max(sho, pas, dri) + 4:
            tactical, role = "CB", "DEF"
        elif pas >= sho and pas >= dri:
            tactical, role = "CM", "MID"
        elif sho >= pas:
            tactical, role = "ST", "FWD"
        else:
            tactical, role = "CM", "MID"

    return {
        "player_name": str(r.get("player_name", "")),
        "team": str(r.get("team", "")),
        "position": tactical,
        "role": role,
        "ovr": ovr,
        "PAC": pac,
        "SHO": sho,
        "PAS": pas,
        "DRI": dri,
        "DEF": def_,
        "PHY": phy,
        "appearances": int(r.get("appearances", 0) or 0),
        "goals": int(r.get("goals", 0) or 0),
        "minutes": int(r.get("minutes", 0) or 0),
        "xg_per90": round(xg90, 2),
        "xa_per90": round(xa90, 2),
        "sca_per90": round(sca90, 2),
    }


def map_lineup_to_pitch_lines(players: list[dict[str, Any]], formation: str) -> list[dict[str, Any]]:
    """Assign pitch line indices from tactical roles + formation string."""
    lines = parse_formation_lines(formation)
    if not lines:
        lines = [1, 4, 3, 3]
    if not players:
        return []

    by_bucket: dict[str, list[dict[str, Any]]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in players:
        pos = p.get("role") or p.get("position") or "MID"
        tactical = normalize_player_position(str(pos)) or str(pos)
        bucket = position_bucket(tactical)
        by_bucket[bucket].append({**p, "role": tactical})

    n_lines = len(lines)
    mid_indices = list(range(2, n_lines - 1)) if n_lines > 3 else ([2] if n_lines > 2 else [])
    fwd_line = n_lines - 1
    n_mid_total = sum(lines[i] for i in mid_indices) if mid_indices else (lines[2] if len(lines) > 2 else 3)

    out: list[dict[str, Any]] = []
    for p in by_bucket["GK"][: lines[0]]:
        out.append({**p, "line": 0})
    for p in by_bucket["DEF"][: lines[1]]:
        out.append({**p, "line": 1})

    mids = by_bucket["MID"]
    if mid_indices:
        per_line = max(1, n_mid_total // len(mid_indices))
        mi = 0
        for line_i in mid_indices:
            chunk = mids[mi: mi + lines[line_i]]
            mi += len(chunk)
            for p in chunk:
                out.append({**p, "line": line_i})
        for p in mids[mi:]:
            out.append({**p, "line": mid_indices[-1]})
    else:
        for p in mids[:n_mid_total]:
            out.append({**p, "line": 2})

    for p in by_bucket["FWD"][: lines[fwd_line]]:
        out.append({**p, "line": fwd_line})

    placed = {str(x.get("player_name", "")) for x in out}
    for p in players:
        name = str(p.get("player_name", ""))
        if name and name not in placed:
            bucket = position_bucket(p.get("role") or p.get("position", "MID"))
            line_i = {"GK": 0, "DEF": 1, "MID": mid_indices[0] if mid_indices else 2, "FWD": fwd_line}.get(bucket, 2)
            out.append({**p, "line": line_i, "role": normalize_player_position(p.get("role") or p.get("position", "")) or "MID"})
            placed.add(name)
    return out[:11]


def project_lineup_for_formation(squad: pd.DataFrame, formation: str) -> list[dict[str, Any]]:
    """Pick XI from squad and map to formation lines for pitch display."""
    if squad.empty:
        return []
    lines = parse_formation_lines(formation)
    pool = squad.copy().reset_index(drop=True)
    pool["mins"] = pool["minutes"].fillna(0)
    if "position" not in pool.columns:
        pool["position"] = ""
    if "attack_score" in pool.columns:
        pool["atk"] = pool["attack_score"].fillna(0)
    else:
        pool["atk"] = pool["goals"].fillna(0) + pool.get("total_xg", pd.Series(0, index=pool.index)).fillna(0)

    used: set[str] = set()
    xi: list[dict[str, Any]] = []

    def _take(n: int, sort_col: str, ascending: bool = False, role: str = "", bucket: str = "") -> None:
        nonlocal xi
        cand = pool[~pool["player_name"].isin(used)].copy()
        if bucket:
            cand["_bucket"] = cand["position"].map(lambda x: position_bucket(x))
            bucketed = cand[cand["_bucket"] == bucket]
            if len(bucketed) >= n:
                cand = bucketed
        cand = cand.sort_values(sort_col, ascending=ascending)
        for _, p in cand.head(n).iterrows():
            used.add(str(p["player_name"]))
            card = build_player_fifa_card(p)
            card["role"] = role or card.get("role", card["position"])
            xi.append(card)

    gk_cand = pool[~pool["player_name"].isin(used)].copy()
    gk_cand["_bucket"] = gk_cand["position"].map(lambda x: position_bucket(x))
    gk_only = gk_cand[gk_cand["_bucket"] == "GK"]
    if not gk_only.empty:
        gk_cand = gk_only
    gk_cand["gk_score"] = gk_cand["mins"] - gk_cand["atk"] * 40
    gk = gk_cand.sort_values("gk_score", ascending=False).head(1)
    for _, p in gk.iterrows():
        used.add(str(p["player_name"]))
        card = build_player_fifa_card(p)
        card["role"] = "GK"
        card["position"] = "GK"
        xi.append(card)

    outfield = lines[1:]
    n_def = outfield[0] if outfield else 4
    n_mid = outfield[1] if len(outfield) > 1 else 3
    n_fwd = outfield[-1] if len(outfield) > 1 else 3
    if len(outfield) > 3:
        n_mid = sum(outfield[1:-1])

    _take(n_def, "mins", role="DEF", bucket="DEF")
    _take(n_mid, "xa_per90" if "xa_per90" in pool.columns else "mins", role="MID", bucket="MID")
    _take(n_fwd, "atk", role="FWD", bucket="FWD")

    # Distribute on pitch lines
    slots: list[dict[str, Any]] = []
    idx = 0
    for line_i, count in enumerate(lines):
        line_players = xi[idx: idx + count]
        idx += count
        for col_i, pl in enumerate(line_players):
            slots.append({**pl, "line": line_i, "col": col_i, "line_size": count})
    return slots


def compute_pool_standings(
    matches_df: pd.DataFrame,
    pool_teams: list[str],
    league: str,
    as_of_date: date | str,
) -> pd.DataFrame:
    """Group standings from pool matches only."""
    teams = set(pool_teams)
    pool_df = matches_df[
        matches_df["home_team"].isin(teams) & matches_df["away_team"].isin(teams)
    ].copy()
    if pool_df.empty:
        return pd.DataFrame()
    pool_df["league"] = league
    return compute_standings(pool_df, league, as_of_date)


def list_matches_filtered(
    *,
    competition: str | None = None,
    league: str | None = None,
    limit: int = 5000,
) -> pd.DataFrame:
    """All matches for UI tables (competition/league filters optional)."""
    store = DataStore()
    store.init_schema()
    where: list[str] = []
    params: list[Any] = []
    if competition:
        where.append("competition = ?")
        params.append(competition)
    if league:
        where.append("league = ?")
        params.append(league)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    params.append(limit)
    with store.connection() as con:
        return con.execute(
            f"""
            SELECT match_id, match_date, kickoff_ts, home_team, away_team,
                   competition, league, venue, home_score, away_score,
                   is_neutral, is_knockout, formation_home, formation_away,
                   referee, home_rest_days, away_rest_days, rest_differential
            FROM matches
            {clause}
            ORDER BY match_date ASC
            """,
            params,
        ).df()


@dataclass
class StoredMatchPrediction:
    """Latest ML prediction row from DuckDB (UI / instant load)."""
    match_id: str
    prob_home: float
    prob_draw: float
    prob_away: float
    lambda_home: float
    lambda_away: float
    predicted_outcome: str = "H"


def load_stored_prediction(match_id: str) -> StoredMatchPrediction | None:
    """Read latest ML prediction from DuckDB — no model recompute."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            """
            SELECT prob_home, prob_draw, prob_away, lambda_home, lambda_away, predicted_outcome
            FROM predictions
            WHERE match_id = ?
            ORDER BY predicted_at DESC
            LIMIT 1
            """,
            [match_id],
        ).fetchone()
    if not row:
        return None
    return StoredMatchPrediction(
        match_id=match_id,
        prob_home=float(row[0]),
        prob_draw=float(row[1]),
        prob_away=float(row[2]),
        lambda_home=float(row[3] or 1.2),
        lambda_away=float(row[4] or 1.0),
        predicted_outcome=str(row[5] or "H"),
    )


def fetch_prediction_history(limit: int = 100) -> pd.DataFrame:
    """Predictions joined with match results for post-mortem UI."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        return con.execute(
            """
            SELECT * FROM (
                SELECT p.*, m.home_team, m.away_team, m.home_score, m.away_score,
                       m.match_date, m.competition, m.rest_differential, m.referee_pen_rate,
                       ROW_NUMBER() OVER (PARTITION BY p.match_id ORDER BY p.predicted_at DESC) AS rn
                FROM predictions p
                LEFT JOIN matches m ON p.match_id = m.match_id
            ) t
            WHERE rn = 1
            ORDER BY predicted_at DESC
            LIMIT ?
            """,
            [limit],
        ).df()


def get_system_health() -> dict[str, Any]:
    """DB completeness stats for Bloomberg sidebar."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        n_matches = int(con.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
        n_players = int(con.execute("SELECT COUNT(*) FROM player_match_logs").fetchone()[0])
        n_preds = int(con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
        last = con.execute(
            "SELECT created_at, message FROM sync_logs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    last_sync = str(last[0])[:19] if last else "never"
    last_msg = last[1] if last else "—"
    return {
        "matches": n_matches,
        "player_logs": n_players,
        "predictions": n_preds,
        "last_sync": last_sync,
        "last_message": last_msg,
    }


def impute_player_row(row: pd.Series) -> pd.Series:
    """Fill missing player features with league averages (not zero)."""
    from pollux_config import LEAGUE_PLAYER_AVERAGES

    out = row.copy()
    for k, v in LEAGUE_PLAYER_AVERAGES.items():
        if k in out.index and (pd.isna(out[k]) or out[k] == 0):
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Team dossiers — matérialisés en base (UI instantanée, zéro requête live)
# ---------------------------------------------------------------------------


def _dossier_key(team: str, league: str | None, competition: str | None) -> str:
    comp = competition or ""
    if league == "INT-World Cup":
        comp = ""
    raw = f"{team.strip()}|{league or ''}|{comp}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _serialize_squad(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _squad_from_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def _build_team_dossier_payload(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
) -> dict[str, Any]:
    formation = get_team_usual_formation(team, league=league, competition=competition)
    form = get_team_form_summary(team, league=league, competition=competition)
    recent = get_team_recent_matches(
        team, league=league, competition=competition, limit=5,
        before_date=date.today() + timedelta(days=1),
    )
    recent_rows = []
    if not recent.empty:
        for r in recent.itertuples(index=False):
            recent_rows.append({
                "match_id": str(r.match_id),
                "match_date": str(r.match_date)[:10],
                "home_team": str(r.home_team),
                "away_team": str(r.away_team),
                "home_score": None if pd.isna(r.home_score) else int(r.home_score),
                "away_score": None if pd.isna(r.away_score) else int(r.away_score),
                "venue": str(r.venue or ""),
            })
    top = get_team_top_players(team, league=league, competition=competition, limit=8)
    squad = get_team_squad_profile(team, league=league, competition=competition)
    return {
        "formation": formation,
        "form": form,
        "recent_matches": recent_rows,
        "top_players": _serialize_squad(top),
        "squad": _serialize_squad(squad),
    }


def refresh_team_dossiers(
    league: str,
    competition: str | None = None,
) -> int:
    """Rebuild all team dossiers for a league (appelé après sync FBref, pas à l'UI)."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        if competition:
            teams_df = con.execute(
                """
                SELECT DISTINCT team FROM (
                    SELECT home_team AS team FROM matches WHERE league = ? AND competition = ?
                    UNION
                    SELECT away_team AS team FROM matches WHERE league = ? AND competition = ?
                )
                """,
                [league, competition, league, competition],
            ).df()
        else:
            teams_df = con.execute(
                """
                SELECT DISTINCT team FROM (
                    SELECT home_team AS team FROM matches WHERE league = ?
                    UNION
                    SELECT away_team AS team FROM matches WHERE league = ?
                )
                """,
                [league, league],
            ).df()
    if teams_df.empty:
        return 0
    rows = []
    for team in sorted(teams_df["team"].astype(str).tolist()):
        payload = _build_team_dossier_payload(team, league=league, competition=competition)
        rows.append({
            "dossier_id": _dossier_key(team, league, competition),
            "team": team,
            "league": league,
            "competition": competition or "",
            "formation": payload["formation"],
            "payload_json": json.dumps(payload),
            "updated_at": datetime.now(timezone.utc),
        })
    out = pd.DataFrame(rows)
    with store.connection() as con:
        con.register("_td", out)
        con.execute(
            """
            INSERT OR REPLACE INTO team_dossiers
            SELECT dossier_id, team, league, competition, formation, payload_json, updated_at
            FROM _td
            """
        )
    sync_log("INFO", f"Dossiers équipes matérialisés — {len(rows)} profils ({league})")
    return len(rows)


def get_expected_minutes(
    team: str,
    player: str,
    *,
    league: str | None = None,
    competition: str | None = None,
) -> float:
    """Minutes attendues au prochain match — basé sur le dossier équipe (moyenne récente)."""
    dossier = get_team_dossier(team, league=league, competition=competition)
    target = str(player).strip().lower()
    for bucket in ("squad", "top_players"):
        for p in dossier.get(bucket) or []:
            name = str(p.get("player_name") or p.get("Joueur") or "").strip()
            if not name or name.lower() != target:
                continue
            mins = float(p.get("minutes") or 0)
            apps = float(p.get("appearances") or p.get("matchs") or 0)
            if apps <= 0:
                apps = float(p.get("matches_window") or 1)
            avg = mins / max(apps, 1.0)
            return round(min(90.0, max(0.0, avg)), 1)
    return 0.0


def get_team_dossier(
    team: str,
    *,
    league: str | None = None,
    competition: str | None = None,
) -> dict[str, Any]:
    """Lecture instantanée depuis team_dossiers (fallback calcul + cache si absent)."""
    store = DataStore()
    store.init_schema()
    did = _dossier_key(team, league, competition)
    with store.connection() as con:
        row = con.execute(
            "SELECT formation, payload_json FROM team_dossiers WHERE dossier_id = ?",
            [did],
        ).fetchone()
    if row:
        payload = json.loads(row[1])
        payload["formation"] = row[0] or payload.get("formation", default_formation_for_team(team))
        payload["squad_df"] = _squad_from_records(payload.get("squad", []))
        payload["top_players_df"] = _squad_from_records(payload.get("top_players", []))
        return payload
    payload = _build_team_dossier_payload(team, league=league, competition=competition)
    with store.connection() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO team_dossiers
            (dossier_id, team, league, competition, formation, payload_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            [did, team, league or "", competition or "", payload["formation"], json.dumps({
                k: v for k, v in payload.items()
            })],
        )
    payload["squad_df"] = _squad_from_records(payload.get("squad", []))
    payload["top_players_df"] = _squad_from_records(payload.get("top_players", []))
    return payload


def get_db_revision() -> str:
    """Fingerprint DuckDB pour invalider le cache Streamlit."""
    settings = get_settings()
    path = settings.duckdb_path
    if not path.exists():
        return "0"
    st = path.stat()
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        n_m = int(con.execute("SELECT COUNT(*) FROM matches").fetchone()[0])
        n_d = int(con.execute("SELECT COUNT(*) FROM team_dossiers").fetchone()[0])
        n_p = int(con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
        n_o = int(con.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0])
    return f"{st.st_mtime_ns}|{n_m}|{n_d}|{n_p}|{n_o}"
