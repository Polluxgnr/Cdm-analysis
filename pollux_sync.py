"""Smart incremental sync — scoped FBref, cached markets, background jobs."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from pollux_data import (
    DataStore,
    fbref_season_for_league,
    ingest_matches_incremental,
    ingest_player_logs_incremental,
    sync_log,
)

# ---------------------------------------------------------------------------
# Background job runner (daemon threads — safe for Streamlit reruns)
# ---------------------------------------------------------------------------


@dataclass
class SyncJob:
    name: str
    status: str = "idle"  # idle | running | done | error
    message: str = ""
    result: Any = None
    started_at: float = 0.0
    finished_at: float = 0.0


_lock = threading.Lock()
_jobs: dict[str, SyncJob] = {}
_threads: dict[str, threading.Thread] = {}


def _job(name: str) -> SyncJob:
    with _lock:
        return _jobs.setdefault(name, SyncJob(name=name))


def _log_job_result(name: str, result: Any) -> str:
    """Message court pour sync_logs — évite les dumps JSON géants (ex. home_probs)."""
    if name == "home_probs" and isinstance(result, dict):
        n = len(result)
        with_books = sum(
            1 for v in result.values()
            if isinstance(v, dict) and v.get("books_detail")
        )
        return f"Sync arrière-plan [home_probs] OK — {n} matchs · {with_books} avec cotes FR"
    if isinstance(result, dict):
        preview = ", ".join(str(k) for k in list(result.keys())[:8])
        suffix = "…" if len(result) > 8 else ""
        return f"Sync arrière-plan [{name}] OK — {len(result)} clé(s): {preview}{suffix}"
    text = str(result)
    if len(text) > 320:
        return f"Sync arrière-plan [{name}] OK — {text[:320]}…"
    return f"Sync arrière-plan [{name}] OK — {text}"


def start_background(name: str, fn: Callable[[], Any], *, message: str = "") -> bool:
    """Start fn in a daemon thread. Returns False if already running."""
    with _lock:
        t = _threads.get(name)
        if t is not None and t.is_alive():
            return False

    job = _job(name)
    job.status = "running"
    job.message = message or name
    job.started_at = time.time()
    job.result = None
    job.finished_at = 0.0

    def worker() -> None:
        try:
            result = fn()
            j = _job(name)
            j.status = "done"
            j.result = result
            j.finished_at = time.time()
            j.message = f"{message or name} — terminé"
            sync_log("INFO", _log_job_result(name, result))
        except Exception as exc:
            j = _job(name)
            j.status = "error"
            j.message = str(exc)
            j.finished_at = time.time()
            sync_log("WARN", f"Sync arrière-plan [{name}] échec — {exc}")

    thread = threading.Thread(target=worker, daemon=True, name=f"pollux-{name}")
    with _lock:
        _threads[name] = thread
    thread.start()
    return True


def get_job(name: str) -> SyncJob | None:
    with _lock:
        return _jobs.get(name)


def is_running(name: str) -> bool:
    with _lock:
        t = _threads.get(name)
        return t is not None and t.is_alive()


def clear_job(name: str) -> None:
    with _lock:
        if name in _jobs and _jobs[name].status in ("done", "error"):
            _jobs[name].status = "idle"


# ---------------------------------------------------------------------------
# Scoped FBref (fast vs full)
# ---------------------------------------------------------------------------


def leagues_for_scope(scope: str, league: str = "") -> list[str]:
    if scope == "cdm":
        return ["INT-World Cup"]
    if league:
        return [league]
    return ["ENG-Premier League", "ESP-La Liga", "FRA-Ligue 1", "INT-World Cup"]


def quick_fbref_sync(scope: str = "cdm", league: str = "") -> dict[str, Any]:
    """~1 requête FBref / ligue active : nouveaux matchs + scores (cache soccerdata)."""
    from pollux_data import refresh_team_dossiers

    results: dict[str, Any] = {}
    for lg in leagues_for_scope(scope, league):
        season = fbref_season_for_league(lg)
        sync_log("INFO", f"Quick FBref — {lg} {season}")
        try:
            updated = ingest_matches_incremental(lg, season)
            results[lg] = {"scores_or_new": updated}
            comp = None
            results[lg]["dossiers"] = refresh_team_dossiers(lg, comp)
        except Exception as exc:
            sync_log("WARN", f"Quick FBref {lg}: {exc}")
            results[lg] = {"error": str(exc)}
    return results


def players_fbref_batch(
    scope: str = "cdm",
    league: str = "",
    *,
    max_new_rows: int = 500,
) -> dict[str, Any]:
    """Petit lot joueurs — relançable (soccerdata reprend son cache)."""
    from pollux_data import refresh_team_dossiers

    results: dict[str, Any] = {}
    for lg in leagues_for_scope(scope, league):
        season = fbref_season_for_league(lg)
        sync_log("INFO", f"Joueurs FBref — {lg} batch {max_new_rows}")
        try:
            n = ingest_player_logs_incremental(lg, season, max_new_rows=max_new_rows)
            comp = None
            refresh_team_dossiers(lg, comp)
            results[lg] = {"players_ingested": n}
        except Exception as exc:
            results[lg] = {"error": str(exc)}
    return results


def full_fbref_sync(
    scope: str = "cdm",
    league: str = "",
    *,
    player_batch: int = 100,
) -> dict[str, Any]:
    out = quick_fbref_sync(scope, league)
    out["players"] = players_fbref_batch(scope, league, max_new_rows=player_batch)
    return out


# ---------------------------------------------------------------------------
# Markets — skip si snapshot récent
# ---------------------------------------------------------------------------


def snapshot_age_minutes(match_id: str) -> float | None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            """
            SELECT MAX(captured_at) FROM odds_snapshots
            WHERE match_id = ? AND market_type = '1x2'
            """,
            [match_id],
        ).fetchone()
    if not row or row[0] is None:
        return None
    ts = pd.Timestamp(row[0])
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return float((pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60.0)


def recent_odds_sources(*, hours: float = 72.0) -> set[str]:
    """Bookmakers with at least one 1X2 snapshot in the last N hours (no network)."""
    store = DataStore()
    store.init_schema()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
    with store.connection() as con:
        rows = con.execute(
            """
            SELECT DISTINCT LOWER(provider) FROM odds_snapshots
            WHERE market_type = '1x2' AND captured_at >= ?
            """,
            [cutoff.to_pydatetime()],
        ).fetchall()
    out: set[str] = set()
    for (book,) in rows:
        b = str(book).lower()
        if "betclic" in b:
            out.add("betclic")
        elif "winamax" in b:
            out.add("winamax")
        elif "polymarket" in b:
            out.add("polymarket")
        else:
            out.add(b)
    return out


def load_market_bundle_from_db(match_id: str) -> dict[str, Any]:
    """Rebuild UI bundle from DuckDB snapshots (no network)."""
    from pollux_tournament import load_markets_from_snapshots

    snap = load_markets_from_snapshots([match_id]).get(match_id)
    if not snap:
        return {}
    sources = list(snap.get("1x2", {}).keys())
    return {
        "1x2": snap.get("1x2", {}),
        "consensus": snap.get("consensus", {}),
        "goalscorers": {},
        "spreads": [],
        "asian_handicap": {},
        "warnings": {},
        "sources_online": sources,
        "cached": True,
        "demo": False,
    }


def _match_is_finished(match_id: str) -> bool:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            "SELECT home_score, away_score FROM matches WHERE match_id = ? LIMIT 1",
            [match_id],
        ).fetchone()
    if not row:
        return False
    return row[0] is not None and row[1] is not None


def smart_markets_sync(
    match_id: str,
    *,
    max_age_minutes: float = 90.0,
    force: bool = False,
) -> dict[str, Any]:
    from pollux_markets import sync_match_odds

    if not force and _match_is_finished(match_id):
        bundle = load_market_bundle_from_db(match_id)
        if bundle:
            sync_log("INFO", f"Marchés terminés en cache — {match_id}")
            return {**bundle, "skipped": True, "reason": "finished"}

    age = snapshot_age_minutes(match_id)
    if not force and age is not None and age < max_age_minutes:
        sync_log("INFO", f"Marchés en cache ({age:.0f} min) — {match_id}")
        bundle = load_market_bundle_from_db(match_id)
        if bundle:
            return {**bundle, "skipped": True, "age_minutes": age}
    return sync_match_odds(match_id)


def startup_sync(
    scope: str,
    league: str,
    match_id: str,
    *,
    markets_max_age: float = 25.0,
) -> dict[str, Any]:
    """No-op — sync manuel uniquement (UI 100 % locale au démarrage)."""
    return {"skipped": True, "match_id": match_id}


def _upcoming_match_ids(
    *,
    scope: str,
    league: str,
    limit: int = 8,
) -> list[str]:
    store = DataStore()
    store.init_schema()
    lg_list = leagues_for_scope(scope, league)
    with store.connection() as con:
        rows = con.execute(
            """
            SELECT match_id
            FROM matches
            WHERE league IN (SELECT UNNEST(?))
              AND home_score IS NULL
              AND match_date >= CURRENT_DATE - INTERVAL '1 day'
            ORDER BY COALESCE(kickoff_ts, match_date) ASC
            LIMIT ?
            """,
            [lg_list, int(limit)],
        ).df()
    if rows.empty:
        return []
    return [str(x) for x in rows["match_id"].tolist()]


def ensure_predictions(
    *,
    scope: str = "cdm",
    league: str = "",
    limit: int = 8,
) -> dict[str, Any]:
    """Precompute ML predictions for next fixtures (if missing)."""
    from pollux_data import load_stored_prediction
    from pollux_models import predict_fixture

    store = DataStore()
    store.init_schema()
    mids = _upcoming_match_ids(scope=scope, league=league, limit=limit)
    computed = 0
    skipped = 0
    for mid in mids:
        if load_stored_prediction(mid) is not None:
            skipped += 1
            continue
        with store.connection() as con:
            m = con.execute(
                "SELECT home_team, away_team FROM matches WHERE match_id = ? LIMIT 1",
                [mid],
            ).fetchone()
        if not m:
            continue
        home, away = str(m[0]), str(m[1])
        try:
            predict_fixture(home, away, match_id=mid, persist=True)
            computed += 1
        except Exception as exc:
            sync_log("WARN", f"ML prediction failed for {home} vs {away}: {exc}", {"match_id": mid})
    return {"computed": computed, "skipped": skipped, "checked": len(mids)}


def refresh_all(
    *,
    scope: str = "cdm",
    league: str = "",
    match_id: str = "",
    include_players: bool = True,
    include_markets: bool = True,
    include_predictions: bool = True,
    markets_force: bool = False,
    markets_max_age: float = 90.0,
) -> dict[str, Any]:
    """
    One-shot orchestrator: scores → players → markets → predictions.
    Intended to run in background for a smooth UI.
    """
    out: dict[str, Any] = {}
    out["fbref"] = quick_fbref_sync(scope, league)
    if include_players:
        out["players"] = players_fbref_batch(scope, league, max_new_rows=500)
    if include_markets and match_id and not _match_is_finished(match_id):
        out["markets"] = smart_markets_sync(match_id, force=markets_force, max_age_minutes=markets_max_age)
    elif include_markets and match_id:
        cached = load_market_bundle_from_db(match_id)
        if cached:
            out["markets"] = {**cached, "skipped": True, "reason": "finished"}
    if include_predictions:
        out["predictions"] = ensure_predictions(scope=scope, league=league, limit=10 if scope == "cdm" else 6)
    out["match_id"] = match_id
    return out


def sync_newsfeed_job(scope_key: str, teams: list[str]) -> dict:
    """Background job — RSS news with cooldown."""
    from pollux_newsfeed import refresh_newsfeed

    articles = refresh_newsfeed(scope_key, teams)
    return {"scope": scope_key, "count": len(articles)}


def sync_match_videos_job(
    match_id: str,
    home: str,
    away: str,
    competition: str,
    match_date: str,
    *,
    finished: bool = True,
) -> dict:
    """Background YouTube lookup — highlight + rediff or preview."""
    from pollux_media import fetch_match_videos

    hit = fetch_match_videos(
        match_id, home, away, competition, match_date, finished=finished, force=False,
    )
    return {
        "match_id": match_id,
        "found": bool(hit),
        "highlight": (hit or {}).get("highlight", {}).get("video_id"),
        "replay": (hit or {}).get("replay", {}).get("video_id"),
        "preview": (hit or {}).get("preview", {}).get("video_id"),
    }


def sync_highlight_job(
    match_id: str,
    home: str,
    away: str,
    competition: str,
    match_date: str,
) -> dict:
    """Alias — matchs terminés."""
    return sync_match_videos_job(match_id, home, away, competition, match_date, finished=True)
