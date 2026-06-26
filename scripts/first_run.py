#!/usr/bin/env python3
"""First run bootstrap for PolluxBot CDM (Windows-friendly).

Goal: one command that prepares the DB and ingests the minimum data to have a useful UI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pollux_data import (  # noqa: E402
    DataStore,
    fbref_season_for_league,
    get_data_coverage,
    refresh_player_log_stats,
)


def _wait_for_db(timeout_s: float) -> None:
    store = DataStore()
    path = store._path
    print(f"⏳ Attente accès DuckDB ({path}) — max {int(timeout_s)}s")
    print("   Si bloqué : ferme Streamlit et les jobs refresh.")
    if store.wait_until_unlocked(timeout_s=timeout_s):
        print("✓ Base accessible")
        return
    print(
        "\n❌ DuckDB toujours verrouillée.\n"
        "   1) Ferme le terminal où tourne `streamlit run app.py`\n"
        "   2) Tue les python orphelins si besoin : Get-Process python | Stop-Process\n"
        "   3) Relance cette commande\n",
        file=sys.stderr,
    )
    sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description="First run PolluxBot CDM (ingestion + DB ready)")
    p.add_argument("--players", type=int, default=2500, help="Max nouvelles lignes player_match_logs")
    p.add_argument("--all-matches", action="store_true", help="Ingest events/lineups for all finished matches")
    p.add_argument("--wait-lock", type=float, default=120.0, help="Seconds to wait if DuckDB locked")
    args = p.parse_args()

    if args.wait_lock > 0:
        _wait_for_db(args.wait_lock)

    # Import lazily to avoid slow import cost when just checking lock.
    from scripts.load_cdm_data import main as load_cdm_main  # type: ignore

    t0 = time.time()
    # Run the same loader as run.ps1 load-cdm, but with a bigger players batch by default.
    sys.argv = [
        "load_cdm_data.py",
        "--players",
        str(args.players),
        "--wait-lock",
        "0",
    ] + (["--all-matches"] if args.all_matches else [])
    load_cdm_main()

    league = "INT-World Cup"
    season = fbref_season_for_league(league)
    n_ref = refresh_player_log_stats(league, season, sleep_fn=lambda _: None)
    cov = get_data_coverage(league)
    out = {
        "player_stats_refreshed": n_ref,
        "coverage": cov,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()

