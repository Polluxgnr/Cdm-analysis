#!/usr/bin/env python3
"""Backfill PolluxBot CDM — joueurs FBref, events, lineups.

Usage (from algo pollux/):
    .venv\\Scripts\\python.exe scripts\\load_cdm_data.py
    .venv\\Scripts\\python.exe scripts\\load_cdm_data.py --players 1200 --all-matches

Important: fermez Streamlit avant de lancer (sinon DuckDB est verrouillé sur Windows).
Le script attend jusqu'à 2 min avec --wait-lock (défaut).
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
    backfill_cdm_data,
    ingest_match_fbref_details,
    matches_needing_fbref_details,
    purge_corrupted_player_logs,
)


def _wait_for_db(timeout_s: float) -> None:
    store = DataStore()
    path = store._path
    print(f"⏳ Attente accès DuckDB ({path}) — max {int(timeout_s)}s")
    print("   Si bloqué : arrête Streamlit (Ctrl+C) et les jobs ⟳ Refresh en cours.")
    if store.wait_until_unlocked(timeout_s=timeout_s):
        print("✓ Base accessible")
        return
    print(
        "\n❌ DuckDB toujours verrouillée.\n"
        "   1. Ferme le terminal où tourne `streamlit run app.py`\n"
        "   2. Tue les python orphelins si besoin : Get-Process python | Stop-Process\n"
        "   3. Relance ce script\n",
        file=sys.stderr,
    )
    sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description="Charge la base CDM (joueurs + détails matchs)")
    p.add_argument("--players", type=int, default=800, help="Max nouvelles lignes player_match_logs")
    p.add_argument("--all-matches", action="store_true", help="Ingérer events/lineups pour tous les matchs terminés")
    p.add_argument("--purge-only", action="store_true", help="Supprimer uniquement les logs corrompus")
    p.add_argument(
        "--wait-lock",
        type=float,
        default=120.0,
        help="Secondes d'attente si DuckDB verrouillée (0 = pas d'attente)",
    )
    args = p.parse_args()

    if args.wait_lock > 0:
        _wait_for_db(args.wait_lock)
    else:
        try:
            DataStore().init_schema()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)

    if args.purge_only:
        n = purge_corrupted_player_logs()
        print(json.dumps({"purged": n}, indent=2))
        return

    t0 = time.time()
    out = backfill_cdm_data(player_batch=args.players, match_details=True)
    if args.all_matches:
        details = []
        mids = matches_needing_fbref_details("INT-World Cup", limit=100)
        print(f"→ Events/lineups FBref pour {len(mids)} matchs terminés…")
        for i, mid in enumerate(mids, 1):
            print(f"  [{i}/{len(mids)}] {mid}")
            details.append(ingest_match_fbref_details(mid))
        out["match_details_all"] = details
    out["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
