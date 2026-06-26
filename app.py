"""PolluxBot CDM — Bloomberg Terminal Sports Intelligence (pyarrow-free Streamlit)."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

# Projet racine sur sys.path (local + Streamlit Cloud / Docker)
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import log_loss

_POLLUX_MODULES = (
    "pollux_config",
    "pollux_data",
    "pollux_markets",
    "pollux_models",
    "pollux_agents",
    "pollux_tournament",
    "pollux_sync",
)


def _reload_pollux_modules() -> None:
    """Streamlit garde parfois d'anciennes versions des modules en mémoire."""
    for name in _POLLUX_MODULES:
        if name in sys.modules:
            importlib.reload(sys.modules[name])


_reload_pollux_modules()

# Rechargement modules (cache Streamlit)
import pollux_config as _pcfg
if not hasattr(_pcfg, "team_iso_code"):
    importlib.reload(_pcfg)
from pollux_config import PROJECT_NAME, STADIUMS, UI_THEME, default_formation_for_team, get_settings, team_iso_code, venue_timezone as _venue_tz_name

if hasattr(_pcfg, "team_iso_code"):
    team_iso_code = _pcfg.team_iso_code
else:
    _TEAM_ISO = getattr(_pcfg, "TEAM_ISO", {})

    def team_iso_code(team: str) -> str:
        return _TEAM_ISO.get(str(team).strip(), "")

# Force a fresh pollux_data load (vérification symboles critiques)
import pollux_data as _pdata
if not hasattr(_pdata, "load_stored_prediction"):
    importlib.reload(_pdata)
if not hasattr(_pdata, "get_team_dossier"):
    importlib.reload(_pdata)
if not hasattr(_pdata, "get_match_features"):
    raise ImportError(
        f"pollux_data incomplet ({_pdata.__file__}) — "
        "ferme Streamlit puis relance: .\\run_app.ps1"
    )

from pollux_data import (
    DataStore,
    analyze_wc_group_match_impact,
    build_player_fifa_card,
    calculate_match_stakes,
    compute_pool_standings,
    fetch_prediction_history,
    get_db_revision,
    get_match_features,
    normalize_player_position,
    get_match_player_logs,
    get_match_events,
    get_match_lineups,
    get_team_top_players,
    get_tournament_highlights,
    get_data_coverage,
    ingest_match_fbref_details,
    purge_corrupted_player_logs,
    backfill_cdm_data,
    get_next_opponents,
    get_system_health,
    get_expected_minutes,
    get_team_dossier,
    count_past_matches_missing_scores,
    ensure_weather_for_match,
    get_weather_for_match,
    infer_world_cup_groups,
    load_stored_prediction,
    map_lineup_to_pitch_lines,
    project_lineup_for_formation,
    read_sync_logs,
    refresh_team_dossiers,
    register_sync_callback,
    WC_EDITION_HISTORY,
)
from pollux_agents import explain_match, fetch_agent_diagnosis, post_mortem_review, reconcile_goalscorer
from pollux_markets import (
    build_trading_floor_table,
    detect_massive_edges,
    detect_sharp_money,
    probe_api_status,
)
from pollux_models import (
    TEAM_FEATURES,
    backfill_prediction_outcomes,
    compute_reflection_layers,
    derive_poisson_markets,
    pick_favored_outcome,
    read_prediction_shap,
)
from pollux_tournament import (
    MergedPrediction,
    build_bracket_state,
    build_light_pool_tree,
    build_pool_tree,
    build_prob_lookup,
    estimate_tournament_winner,
    formation_skeleton_slots,
    hda_to_ml_codes,
    load_markets_from_snapshots,
    merge_match_probabilities,
    prob_lookup_version,
    strength_from_matches,
    tournament_simulation_seed,
)
from pollux_sync import (
    clear_job,
    full_fbref_sync,
    get_job,
    is_running,
    load_market_bundle_from_db,
    players_fbref_batch,
    quick_fbref_sync,
    recent_odds_sources,
    refresh_all,
    smart_markets_sync,
    start_background,
    sync_highlight_job,
    sync_match_videos_job,
    sync_newsfeed_job,
)
from pollux_media import fetch_match_videos, load_cached_match_videos, videos_cache_needs_refresh, youtube_search_url
from pollux_newsfeed import load_cached_news, refresh_newsfeed
from pollux_analytics import (
    build_live_probability_from_match,
    compute_baseline_benchmarks,
    compute_match_radar_metrics,
    compute_team_radar_metrics,
    get_market_edge_at_prediction,
    get_ticker_items,
    get_track_record,
    load_live_ticks,
    persist_live_ticks,
    pick_predicted_mvp,
    predict_at_kickoff,
    render_radar_svg,
    simulate_kelly_pnl,
)
from pollux_ui_components import (
    render_bar_chart_html,
    render_blind_replay_html,
    render_cdm_competition_html,
    render_cdm_knockout_bracket_html,
    render_cdm_pools_path_html,
    render_line_chart_html,
    render_match_videos_block,
    render_mvp_card_html,
    render_newsfeed_filtered_html,
    render_newsfeed_html,
    render_pro_bracket,
    render_ticker_html,
    render_track_record_trophy_html,
    render_wc_history_html,
    render_youtube_embed_html,
)

T = UI_THEME
OUTCOME_IDX = {"H": 0, "D": 1, "A": 2}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {{
  font-family: 'IBM Plex Sans', sans-serif;
  background: #030712;
  color: {T['text']};
}}
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(ellipse 120% 80% at 50% -20%, rgba(59,130,246,0.12), transparent 55%),
              radial-gradient(ellipse 80% 50% at 100% 50%, rgba(245,158,11,0.06), transparent 50%),
              #030712;
}}
.main .block-container {{ padding-top: 0.5rem; max-width: 1480px; }}
#MainMenu, footer {{ visibility: hidden; height: 0; }}
/* Ne pas masquer header — contient le bouton native pour rouvrir la sidebar */
header[data-testid="stHeader"] {{
  visibility: visible !important;
  background: rgba(3, 7, 18, 0.92) !important;
  border-bottom: 1px solid #1e293b;
}}
.main-nav-bar {{
  display: flex; gap: 6px; flex-wrap: wrap; margin: 0.35rem 0 0.85rem;
  padding: 8px 10px; background: #0f172a; border: 1px solid #334155; border-radius: 8px;
}}

.bb-header {{
  background: linear-gradient(135deg, #0a0e1a 0%, #141b2d 45%, #0f172a 100%);
  border: 1px solid #334155; border-left: 4px solid {T['gold']};
  border-radius: 2px; padding: 1.1rem 1.4rem; margin-bottom: 0.6rem;
  box-shadow: 0 4px 24px rgba(0,0,0,0.45);
}}
.bb-title {{
  color: {T['gold']}; font-size: 0.7rem; letter-spacing: 0.22em;
  text-transform: uppercase; font-weight: 600;
}}
.bb-match {{ color: {T['text']}; font-size: 1.65rem; font-weight: 700; margin: 0.15rem 0; letter-spacing: -0.02em; }}
.bb-meta {{ color: {T['muted']}; font-size: 0.82rem; line-height: 1.5; }}
.bb-stakes {{
  margin-top: 0.5rem; padding: 0.45rem 0.7rem; background: rgba(59,130,246,0.08);
  border-left: 2px solid {T['accent']}; font-size: 0.8rem; color: #cbd5e1;
}}
.weather-pill {{
  display: inline-block; background: #1e293b; padding: 4px 10px; border-radius: 2px;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #7dd3fc; margin-right: 6px;
}}

.pitch {{
  background: linear-gradient(180deg, {T['pitch']} 0%, #14532d 55%, #166534 100%);
  border: 2px solid #22c55e; border-radius: 2px; padding: 1rem 1.1rem;
  min-height: 300px; color: #fff; box-shadow: inset 0 0 40px rgba(0,0,0,0.35);
}}
.pitch-team {{ font-size: 0.95rem; font-weight: 700; margin-bottom: 0.35rem; }}
.pitch-fmt {{ color: #86efac; font-size: 0.75rem; font-weight: 500; }}
.pitch-player {{
  display: inline-block; background: rgba(0,0,0,0.45); padding: 3px 7px;
  border-radius: 2px; margin: 2px; font-size: 0.7rem; border: 1px solid rgba(255,255,255,0.1);
}}
.pitch-divider {{ border: none; border-top: 1px dashed rgba(255,255,255,0.25); margin: 0.7rem 0; }}
.pitch-score {{ margin-top: 0.9rem; font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; color: #fde047; }}

.panel {{
  background: rgba(15,23,42,0.72); border: 1px solid rgba(51,65,85,0.85); border-radius: 10px;
  padding: 1rem 1.15rem; margin-bottom: 0.65rem;
  backdrop-filter: blur(12px);
  box-shadow: 0 4px 24px rgba(0,0,0,0.35);
}}
.panel-title {{
  color: {T['gold']}; font-size: 0.68rem; letter-spacing: 0.18em;
  text-transform: uppercase; margin-bottom: 0.6rem; font-weight: 600;
}}

.badge-h1 {{
  background: {T['red']}; color: #fff; padding: 5px 12px; border-radius: 2px;
  font-weight: 700; font-size: 0.78rem; animation: pulse 1.2s infinite;
}}
.badge-sharp {{ background: {T['green']}; color: #052e16; padding: 5px 12px; border-radius: 2px; font-weight: 700; font-size: 0.78rem; }}
.badge-sharp-red {{ background: {T['red']}; color: #fff; padding: 5px 12px; border-radius: 2px; font-weight: 700; font-size: 0.78rem; }}
.badge-edge {{ background: {T['gold']}; color: #1a1a1a; padding: 4px 10px; border-radius: 2px; font-weight: 700; font-size: 0.75rem; margin: 2px; display: inline-block; }}
.badge-live {{ background: #166534; color: #4ade80; padding: 2px 8px; border-radius: 2px; font-size: 0.65rem; font-weight: 700; letter-spacing: 0.1em; }}

.health-row {{ font-size: 0.8rem; color: {T['muted']}; margin: 3px 0; }}
.status-online {{ color: {T['green']}; font-weight: 600; }}
.status-offline {{ color: {T['red']}; font-weight: 600; }}
.status-fallback {{ color: {T['gold']}; font-weight: 600; }}
.status-disabled {{ color: #64748b; font-weight: 600; }}
.status-demo {{ color: {T['gold']}; font-weight: 600; }}

.terminal {{
  font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; background: #0d1117;
  color: #8b949e; padding: 0.55rem; border-radius: 2px; max-height: 180px; overflow-y: auto;
  border: 1px solid #21262d;
}}

.bb-table-scroll {{ overflow-x: auto; margin: 0.4rem 0; }}
table.bloomberg-table {{
  width: 100%; border-collapse: collapse; font-size: 0.8rem;
  font-family: 'IBM Plex Mono', monospace; background: #0f172a !important;
}}
table.bloomberg-table th {{
  background: #1e293b !important; color: {T['gold']} !important; text-transform: uppercase;
  letter-spacing: 0.1em; font-size: 0.68rem; padding: 8px 10px;
  text-align: left; border: none; font-weight: 600;
}}
table.bloomberg-table td {{
  padding: 7px 10px; border-bottom: 1px solid #1e293b !important;
  color: {T['text']} !important; background: #0f172a !important;
}}
table.bloomberg-table tr:hover td {{ background: rgba(59,130,246,0.10) !important; }}
table.bloomberg-table td.cell-pos {{ color: #4ade80; font-weight: 700; }}
table.bloomberg-table td.cell-neg {{ color: #f87171; font-weight: 700; }}
table.bloomberg-table td.cell-edge {{ color: #4ade80; font-weight: 700; background: rgba(34,197,94,0.12); }}

.shap-row {{ display: flex; align-items: center; gap: 8px; margin: 6px 0; font-size: 0.78rem; }}
.shap-label {{ width: 140px; color: {T['muted']}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.shap-track {{ flex: 1; height: 8px; background: #1e293b; border-radius: 1px; overflow: hidden; }}
.shap-fill {{ height: 100%; border-radius: 1px; }}
.shap-val {{ width: 52px; text-align: right; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; }}

.script-box {{
  background: #0d1117; border: 1px solid #30363d; border-radius: 2px;
  padding: 1rem; font-size: 0.88rem; line-height: 1.55; color: #c9d1d9;
}}
.metric-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
.metric-cell {{
  background: #0f172a; border: 1px solid #334155; padding: 0.6rem; border-radius: 2px; text-align: center;
}}
.metric-cell .lbl {{ font-size: 0.65rem; color: {T['muted']}; text-transform: uppercase; letter-spacing: 0.08em; }}
.metric-cell .val {{ font-size: 1.25rem; font-weight: 700; color: {T['text']}; font-family: 'IBM Plex Mono', monospace; }}

.info-grid {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-top: 0.6rem; }}
.info-chip {{
  background: rgba(30,41,59,0.85); border: 1px solid #334155; border-radius: 2px;
  padding: 0.45rem 0.55rem; font-size: 0.74rem;
}}
.info-chip .lbl {{ color: {T['muted']}; font-size: 0.62rem; text-transform: uppercase; letter-spacing: 0.08em; }}
.info-chip .val {{ color: {T['text']}; font-weight: 600; margin-top: 2px; }}

@keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:0.6}} }}
div[data-testid="stMetricValue"] {{ font-size: 1.2rem; font-family: 'IBM Plex Mono', monospace; }}

/* Onglets — contraste élevé */
.stTabs [data-baseweb="tab-list"] {{
  gap: 6px; background: #1e293b; padding: 6px 8px; border-radius: 4px;
  border-bottom: 2px solid #334155;
}}
.stTabs [data-baseweb="tab"] {{
  font-size: 0.82rem; letter-spacing: 0.04em; font-weight: 600;
  color: #cbd5e1 !important; background: transparent !important;
  padding: 8px 16px !important; border-radius: 3px;
}}
.stTabs [data-baseweb="tab"]:hover {{
  color: #f1f5f9 !important; background: rgba(59,130,246,0.12) !important;
}}
.stTabs [aria-selected="true"] {{
  color: {T['gold']} !important; background: rgba(212,175,55,0.12) !important;
  border-bottom: 2px solid {T['gold']} !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {T['gold']} !important; }}
.stTabs [data-baseweb="tab-border"] {{ background-color: #334155 !important; }}

/* Arbre compétition */
.comp-tree {{ display: flex; flex-direction: column; gap: 8px; max-height: 72vh; overflow-y: auto; }}
.pool-card {{
  background: #0f172a; border: 1px solid #334155; border-left: 3px solid {T['gold']};
  border-radius: 3px; padding: 0.55rem 0.65rem;
}}
.pool-head {{ color: {T['gold']}; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em; margin-bottom: 0.35rem; }}
.team-row {{
  display: flex; align-items: center; justify-content: space-between;
  font-size: 0.76rem; padding: 2px 0; color: {T['text']};
}}
.team-row .pts {{ color: {T['muted']}; font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; }}
.match-card {{
  background: #0f172a; border: 1px solid #334155; border-radius: 3px;
  padding: 0.5rem 0.65rem; margin-bottom: 5px; font-size: 0.78rem;
}}
.match-card.past {{ border-left: 3px solid #22c55e; }}
.match-card.future {{ border-left: 3px solid #3b82f6; }}
.match-card.selected {{ background: rgba(59,130,246,0.15); border-color: {T['gold']}; }}
.match-card .mc-date {{ color: {T['muted']}; font-size: 0.68rem; font-family: 'IBM Plex Mono', monospace; }}
.match-card .mc-teams {{ font-weight: 600; margin: 3px 0; }}
.match-card .mc-meta {{ color: {T['muted']}; font-size: 0.68rem; }}
.flag-img {{ width: 18px; height: 13px; vertical-align: middle; margin-right: 5px; border-radius: 1px; }}
.detail-block {{ background: #0d1117; border: 1px solid #30363d; border-radius: 3px; padding: 0.75rem; margin-top: 0.5rem; }}
.hub-fixture {{
  display: grid; grid-template-columns: 72px 1fr 52px 1fr; gap: 6px; align-items: center;
}}

/* Ticker Bloomberg */
.bb-ticker-wrap {{
  overflow: hidden; background: #0a0e1a; border: 1px solid #334155;
  border-left: 3px solid {T['gold']}; margin-bottom: 0.5rem; height: 32px;
}}
.bb-ticker {{
  display: inline-block; white-space: nowrap; animation: ticker-scroll 45s linear infinite;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: {T['text']}; line-height: 32px; padding-left: 100%;
}}
.bb-ticker-label {{
  color: {T['gold']}; font-weight: 700; margin-right: 12px; letter-spacing: 0.1em;
}}
@keyframes ticker-scroll {{
  0% {{ transform: translateX(0); }}
  100% {{ transform: translateX(-50%); }}
}}

/* Newsfeed */
.news-card {{
  display: block; padding: 0.65rem 0.75rem; margin-bottom: 0.45rem;
  background: rgba(15,23,42,0.9); border: 1px solid #334155; border-radius: 3px;
  text-decoration: none; color: inherit; transition: border-color 0.15s;
}}
.news-card:hover {{ border-color: {T['gold']}; }}
.news-title {{ color: {T['gold']}; font-size: 0.85rem; font-weight: 600; line-height: 1.35; }}
.news-meta {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; color: {T['muted']}; margin-top: 4px; }}
.news-source {{ color: #7dd3fc; }}
.news-link {{ font-size: 0.72rem; color: {T['accent']}; margin-top: 4px; }}
.news-empty {{ color: {T['muted']}; font-size: 0.8rem; padding: 0.5rem; }}

/* Track record trophies */
.trophy-card {{
  background: linear-gradient(135deg, #141b2d, #0f172a); border: 1px solid #334155;
  border-left: 3px solid {T['gold']}; padding: 0.65rem 0.85rem; margin-bottom: 0.5rem; border-radius: 3px;
}}
.trophy-rank {{ font-size: 1.1rem; margin-bottom: 0.2rem; }}
.trophy-match {{ font-weight: 700; color: {T['text']}; }}
.trophy-score {{ font-size: 0.82rem; color: {T['muted']}; margin-top: 0.25rem; }}
.trophy-meta {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: #7dd3fc; margin-top: 0.2rem; }}

/* MVP cards */
.mvp-card {{
  background: rgba(245,158,11,0.08); border: 1px solid {T['gold']}; border-radius: 4px;
  padding: 0.75rem 1rem; margin-bottom: 0.5rem;
}}
.mvp-team {{ font-size: 0.65rem; color: {T['gold']}; letter-spacing: 0.12em; text-transform: uppercase; }}
.mvp-player {{ font-size: 1.15rem; font-weight: 700; color: {T['text']}; margin: 0.2rem 0; }}
.mvp-stats {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: {T['muted']}; }}

/* Fund performance */
.fund-widget {{
  background: linear-gradient(135deg, #0f172a, #141b2d); border: 1px solid #334155;
  border-top: 3px solid {T['gold']}; padding: 1rem 1.2rem; margin-bottom: 0.75rem; border-radius: 4px;
}}
.fund-title {{ font-size: 0.68rem; color: {T['gold']}; letter-spacing: 0.15em; text-transform: uppercase; }}
.fund-roi {{ font-size: 2rem; font-weight: 700; font-family: 'IBM Plex Mono', monospace; margin: 0.3rem 0; }}
.fund-meta {{ font-size: 0.78rem; color: {T['muted']}; }}
.fund-disclaimer {{ font-size: 0.65rem; color: #64748b; margin-top: 0.4rem; }}

.blind-replay {{ background: #0d1117; border: 1px solid #30363d; padding: 0.85rem; font-size: 0.85rem; line-height: 1.6; }}
.yt-embed-wrap {{ margin-top: 0.75rem; }}
.hub-fixture {{
  padding: 5px 6px; border-bottom: 1px solid #1e293b; font-size: 0.74rem;
}}
.hub-fixture .sc {{ font-family: 'IBM Plex Mono', monospace; font-weight: 700; text-align: center; color: {T['gold']}; }}
.hub-fixture .dt {{ color: {T['muted']}; font-size: 0.65rem; }}
.hub-note {{ color: {T['muted']}; font-size: 0.72rem; margin: 0.4rem 0 0.8rem; line-height: 1.45; }}

.pitch-line {{
  display: flex; justify-content: space-around; align-items: center;
  min-height: 52px; padding: 4px 8px;
}}
.pitch-slot {{
  background: rgba(0,0,0,0.5); border: 1px solid rgba(255,255,255,0.2);
  border-radius: 4px; padding: 4px 6px; text-align: center; min-width: 58px;
  font-size: 0.62rem; line-height: 1.25;
}}
.pitch-slot .ps-role {{ display: block; color: #86efac; font-weight: 700; font-size: 0.58rem; }}
.pitch-slot .ps-name {{ display: block; color: #fff; font-weight: 600; }}
.pitch-slot .ps-ovr {{ display: block; color: #fde047; font-family: 'IBM Plex Mono', monospace; font-weight: 700; }}

.fifa-card {{
  background: linear-gradient(145deg, #1a2744 0%, #0f172a 55%, #1e3a5f 100%);
  border: 2px solid {T['gold']}; border-radius: 6px; padding: 0.85rem 1rem;
  max-width: 320px; box-shadow: 0 8px 28px rgba(0,0,0,0.45);
}}
.fifa-card .fc-head {{ display: flex; justify-content: space-between; align-items: flex-start; }}
.fifa-card .fc-ovr {{
  font-size: 2.2rem; font-weight: 800; color: {T['gold']};
  font-family: 'IBM Plex Mono', monospace; line-height: 1;
}}
.fifa-card .fc-pos {{ color: #94a3b8; font-size: 0.72rem; letter-spacing: 0.15em; }}
.fifa-card .fc-name {{ font-size: 1.05rem; font-weight: 700; color: #f8fafc; margin-top: 0.35rem; }}
.fifa-card .fc-team {{ color: {T['muted']}; font-size: 0.75rem; margin-bottom: 0.55rem; }}
.fifa-stat-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
.fifa-stat {{
  background: rgba(15,23,42,0.85); border: 1px solid #334155; border-radius: 3px;
  padding: 5px 6px; text-align: center;
}}
.fifa-stat .k {{ display: block; color: #64748b; font-size: 0.58rem; letter-spacing: 0.08em; }}
.fifa-stat .v {{ display: block; color: #e2e8f0; font-weight: 700; font-family: 'IBM Plex Mono', monospace; }}
.fifa-meta {{ margin-top: 0.5rem; font-size: 0.68rem; color: #94a3b8; line-height: 1.45; }}

.team-dossier {{
  background: #0d1117; border: 1px solid #30363d; border-radius: 4px;
  padding: 0.75rem; margin-bottom: 0.5rem;
}}
.team-dossier .td-title {{ color: {T['gold']}; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em; margin-bottom: 0.4rem; }}
.team-dossier .td-row {{ font-size: 0.78rem; color: #cbd5e1; margin: 2px 0; }}
.team-dossier .td-form {{ font-family: 'IBM Plex Mono', monospace; color: #4ade80; font-weight: 700; }}

.score-hero {{
  display: flex; align-items: center; justify-content: center; gap: 1.2rem;
  padding: 1rem 1.4rem; margin: 0.6rem 0 0.8rem;
  background: linear-gradient(180deg, #0f172a 0%, #0a0e17 100%);
  border: 1px solid #334155; border-radius: 4px;
}}
.score-hero .sh-team {{ flex: 1; text-align: center; font-size: 1.05rem; font-weight: 700; }}
.score-hero .sh-mid {{ text-align: center; min-width: 140px; }}
.score-hero .sh-sc {{
  font-family: 'IBM Plex Mono', monospace; font-size: 2.6rem; font-weight: 800;
  color: {T['gold']}; letter-spacing: 0.08em; line-height: 1;
}}
.score-hero .sh-sc.vs {{ color: #475569; font-size: 1.8rem; }}
.status-badge {{
  display: inline-block; padding: 4px 12px; border-radius: 3px;
  font-size: 0.68rem; font-weight: 800; letter-spacing: 0.14em; margin-bottom: 0.35rem;
}}
.status-badge.done {{ background: #14532d; color: #4ade80; border: 1px solid #22c55e; }}
.status-badge.soon {{ background: #1e3a5f; color: #7dd3fc; border: 1px solid #3b82f6; }}
.status-badge.live {{ background: #450a0a; color: #fca5a5; border: 1px solid {T['red']}; animation: pulse 1.2s infinite; }}
.status-badge.imminent {{ background: #1e3a5f; color: #93c5fd; border: 1px solid #3b82f6; }}

.pitch-slot.skeleton {{ border-style: dashed; opacity: 0.88; }}
.pitch-note {{ margin-top: 0.45rem; font-size: 0.65rem; color: #86efac; opacity: 0.85; }}

.merge-panel {{ background: #0d1117; border: 1px solid #30363d; border-radius: 4px; padding: 0.85rem; margin: 0.5rem 0; }}
.merge-panel .mp-title {{ color: {T['gold']}; font-size: 0.68rem; letter-spacing: 0.14em; font-weight: 700; margin-bottom: 0.5rem; }}
.merge-reason {{ font-size: 0.74rem; color: #94a3b8; margin: 3px 0; padding-left: 0.5rem; border-left: 2px solid #334155; }}
.merge-conf {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #4ade80; }}

.tree-champ-row {{
  display: flex; align-items: center; justify-content: space-between;
  padding: 6px 10px; border-bottom: 1px solid #1e293b; font-size: 0.78rem;
}}
.tree-champ-row .pct {{ font-family: 'IBM Plex Mono', monospace; color: {T['gold']}; font-weight: 700; }}
.tree-fix {{
  display: grid; grid-template-columns: 72px 1fr 88px 1fr 120px; gap: 6px; align-items: center;
  padding: 5px 6px; border-bottom: 1px solid #1e293b; font-size: 0.72rem;
}}
.tree-fix.done {{ background: rgba(34,197,94,0.06); }}
.tree-fix .prob {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.65rem; color: #94a3b8; }}

.timeline-card {{
  border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; margin-bottom: 8px;
  background: rgba(15,23,42,0.6); transition: border-color 0.15s;
}}
.timeline-card:hover {{ border-color: #475569; }}
.timeline-card.sel {{ border-color: #3b82f6; background: rgba(59,130,246,0.06); border-left: 3px solid #3b82f6; }}
.timeline-card.done {{ border-left: 3px solid #22c55e; }}
.timeline-card.live {{ border-left: 3px solid #ef4444; }}
.timeline-card .tl-ko {{ font-size: 0.72rem; color: {T['muted']}; font-family: 'IBM Plex Mono', monospace; }}
.timeline-card .tl-body {{ font-size: 0.85rem; margin: 4px 0; }}
.timeline-card .tl-prob {{ font-size: 0.7rem; color: #94a3b8; font-family: 'IBM Plex Mono', monospace; }}
.home-section {{
  margin: 1.35rem 0 0.75rem; padding-top: 1rem; border-top: 1px solid #1e293b;
}}
.home-section h3 {{
  margin: 0 0 0.65rem; font-size: 0.95rem; font-weight: 700; color: #e2e8f0;
  letter-spacing: 0.02em;
}}
.stat-lineage {{
  background: #0d1117; border: 1px solid #30363d; border-radius: 6px;
  padding: 0.75rem 0.9rem; margin: 0.5rem 0 0.85rem; font-size: 0.76rem; line-height: 1.5;
}}
.stat-lineage .sl-title {{
  color: {T['gold']}; font-size: 0.68rem; letter-spacing: 0.12em; font-weight: 700; margin-bottom: 0.45rem;
}}
.stat-lineage .sl-row {{ color: #94a3b8; margin: 4px 0; padding-left: 0.45rem; border-left: 2px solid #334155; }}
.stat-lineage .sl-row b {{ color: #cbd5e1; }}
.rules-box {{
  font-size: 0.78rem; color: #cbd5e1; line-height: 1.55; padding: 10px 12px;
  border-left: 3px solid {T['gold']}; background: rgba(15,23,42,0.5); border-radius: 0 8px 8px 0;
  margin-bottom: 0.75rem;
}}
.bracket-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 0.7rem;
}}
.bracket-cell {{
  border: 1px dashed #334155; border-radius: 6px; padding: 8px; text-align: center; color: #94a3b8;
}}
.cdm-comp-wrap {{ margin: 0.75rem 0 1rem; }}
.cdm-ko-banner {{
  text-align: center; padding: 0.65rem; margin-bottom: 0.75rem;
  background: linear-gradient(180deg, rgba(245,158,11,0.08) 0%, transparent 100%);
  border: 1px solid #334155; border-radius: 8px;
}}
.cdm-ko-bracket {{
  text-align: center; padding: 0.65rem; margin-bottom: 0.75rem;
  background: linear-gradient(180deg, rgba(59,130,246,0.06) 0%, transparent 100%);
  border: 1px solid #334155; border-radius: 8px;
}}
.cdm-ko-grid {{
  display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; margin-top: 8px; align-items: start;
}}
.cdm-ko-col {{ text-align: left; }}
.cdm-ko-head {{ font-size: 0.62rem; color: {T['gold']}; letter-spacing: 0.1em; margin-bottom: 4px; }}
.brk-slot {{
  font-size: 0.62rem; color: #94a3b8; padding: 3px 6px; border-left: 2px solid #334155; margin: 2px 0;
}}
.brk-slot.brk-empty {{ opacity: 0.5; font-style: italic; }}
.brk-slot.brk-hl {{ border-left-color: {T['gold']}; color: #fde68a; background: rgba(251,191,36,0.08); }}
.cdm-ko-outlook {{ margin: 0.5rem 0; font-size: 0.72rem; color: #cbd5e1; text-align: left; }}
.cdm-ko-outlook-row {{ padding: 2px 0; }}
.wc-hist-wrap {{ font-size: 0.78rem; }}
.wc-hist-row {{ display: flex; gap: 0.75rem; padding: 0.35rem 0; border-bottom: 1px solid #1e293b; flex-wrap: wrap; }}
.wc-hist-year {{ color: {T['gold']}; font-weight: 700; min-width: 3rem; }}
.wc-hist-winner {{ min-width: 8rem; }}
.wc-hist-meta {{ color: #94a3b8; }}
.radar-compact {{ max-width: 300px; margin: 0 auto; }}
.cdm-ko-mid {{ font-size: 1.4rem; color: {T['gold']}; padding: 1rem 0.5rem; }}
.yt-thumb-card:hover img {{ opacity: 0.92; filter: brightness(1.05); }}
.enjeux-scenario {{
  font-size: 0.78rem; color: #cbd5e1; line-height: 1.5; padding: 8px 10px; margin: 6px 0;
  background: rgba(15,23,42,0.55); border-radius: 6px; border-left: 3px solid {T['accent']};
}}
.enjeux-pool-head {{ font-size: 0.8rem; color: #e2e8f0; margin-bottom: 8px; }}
.pitch-warn {{
  background: rgba(245,158,11,0.12); border: 1px solid {T['gold']}; color: #fde68a;
  font-size: 0.75rem; padding: 6px 10px; border-radius: 4px; margin-bottom: 0.5rem;
}}
.cdm-ko-title {{ font-size: 1.05rem; font-weight: 800; letter-spacing: 0.12em; color: #f8fafc; }}
.cdm-ko-sub {{ font-size: 0.68rem; color: {T['gold']}; margin-top: 2px; }}
.cdm-ko-note {{ font-size: 0.62rem; color: #64748b; margin-top: 4px; }}
.pro-brk-wrap {{
  margin: 0.75rem 0 1rem; padding: 0.75rem;
  background: linear-gradient(180deg, rgba(15,23,42,0.9) 0%, rgba(3,7,18,0.95) 100%);
  border: 1px solid #1e293b; border-radius: 10px;
}}
.pro-brk-title {{ font-size: 0.95rem; font-weight: 800; letter-spacing: 0.14em; color: #f8fafc; text-align: center; }}
.pro-brk-sub {{ font-size: 0.62rem; color: #64748b; text-align: center; margin-bottom: 0.5rem; }}
.pro-brk-diag {{
  font-size: 0.68rem; color: #94a3b8; text-align: center; padding: 4px 8px; margin-bottom: 0.5rem;
  background: rgba(30,41,59,0.5); border-radius: 4px;
}}
.pro-brk-grid {{ display: grid; grid-template-columns: 1fr auto 1fr; gap: 12px; align-items: start; }}
.pro-brk-col {{ min-width: 0; }}
.pro-brk-head {{ font-size: 0.62rem; color: {T['gold']}; letter-spacing: 0.1em; margin-bottom: 6px; font-weight: 700; }}
.pro-brk-match {{
  background: rgba(10,14,23,0.85); border: 1px solid #1e293b; border-radius: 8px;
  padding: 8px 10px; margin-bottom: 8px; font-size: 0.68rem;
}}
.pro-brk-codes {{ font-size: 0.55rem; color: #475569; margin-bottom: 4px; letter-spacing: 0.06em; }}
.pro-brk-row {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin: 2px 0; }}
.pro-brk-team {{
  flex: 1; padding: 3px 6px; border-left: 3px solid #334155; color: #e2e8f0;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.pro-brk-team.pro-brk-hl {{ color: #fde68a; background: rgba(251,191,36,0.08); }}
.pro-brk-pending {{ opacity: 0.35; font-style: italic; }}
.pro-brk-pct {{ font-size: 0.58rem; color: #94a3b8; flex-shrink: 0; }}
.pro-brk-bar-wrap {{ display: flex; height: 3px; border-radius: 2px; overflow: hidden; margin: 4px 0; background: #1e293b; }}
.pro-brk-bar-a {{ background: linear-gradient(90deg, #2563eb, #3b82f6); }}
.pro-brk-bar-b {{ background: linear-gradient(90deg, #64748b, #475569); }}
.pro-brk-mid {{ text-align: center; padding: 0.5rem; min-width: 4.5rem; }}
.pro-brk-trophy {{ font-size: 1.6rem; }}
.pro-brk-mid-lbl {{ font-size: 0.58rem; color: {T['gold']}; letter-spacing: 0.08em; }}
.pro-brk-mid-hint {{ font-size: 0.52rem; color: #475569; margin-top: 4px; }}
.pro-brk-legend {{ font-size: 0.58rem; color: #64748b; text-align: center; margin-top: 0.5rem; }}
.pro-brk-outlook {{ font-size: 0.72rem; color: #cbd5e1; margin: 0.5rem 0; text-align: left; }}
.pro-brk-outlook-row {{ padding: 2px 0; }}
.pro-brk-empty {{ font-size: 0.65rem; color: #475569; font-style: italic; padding: 8px; }}
.cdm-groups-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
}}
.cdm-comp-hint {{ font-size: 0.68rem; color: #64748b; margin-bottom: 0.5rem; }}
.cdm-team-cell {{ display: inline-flex; align-items: center; gap: 4px; min-width: 0; }}
.cdm-team-nm {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 7rem; }}
.cdm-flag {{ border-radius: 2px; flex-shrink: 0; }}
.cdm-fmt {{ font-size: 0.52rem; color: #475569; margin-left: 2px; }}
.cdm-group-foot {{ font-size: 0.5rem; color: #334155; margin-top: 4px; border-top: 1px dashed #1e293b; padding-top: 3px; }}
.cdm-team-row.rank-1 .cdm-team-nm {{ color: #fde68a; font-weight: 600; }}
.cdm-pools-path {{ margin: 0.75rem 0 1rem; }}
.cdm-pools-path-title {{
  font-size: 0.7rem; letter-spacing: 0.14em; color: {T['gold']}; margin-bottom: 0.5rem; font-weight: 700;
}}
.cdm-pools-path-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;
}}
@media (max-width: 1100px) {{ .cdm-pools-path-grid {{ grid-template-columns: repeat(3, 1fr); }} }}
.cdm-path-card {{
  background: #0a0e17; border: 1px solid #1e293b; border-radius: 6px; padding: 6px 8px; font-size: 0.65rem;
}}
.cdm-path-card.cdm-path-hl {{ border-color: {T['gold']}; background: rgba(245,158,11,0.06); }}
.cdm-path-head {{ color: {T['gold']}; font-weight: 700; letter-spacing: 0.1em; font-size: 0.58rem; margin-bottom: 4px; }}
.cdm-path-row {{ display: flex; justify-content: space-between; align-items: center; gap: 4px; padding: 2px 0; }}
.cdm-path-row.sub {{ opacity: 0.85; }}
.cdm-path-pct {{ color: #64748b; font-family: 'IBM Plex Mono', monospace; font-size: 0.55rem; }}
.cdm-path-ko {{ color: #475569; font-size: 0.52rem; margin: 0 0 4px 0; padding-left: 2px; }}
.radar-panel {{ min-height: 220px; max-width: 100%; }}
.radar-panel svg {{ max-height: 240px; width: 100%; }}
.comp-pool-head {{
  font-size: 0.62rem; font-weight: 700; letter-spacing: 0.12em; color: {T['gold']};
  border-bottom: 1px solid #334155; padding-bottom: 3px; margin-bottom: 4px;
}}
.comp-detail-bar {{
  background: rgba(245,158,11,0.08); border-left: 3px solid {T['gold']};
  padding: 8px 12px; margin: 0.75rem 0 0.5rem; border-radius: 0 6px 6px 0; font-size: 0.85rem;
}}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  gap: 8px !important; background: #0f172a; padding: 6px 8px; border-radius: 8px;
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
  font-weight: 600; font-size: 0.82rem;
}}
[data-testid="stTabs"] [aria-selected="true"] {{
  border-bottom: 2px solid {T['gold']} !important; color: {T['gold']} !important;
}}
@media (max-width: 1100px) {{ .cdm-groups-grid {{ grid-template-columns: repeat(3, 1fr); }} }}
@media (max-width: 800px) {{ .cdm-groups-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
.cdm-group-card {{
  background: #0a0e17; border: 1px solid #1e293b; border-radius: 6px; padding: 8px;
  font-size: 0.68rem;
}}
.cdm-group-head {{
  font-size: 0.62rem; font-weight: 700; letter-spacing: 0.14em; color: {T['gold']};
  border-bottom: 1px solid #334155; padding-bottom: 4px; margin-bottom: 6px;
}}
.cdm-team-row {{ display: flex; justify-content: space-between; padding: 2px 0; color: #e2e8f0; }}
.cdm-team-row .meta {{ color: #64748b; font-family: 'IBM Plex Mono', monospace; font-size: 0.6rem; }}
.cdm-fx-list {{ margin-top: 6px; border-top: 1px solid #1e293b; padding-top: 4px; }}
.cdm-fx {{
  display: grid; grid-template-columns: 1fr auto 1fr; gap: 2px 4px; align-items: center;
  padding: 3px 0; border-bottom: 1px solid rgba(30,41,59,0.5);
}}
.cdm-fx.sel {{ background: rgba(245,158,11,0.1); border-radius: 3px; }}
.cdm-fx .t {{ color: #cbd5e1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.cdm-fx .t.r {{ text-align: right; }}
.cdm-fx .sc {{ color: #fbbf24; font-weight: 700; font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem; }}
.cdm-fx .pr {{ color: #94a3b8; font-size: 0.58rem; font-family: 'IBM Plex Mono', monospace; text-align: center; }}
.cdm-fx .dt {{ grid-column: 1 / -1; color: #475569; font-size: 0.55rem; text-align: center; }}
.enjeux-risk {{ border-left: 3px solid #ef4444; padding: 6px 10px; margin: 4px 0; background: rgba(239,68,68,0.06); font-size: 0.76rem; }}
.enjeux-lead {{ border-left: 3px solid #22c55e; padding: 6px 10px; margin: 4px 0; background: rgba(34,197,94,0.06); font-size: 0.76rem; }}
.enjeux-match {{ border-left: 3px solid {T['gold']}; padding: 6px 10px; margin: 4px 0; background: rgba(245,158,11,0.06); font-size: 0.74rem; }}
.news-filter-hint {{ font-size: 0.72rem; color: #94a3b8; margin-bottom: 0.5rem; padding: 6px 8px; background: #1e293b; border-radius: 4px; }}

div[data-testid="stButton"] button[kind="secondary"] {{
  font-size: 0.74rem !important; text-align: left !important;
}}

/* ── Sidebar portfolio ── */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #0a0e17 0%, #0f172a 100%) !important;
  border-right: 1px solid #1e293b;
}}
section[data-testid="stSidebar"] .block-container {{
  padding-top: 1rem !important;
}}

/* Bouton natif Streamlit pour rouvrir la sidebar (souvent difficile à voir) */
[data-testid="stSidebarCollapsedControl"] {{
  background: rgba(245, 158, 11, 0.92) !important;
  color: #0f172a !important;
  border-radius: 0 6px 6px 0 !important;
  min-width: 2rem !important;
  z-index: 999999 !important;
  box-shadow: 2px 0 12px rgba(0,0,0,0.45) !important;
}}
[data-testid="stSidebarCollapsedControl"]:hover {{
  background: #fbbf24 !important;
}}

.sb-brand {{
  padding: 0.85rem 0.75rem; margin-bottom: 0.75rem;
  background: linear-gradient(135deg, rgba(245,158,11,0.12) 0%, rgba(59,130,246,0.08) 100%);
  border: 1px solid #334155; border-radius: 8px;
}}
.sb-brand .logo {{ font-size: 1.15rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em; }}
.sb-brand .tag {{ font-size: 0.68rem; color: {T['muted']}; margin-top: 2px; line-height: 1.4; }}
.sb-brand .ver {{ font-size: 0.62rem; color: {T['gold']}; letter-spacing: 0.14em; text-transform: uppercase; margin-top: 6px; }}

.sb-section {{
  font-size: 0.62rem; font-weight: 700; letter-spacing: 0.16em;
  text-transform: uppercase; color: #64748b; margin: 0.85rem 0 0.4rem 0.35rem;
}}
.sb-scope-pill {{
  display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.68rem; font-weight: 600;
  background: rgba(245,158,11,0.15); color: {T['gold']}; border: 1px solid rgba(245,158,11,0.35);
  margin-bottom: 0.5rem;
}}
.sb-stat-grid {{
  display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 0.5rem 0 0.75rem;
}}
.sb-stat {{
  background: #0f172a; border: 1px solid #1e293b; border-radius: 6px;
  padding: 0.5rem 0.55rem; text-align: center;
}}
.sb-stat .n {{ font-size: 1.1rem; font-weight: 700; color: #f1f5f9; font-family: 'IBM Plex Mono', monospace; }}
.sb-stat .l {{ font-size: 0.58rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2px; }}

.sb-api-row {{
  display: flex; align-items: center; justify-content: space-between;
  font-size: 0.74rem; padding: 5px 8px; margin: 2px 0;
  background: #0f172a; border-radius: 4px; border: 1px solid #1e293b;
}}
.sb-api-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 6px; }}
.sb-api-dot.on {{ background: #22c55e; box-shadow: 0 0 6px #22c55e; }}
.sb-api-dot.off {{ background: #ef4444; }}
.sb-api-dot.dis {{ background: #475569; }}
.sb-api-dot.wait {{ background: #f59e0b; }}

.sb-nav-btn {{
  margin-bottom: 4px;
}}
.sb-quick-row {{
  display: flex; gap: 6px; margin: 0.5rem 0;
}}
.sb-match-chip {{
  font-size: 0.7rem; padding: 6px 10px; margin: 0.35rem 0 0.6rem;
  background: rgba(59,130,246,0.12); border: 1px solid #334155; border-radius: 6px; color: #cbd5e1;
}}
.compact-crumb {{
  font-size: 0.78rem; color: {T['muted']}; margin: 0 0 0.75rem 0; padding-bottom: 0.35rem;
  border-bottom: 1px solid #1e293b;
}}

.page-header {{
  margin: 0.25rem 0 0.75rem 0; padding-bottom: 0.5rem; border-bottom: 1px solid #1e293b;
}}
.page-header h1 {{
  font-size: 1.35rem; font-weight: 700; color: #f8fafc; margin: 0; letter-spacing: -0.02em;
}}
.page-header .sub {{ font-size: 0.78rem; color: {T['muted']}; margin-top: 4px; }}

.bar-chart-html {{ padding: 0.25rem 0; }}

.sync-banner {{
  padding: 0.45rem 0.85rem; border-radius: 4px; font-size: 0.78rem; margin-bottom: 0.5rem;
  font-family: 'IBM Plex Mono', monospace;
}}
.sync-banner.running {{
  background: rgba(59,130,246,0.12); border: 1px solid #3b82f6; color: #93c5fd;
}}
.sync-banner.done {{
  background: rgba(34,197,94,0.1); border: 1px solid #22c55e; color: #86efac;
}}

.app-hero {{
  background: linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(30,41,59,0.55) 100%);
  border: 1px solid rgba(51,65,85,0.9); border-radius: 12px;
  padding: 1rem 1.35rem; margin-bottom: 0.65rem;
  box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}}
.app-hero h1 {{ margin: 0; font-size: 1.5rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.03em; }}
.app-hero .sub {{ color: {T['muted']}; font-size: 0.78rem; margin-top: 4px; }}
.app-hero .crumb {{ font-size: 0.74rem; color: {T['gold']}; margin-top: 10px; font-family: 'IBM Plex Mono', monospace; }}

div[data-testid="stButton"] > button {{
  border-radius: 8px !important; font-weight: 600 !important;
}}
div[data-testid="stButton"] > button[kind="primary"] {{
  background: linear-gradient(135deg, #f59e0b, #d97706) !important;
  border: none !important; color: #0f172a !important;
}}
div[data-testid="stButton"] > button[kind="secondary"] {{
  background: rgba(15,23,42,0.85) !important; border: 1px solid #334155 !important; color: #e2e8f0 !important;
}}
div[data-testid="stSpinner"] {{ opacity: 0.3 !important; }}

.nav-bar {{
  display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 0.75rem;
}}
.nav-pill {{
  padding: 6px 14px; border-radius: 6px; font-size: 0.78rem; font-weight: 600;
  border: 1px solid #334155; background: #0f172a; color: #94a3b8;
}}
.nav-pill.active {{
  background: rgba(245,158,11,0.14); border-color: {T['gold']}; color: {T['gold']};
}}

.toolbar {{
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  margin-bottom: 0.6rem; padding: 0.5rem 0;
}}
</style>
"""


# ---------------------------------------------------------------------------
# Cache UI (fluidité)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=60, show_spinner=False)
def _cached_ticker_items(_match_ids: tuple[str, ...], _db_rev: str) -> list[str]:
    try:
        # Utilise un sous-ensemble pour éviter un scan DB inutile
        df = filtered[filtered["match_id"].astype(str).isin(set(_match_ids))].copy()
        return get_ticker_items(df, limit=12)
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def _cached_pnl_stats(_db_rev: str) -> dict:
    return simulate_kelly_pnl(limit=350)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_track_record_best(_db_rev: str, n: int = 5) -> pd.DataFrame:
    return get_track_record(n, best=True)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_track_record_worst(_db_rev: str, n: int = 5) -> pd.DataFrame:
    return get_track_record(n, worst=True)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_match_radar(home: str, away: str, ref_iso: str, _db_rev: str) -> tuple[dict[str, float], dict[str, float]]:
    return compute_match_radar_metrics(home, away, ref_iso)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_play_probs(team: str, competition: str, league: str | None, ref_iso: str, _db_rev: str) -> pd.DataFrame:
    return _estimate_play_probs(team=team, competition=competition, league=league, ref_date_iso=ref_iso)

st.set_page_config(
    page_title=f"{PROJECT_NAME} — World Cup",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _app_password() -> str:
    try:
        sec = st.secrets.get("APP_PASSWORD", "")
        if sec:
            return str(sec)
    except Exception:
        pass
    return (
        os.getenv("APP_PASSWORD")
        or os.getenv("POLLUX_APP_PASSWORD")
        or get_settings().app_password
        or "cdm"
    )


def _require_auth() -> None:
    if st.session_state.get("pollux_authenticated"):
        return
    st.markdown(
        f'<div style="max-width:420px;margin:4rem auto 1.5rem;text-align:center;">'
        f"<h1>{PROJECT_NAME}</h1>"
        f'<p style="opacity:.75;margin:0">Accès restreint — mot de passe requis</p></div>',
        unsafe_allow_html=True,
    )
    with st.form("pollux_auth", clear_on_submit=False):
        pwd = st.text_input("Mot de passe", type="password")
        if st.form_submit_button("Entrer", use_container_width=True):
            if pwd == _app_password():
                st.session_state.pollux_authenticated = True
                st.rerun()
            else:
                st.error("Mot de passe incorrect")
    st.stop()


_require_auth()
st.markdown(CSS, unsafe_allow_html=True)
settings = get_settings()
settings.ensure_dirs()

for key, default in [("sync_logs", []), ("market_bundle", None), ("sharp", {}), ("api_status", {})]:
    if key not in st.session_state:
        st.session_state[key] = default

_pending_ui_logs: deque[str] = deque(maxlen=80)
_pending_ui_logs_lock = threading.Lock()


def _drain_pending_ui_logs() -> None:
    """Merge logs from background threads into session_state (main thread only)."""
    with _pending_ui_logs_lock:
        pending = list(_pending_ui_logs)
        _pending_ui_logs.clear()
    if not pending:
        return
    logs = list(st.session_state.get("sync_logs") or [])
    for line in pending:
        if not logs or logs[-1] != line:
            logs.append(line)
    st.session_state.sync_logs = logs[-80:]


def _ui_log(level: str, msg: str) -> None:
    line = f"[{level}] {msg}"
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            logs = list(st.session_state.get("sync_logs") or [])
            if logs and logs[-1] == line:
                return
            logs.append(line)
            st.session_state.sync_logs = logs[-80:]
            return
    except Exception:
        pass
    with _pending_ui_logs_lock:
        if not _pending_ui_logs or _pending_ui_logs[-1] != line:
            _pending_ui_logs.append(line)


_drain_pending_ui_logs()


if "sync_cb_registered" not in st.session_state:
    register_sync_callback(_ui_log)
    st.session_state.sync_cb_registered = True


def render_table(
    df: pd.DataFrame,
    *,
    pct_cols: tuple[str, ...] = (),
    signed_pct_cols: tuple[str, ...] = (),
    highlight_col: str | None = None,
    highlight_thresh: float = 0.05,
) -> None:
    """HTML table renderer — bypasses pyarrow (no st.dataframe)."""
    if df is None or df.empty:
        st.caption("— no data —")
        return
    display = df.copy()
    for col in pct_cols:
        if col in display.columns:
            display[col] = display[col].apply(
                lambda v: f"{v:.1%}" if pd.notna(v) and isinstance(v, (int, float)) else "—"
            )
    for col in signed_pct_cols:
        if col in display.columns:
            display[col] = display[col].apply(
                lambda v: f"{v:+.1%}" if pd.notna(v) and isinstance(v, (int, float)) else "—"
            )

    html = display.to_html(escape=False, index=False, classes="bloomberg-table", border=0)

    if highlight_col and highlight_col in df.columns:
        for idx, val in enumerate(df[highlight_col]):
            if isinstance(val, (int, float)) and pd.notna(val) and val > highlight_thresh:
                cell_txt = display.iloc[idx][highlight_col]
                html = html.replace(f"<td>{cell_txt}</td>", f'<td class="cell-edge">{cell_txt}</td>', 1)
            elif isinstance(val, (int, float)) and pd.notna(val) and val < -highlight_thresh:
                cell_txt = display.iloc[idx][highlight_col]
                html = html.replace(f"<td>{cell_txt}</td>", f'<td class="cell-neg">{cell_txt}</td>', 1)

    for col in signed_pct_cols:
        if col not in df.columns:
            continue
        for idx, val in enumerate(df[col]):
            if not isinstance(val, (int, float)) or pd.notna(val) is False:
                continue
            cell_txt = display.iloc[idx][col]
            css = "cell-pos" if val > 0 else "cell-neg" if val < 0 else ""
            if css:
                html = html.replace(f"<td>{cell_txt}</td>", f'<td class="{css}">{cell_txt}</td>', 1)

    st.markdown(f'<div class="bb-table-scroll">{html}</div>', unsafe_allow_html=True)


def render_shap_bars(items: list[tuple[str, float]], *, color: str, title: str) -> None:
    st.markdown(f'<div class="panel-title">{title}</div>', unsafe_allow_html=True)
    if not items:
        st.caption("No SHAP drivers stored — run phase2 training.")
        return
    max_abs = max(abs(float(v)) for _, v in items) or 1.0
    rows_html = []
    for name, val in items:
        v = float(val)
        width = min(100, abs(v) / max_abs * 100)
        rows_html.append(
            f'<div class="shap-row"><span class="shap-label">{name}</span>'
            f'<div class="shap-track"><div class="shap-fill" style="width:{width}%;background:{color}"></div></div>'
            f'<span class="shap-val">{v:+.3f}</span></div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_metric_row(labels: tuple[str, ...], values: tuple[str, ...]) -> None:
    cells = "".join(
        f'<div class="metric-cell"><div class="lbl">{l}</div><div class="val">{v}</div></div>'
        for l, v in zip(labels, values)
    )
    st.markdown(f'<div class="metric-grid">{cells}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, ttl=60)
def _load_matches_db() -> pd.DataFrame:
    store = DataStore()
    with store.connection() as con:
        df = con.execute(
            """
            SELECT match_id, match_date, kickoff_ts, home_team, away_team, competition, league, venue,
                   home_score, away_score, is_neutral, is_knockout,
                   formation_home, formation_away
            FROM matches
            ORDER BY match_date DESC
            LIMIT 5000
            """
        ).df()
    if not df.empty:
        df["match_date"] = pd.to_datetime(df["match_date"])
    return df


def _ui_cache_rev(df: pd.DataFrame) -> str:
    """Révision stable — scores / KO uniquement (pas mtime DB ni cotes)."""
    if df is None or df.empty:
        return "0"
    parts: list[str] = []
    for r in df.sort_values("match_id").itertuples(index=False):
        parts.append("|".join([
            str(getattr(r, "match_id", "")),
            str(getattr(r, "home_score", "")),
            str(getattr(r, "away_score", "")),
            str(getattr(r, "kickoff_ts", "")),
        ]))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:20]


def _row_sig(row: pd.Series) -> str:
    return "|".join(
        str(row.get(k, ""))
        for k in ("match_id", "match_date", "kickoff_ts", "home_score", "away_score", "venue")
    )


@st.cache_data(ttl=45, show_spinner=False)
def _cached_system_health(_tick: str = "") -> dict:
    return get_system_health()


@st.cache_data(show_spinner=False, ttl=600)
def _cached_wc_groups_from_df(
    match_ids: tuple[str, ...],
    ui_rev: str,
    groups_rev: str = "wc2026-official-v2",
) -> dict[str, str]:
    store = DataStore()
    with store.connection() as con:
        df = con.execute(
            "SELECT * FROM matches WHERE match_id IN (SELECT UNNEST(?))",
            [list(match_ids)],
        ).df()
    if df.empty:
        return {}
    return infer_world_cup_groups(df)


@st.cache_data(show_spinner=False, ttl=600)
def _prepare_match_ctx_cached(
    match_id: str,
    row_sig: str,
    ui_rev: str,
    wc_groups_tuple: tuple[tuple[str, str], ...],
) -> dict:
    """Contexte match sans session_state — cache durable entre onglets."""
    wc_groups = dict(wc_groups_tuple)
    store = DataStore()
    with store.connection() as con:
        mdf = con.execute("SELECT * FROM matches WHERE match_id = ?", [match_id]).df()
    if mdf.empty:
        return {}
    row = mdf.iloc[0]
    demo_raw = _build_match_demo(match_id, ui_rev)
    kickoff = pd.Timestamp(row["match_date"]).to_pydatetime().replace(tzinfo=timezone.utc)
    if pd.notna(row.get("kickoff_ts")):
        kickoff = pd.Timestamp(row["kickoff_ts"]).to_pydatetime()
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
    mins_to_ko = (kickoff - datetime.now(timezone.utc)).total_seconds() / 60
    venue_clean = _venue_detail(row.get("venue"))
    is_ko = bool(row.get("is_knockout"))
    league_name = str(row["league"] or "")
    group_home = wc_groups.get(str(row["home_team"]), "—")
    group_away = wc_groups.get(str(row["away_team"]), "—")
    pool_label = group_home if group_home == group_away and group_home != "—" else (
        f"{group_home}/{group_away}" if group_home != "—" or group_away != "—" else "—"
    )
    squad_home = pd.DataFrame(demo_raw.get("squad_home") or [])
    squad_away = pd.DataFrame(demo_raw.get("squad_away") or [])
    demo = {
        "match_id": match_id,
        "home_team": demo_raw.get("home_team", str(row["home_team"])),
        "away_team": demo_raw.get("away_team", str(row["away_team"])),
        "kickoff": kickoff.isoformat().replace("+00:00", "Z"),
        "kickoff_display": demo_raw.get(
            "kickoff_display",
            _format_kickoff(row["match_date"], row.get("kickoff_ts"), row.get("venue")),
        ),
        "competition": demo_raw.get("competition", str(row["competition"])),
        "league": league_name,
        "venue": venue_clean,
        "pool": pool_label,
        "stage": _stage_label(is_ko, league_name),
        "formation_home": demo_raw.get("formation_home", "4-3-3"),
        "formation_away": demo_raw.get("formation_away", "4-3-3"),
        "lineup_home_slots": demo_raw.get("lineup_home", []),
        "lineup_away_slots": demo_raw.get("lineup_away", []),
        "squad_home": squad_home,
        "squad_away": squad_away,
        "form_home": demo_raw.get("form_home", {}),
        "form_away": demo_raw.get("form_away", {}),
        "predicted_scoreline": "—",
        "next_home": get_next_opponents(
            str(row["home_team"]), row["match_date"],
            league=league_name or None, competition=str(row["competition"]),
        ),
        "next_away": get_next_opponents(
            str(row["away_team"]), row["match_date"],
            league=league_name or None, competition=str(row["competition"]),
        ),
        "recent_home": demo_raw.get("recent_home", []),
        "recent_away": demo_raw.get("recent_away", []),
    }
    stakes = calculate_match_stakes(
        str(row.get("league") or "INT-World Cup"),
        str(row["match_date"])[:10],
        demo["home_team"],
        demo["away_team"],
        competition=demo["competition"],
        wc_groups=wc_groups,
    )
    wx = get_weather_for_match(match_id)
    if wx.get("available") and wx.get("temperature_c") is not None:
        weather_txt = (
            f"{float(wx['temperature_c']):.0f}°C · pluie {float(wx.get('precipitation_mm') or 0):.1f}mm · "
            f"vent {float(wx.get('wind_speed_kmh') or 0):.0f} km/h"
        )
    else:
        weather_txt = "Météo en cours de chargement (Open-Meteo)…"
    pred = load_stored_prediction(match_id)
    bundle = load_market_bundle_from_db(match_id) or {}
    if not bundle.get("consensus") and bundle.get("1x2"):
        dev = bundle["1x2"]
        bundle["consensus"] = {
            k: float(np.mean([dev[b][k] for b in dev])) for k in ("home", "draw", "away")
        }
    consensus = bundle.get("consensus") or {}
    has_odds = bool(bundle.get("1x2"))
    merged_current = merge_match_probabilities(
        {},
        bundle if bundle.get("1x2") or bundle.get("consensus") else None,
        match_id=match_id,
    )
    stack_probs = hda_to_ml_codes(merged_current.sources_used.get("pollux_stack", {}))
    if merged_current.meta.get("lambda_home") is not None:
        demo["predicted_scoreline"] = (
            f"{merged_current.meta['lambda_home']:.1f} – {merged_current.meta['lambda_away']:.1f} (λ Poisson)"
        )
    elif pred:
        demo["predicted_scoreline"] = f"{pred.lambda_home:.1f} – {pred.lambda_away:.1f} (λ Poisson)"
    massive = detect_massive_edges(consensus, stack_probs) if sum(consensus.values()) > 0.05 else []
    floor = build_trading_floor_table(bundle, stack_probs) if bundle.get("1x2") else pd.DataFrame()
    prob_lbl = _prob_labels(demo["home_team"], demo["away_team"])
    return {
        "demo": demo,
        "stakes": stakes,
        "weather_txt": weather_txt,
        "pred": pred,
        "has_stored_ml": pred is not None,
        "ml_probs": stack_probs,
        "bundle": bundle,
        "consensus": consensus,
        "has_odds": has_odds,
        "merged_current": merged_current,
        "prob_lbl": prob_lbl,
        "mins_to_ko": mins_to_ko,
        "h1_active": 0 < mins_to_ko <= 60,
        "massive": massive,
        "floor": floor,
        "sharp": detect_sharp_money(match_id, "betclic") if bundle.get("1x2") else {},
    }


@st.cache_data(show_spinner=False, ttl=600)
def _cached_match_hero(
    match_id: str,
    home: str,
    away: str,
    ref_iso: str,
    row_sig: str,
    ui_rev: str,
    league: str | None,
    comp: str,
    finished: bool,
) -> dict:
    plogs = _cached_match_plogs(match_id, home, away, ref_iso, ui_rev)
    p1 = _cached_play_probs(home, comp, league, ref_iso, ui_rev)
    p2 = _cached_play_probs(away, comp, league, ref_iso, ui_rev)
    return {
        "radar": _cached_match_radar(home, away, ref_iso, ui_rev),
        "mvp_h": _mvp_card_for_team(home, p1, league=league, competition=comp, plogs=plogs, finished=finished),
        "mvp_a": _mvp_card_for_team(away, p2, league=league, competition=comp, plogs=plogs, finished=finished),
        "plogs": plogs,
    }


def _lazy_expander_open(panel_id: str) -> bool:
    return bool(st.session_state.get(f"_lazy_open_{panel_id}"))


def _render_lazy_expander(panel_id: str, title: str, render_fn, *, expanded: bool = False) -> None:
    """Expander avec rendu direct (pas de bouton intermédiaire)."""
    with st.expander(title, expanded=expanded):
        payload = render_fn()
        if payload is None:
            return
        if isinstance(payload, dict) and payload.get("_kind") == "callable":
            payload["fn"]()
        elif isinstance(payload, dict) and payload.get("_kind") == "html":
            st.markdown(payload["html"], unsafe_allow_html=True)
        elif callable(payload):
            payload()


@st.cache_data(show_spinner=False, ttl=300)
def _cached_match_detail_bundle(match_id: str, ui_rev: str) -> dict:
    layers = _cached_reflection_layers(match_id, ui_rev)
    markets = (
        derive_poisson_markets(layers.lambda_home, layers.lambda_away)
        if layers is not None
        else None
    )
    return {
        "events": _cached_match_events(match_id, ui_rev),
        "lineups": _cached_match_lineups(match_id, ui_rev),
        "layers": layers,
        "markets": markets,
    }


@st.cache_data(show_spinner=False)
def _load_matches_db_legacy(_rev: str) -> pd.DataFrame:
    return _load_matches_db()


@st.cache_data(show_spinner=False)
def _build_match_demo(match_id: str, _rev: str) -> dict:
    """Fixture context from local DB + dossiers matérialisés (zéro réseau)."""
    store = DataStore()
    with store.connection() as con:
        mdf = con.execute("SELECT * FROM matches WHERE match_id = ?", [match_id]).df()
    if mdf.empty:
        return {}
    row = mdf.iloc[0]
    league_name = str(row.get("league") or "")
    comp_str = str(row["competition"])
    home = str(row["home_team"])
    away = str(row["away_team"])
    home_d = get_team_dossier(home, league=league_name or None, competition=comp_str)
    away_d = get_team_dossier(away, league=league_name or None, competition=comp_str)
    fmt_home = home_d["formation"]
    fmt_away = away_d["formation"]
    squad_home = _lineup_squad_from_dossier(home_d)
    squad_away = _lineup_squad_from_dossier(away_d)
    lineup_home = project_lineup_for_formation(squad_home, fmt_home)
    lineup_away = project_lineup_for_formation(squad_away, fmt_away)
    if not lineup_home:
        lineup_home = formation_skeleton_slots(fmt_home, home)
    if not lineup_away:
        lineup_away = formation_skeleton_slots(fmt_away, away)
    kickoff = pd.Timestamp(row["match_date"])
    if pd.notna(row.get("kickoff_ts")):
        kickoff = pd.Timestamp(row["kickoff_ts"])
    return {
        "match_id": match_id,
        "home_team": home,
        "away_team": away,
        "kickoff_display": _format_kickoff(row["match_date"], row.get("kickoff_ts"), row.get("venue")),
        "competition": comp_str,
        "league": league_name,
        "is_knockout": bool(row.get("is_knockout")),
        "formation_home": fmt_home,
        "formation_away": fmt_away,
        "form_home": home_d.get("form", {}),
        "form_away": away_d.get("form", {}),
        "lineup_home": lineup_home,
        "lineup_away": lineup_away,
        "squad_home": home_d.get("squad", []),
        "squad_away": away_d.get("squad", []),
        "recent_home": home_d.get("recent_matches", []),
        "recent_away": away_d.get("recent_matches", []),
        "match_date": str(row["match_date"]),
        "kickoff_ts": str(row.get("kickoff_ts") or ""),
        "venue_raw": str(row.get("venue") or ""),
        "home_score": row.get("home_score"),
        "away_score": row.get("away_score"),
    }


@st.cache_data(show_spinner=False, ttl=600)
def _cached_tournament_highlights(_db_rev: str) -> dict:
    return get_tournament_highlights("INT-World Cup", top_scorers=5, top_scorelines=5)


def _merged_from_ser(v: dict) -> MergedPrediction:
    return MergedPrediction(
        prob_home=v["prob_home"],
        prob_draw=v["prob_draw"],
        prob_away=v["prob_away"],
        sources_used=v["sources_used"],
        weights_applied=v["weights_applied"],
        reasoning=v["reasoning"],
        confidence=v["confidence"],
        pollux_layers=v.get("pollux_layers", {}),
        books_detail=v.get("books_detail", {}),
        meta=v.get("meta", {}),
    )


@st.cache_data(show_spinner=False, ttl=600)
def _cached_baseline_benchmarks(limit: int = 150) -> pd.DataFrame:
    return compute_baseline_benchmarks(limit)


@st.cache_data(show_spinner=False, ttl=120)
def _cached_prediction_history_cal(limit: int = 200) -> pd.DataFrame:
    hist = fetch_prediction_history(limit)
    if hist.empty or "competition" not in hist.columns:
        return hist
    return hist[
        hist["competition"].astype(str).str.contains("World Cup", case=False, na=False)
        & ~hist["home_team"].astype(str).str.contains("Beta FC|Alpha FC|DEMO", case=False, na=False)
    ].copy()


def _warm_tab_caches(ui_rev: str, match_ids: tuple[str, ...], pool_keys: tuple[str, ...]) -> None:
    """Pré-chauffe les caches lourds en arrière-plan."""
    if is_running("cache_warm") or st.session_state.get("_cache_warm_rev") == ui_rev:
        return
    if not match_ids:
        return
    st.session_state._cache_warm_rev = ui_rev

    def _work() -> None:
        pack = _cached_tournament_data(match_ids, ui_rev, pool_keys)
        _cached_bracket_state(
            match_ids, ui_rev, pack.get("strength", ()), int(pack.get("sim_seed", 0)),
        )
        _cached_baseline_benchmarks(150)
        _cached_tournament_highlights(ui_rev)

    start_background("cache_warm", _work, message="Index tournoi")


@st.cache_data(show_spinner=False, ttl=300)
def _cached_light_pool_view(
    match_ids: tuple[str, ...],
    rev: str,
    wc_groups_tuple: tuple[tuple[str, str], ...],
) -> list[dict]:
    """Classements groupes — instantané (sans Monte Carlo ni prob lookup global)."""
    wc_groups = dict(wc_groups_tuple)
    store = DataStore()
    with store.connection() as con:
        overview = con.execute(
            "SELECT * FROM matches WHERE match_id IN (SELECT UNNEST(?))",
            [list(match_ids)],
        ).df()
    if overview.empty:
        return []
    league_ref = str(overview.iloc[0]["league"])
    return build_light_pool_tree(overview, wc_groups, league_ref)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_tournament_data(
    match_ids: tuple[str, ...],
    rev: str,
    pool_keys: tuple[str, ...],
) -> dict:
    """Arbre groupes + probas + qualif + force — un seul passage coûteux."""
    store = DataStore()
    with store.connection() as con:
        overview = con.execute(
            "SELECT * FROM matches WHERE match_id IN (SELECT UNNEST(?))",
            [list(match_ids)],
        ).df()
    if overview.empty:
        return {"tree": [], "probs": {}, "qual": (), "strength": ()}
    wc_groups = infer_world_cup_groups(overview)
    overview["Pool"] = overview.apply(
        lambda r: wc_groups.get(str(r["home_team"]), wc_groups.get(str(r["away_team"]), "—")),
        axis=1,
    )
    league_ref = str(overview.iloc[0]["league"])
    ver = prob_lookup_version(overview)
    prob_raw = _cached_prob_lookup(match_ids, ver)
    prob_lookup = {mid: _merged_from_ser(v) for mid, v in prob_raw.items()}
    sim_seed = tournament_simulation_seed(overview)
    tree = build_pool_tree(
        overview, wc_groups, league_ref, prob_lookup, n_sims=800, seed=sim_seed,
    )
    strength = strength_from_matches(overview)
    qual_probs = {t["team"]: t["p_qualify"] for pool in tree for t in pool["teams"]}
    serializable: list[dict] = []
    for pool in tree:
        fixtures = [
            {k: v for k, v in fx.items() if k != "merged"}
            for fx in pool.get("fixtures", [])
        ]
        serializable.append({**pool, "fixtures": fixtures})
    return {
        "tree": serializable,
        "probs": prob_raw,
        "qual": tuple(sorted(qual_probs.items())),
        "strength": tuple(sorted(strength.items())),
        "sim_seed": sim_seed,
    }


@st.cache_data(show_spinner=False, ttl=600)
def _cached_bracket_state(
    match_ids: tuple[str, ...],
    rev: str,
    strength_tuple: tuple[tuple[str, float], ...],
    sim_seed: int,
) -> dict:
    """Bracket R32 Monte Carlo — slots, probas 1/16, diagnostic."""
    store = DataStore()
    with store.connection() as con:
        overview = con.execute(
            "SELECT * FROM matches WHERE match_id IN (SELECT UNNEST(?))",
            [list(match_ids)],
        ).df()
    if overview.empty:
        return {"rounds": {"R32": {"west": [], "east": []}}, "diagnostics": {}, "qual_probs": {}}
    wc_groups = infer_world_cup_groups(overview)
    ver = prob_lookup_version(overview)
    prob_raw = _cached_prob_lookup(match_ids, ver)
    prob_lookup = {mid: _merged_from_ser(v) for mid, v in prob_raw.items()}
    strength = dict(strength_tuple)
    return build_bracket_state(
        overview, wc_groups, prob_lookup, strength, n_sims=800, seed=sim_seed,
    )


@st.cache_data(show_spinner=False, ttl=3600)
def _cached_match_videos_ui(
    match_id: str,
    home: str,
    away: str,
    competition: str,
    match_date: str,
    finished: bool,
) -> dict | None:
    """Cache UI 1h — évite re-fetch YouTube à chaque navigation."""
    return fetch_match_videos(
        match_id, home, away, competition, match_date, finished=finished, force=False,
    )


@st.cache_data(show_spinner=False, ttl=600)
def _cached_tree_data(
    match_ids: tuple[str, ...],
    rev: str,
    pool_keys: tuple[str, ...],
) -> list[dict]:
    """Rétrocompat — renvoie uniquement l'arbre."""
    return _cached_tournament_data(match_ids, rev, pool_keys)["tree"]


def _ensure_dossiers_background() -> None:
    if st.session_state.get("_dossier_bg"):
        return
    st.session_state._dossier_bg = True
    store = DataStore()
    with store.connection() as con:
        n = int(con.execute(
            "SELECT COUNT(*) FROM team_dossiers WHERE league = 'INT-World Cup'"
        ).fetchone()[0])
    if n >= 40:
        return
    start_background(
        "dossiers",
        lambda: refresh_team_dossiers("INT-World Cup", None),
        message="Indexation équipes CDM",
    )


def _infer_log_source(msg: str) -> str:
    m = str(msg).lower()
    if "openrouter" in m:
        return "OpenRouter"
    if any(k in m for k in ("oddsapi", "betclic", "winamax", "cotes", "polymarket", "marché")):
        return "Markets"
    if any(k in m for k in ("fbref", "player log", "joueur", "dossier")):
        return "FBref"
    if "sync" in m or "refresh" in m or "arrière-plan" in m:
        return "Sync"
    if any(k in m for k in ("predict", "model", "ml", "backtest")):
        return "ML"
    return "App"


def _parse_log_context(ctx_raw) -> dict:
    if ctx_raw is None or (isinstance(ctx_raw, float) and pd.isna(ctx_raw)):
        return {}
    try:
        return json.loads(ctx_raw) if isinstance(ctx_raw, str) else dict(ctx_raw)
    except Exception:
        return {"raw": str(ctx_raw)}


def _truncate_log_text(text: str, limit: int = 220) -> str:
    s = str(text or "").replace("\n", " ").strip()
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "…"


def _format_logs_export_df(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for r in df.itertuples(index=False):
        ctx = _parse_log_context(getattr(r, "context_json", ""))
        msg = _truncate_log_text(getattr(r, "message", ""), 240)
        if "home_probs" in msg and len(msg) > 80:
            msg = msg.split("—")[0].strip() + " — (résumé, détail non stocké)"
        ctx_short = ""
        if ctx:
            keep = {k: ctx[k] for k in ("match_id", "job", "book_key", "books", "remaining", "used") if k in ctx}
            if not keep and len(str(ctx)) < 120:
                keep = ctx
            ctx_short = _truncate_log_text(json.dumps(keep, ensure_ascii=False), 160)
        rows.append({
            "Timestamp": str(getattr(r, "created_at", ""))[:19],
            "Level": getattr(r, "level", ""),
            "Source": _infer_log_source(getattr(r, "message", "")),
            "Message": msg,
            "match_id": ctx.get("match_id", ""),
            "job": ctx.get("job", ctx.get("book_key", "")),
            "Contexte": ctx_short,
        })
    return pd.DataFrame(rows)


NAV_TABS: list[tuple[str, str]] = [
    ("home", "🏠 Accueil"),
    ("match", "⚽ Match"),
    ("tournament", "🏆 Tournoi"),
    ("system", "⚙️ Système"),
]

_TAB_TITLES: dict[str, str] = {
    "home": "Accueil",
    "match": "Analyse match",
    "tournament": "Tournoi CDM",
    "system": "Système & calibration",
}


def _selected_pool_for_match(row, wc_groups: dict) -> str | None:
    """Groupe unique du match sélectionné — None si équipes dans des groupes différents."""
    if row is None:
        return None
    g_h = wc_groups.get(str(row["home_team"]))
    g_a = wc_groups.get(str(row["away_team"]))
    if g_h and g_a and g_h == g_a:
        return g_h
    return None


def _outcome_to_team(code: str, home: str, away: str) -> str:
    c = str(code).upper()
    if c in ("H", "HOME"):
        return home
    if c in ("A", "AWAY"):
        return away
    if c in ("D", "DRAW", "NUL"):
        return "Nul"
    return _outcome_label(str(code), home, away)


def _render_main_nav() -> None:
    """Navigation principale — toujours en haut, style boutons."""
    cols = st.columns(len(NAV_TABS))
    for col, (key, label) in zip(cols, NAV_TABS):
        with col:
            active = st.session_state.main_tab == key
            if st.button(
                label,
                key=f"main_nav_{key}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                if st.session_state.main_tab != key:
                    st.session_state.main_tab = key
                    st.rerun()


def _mvp_card_for_team(
    team: str,
    play_df: pd.DataFrame,
    *,
    league: str | None,
    competition: str,
    plogs: pd.DataFrame | None = None,
    finished: bool = False,
) -> dict | None:
    """MVP prédit ou meilleur joueur du match (fallback)."""
    mvp = pick_predicted_mvp(play_df) if play_df is not None and not play_df.empty else None
    if mvp:
        return mvp
    if finished and plogs is not None and not plogs.empty:
        sub = plogs[plogs["team"].astype(str) == team]
        if not sub.empty:
            sub = sub.sort_values(["goals", "xg", "minutes"], ascending=False)
            r = sub.iloc[0]
            mins = max(float(r.get("minutes", 1)), 1.0)
            return {
                "player": str(r.get("player_name", "?")),
                "xg_per90": float(r.get("xg", 0)) / mins * 90.0,
                "xa_per90": float(r.get("xa", 0)) / mins * 90.0,
                "p_play": 1.0,
            }
    top = get_team_top_players(team, league=league, competition=competition, limit=8)
    if top.empty:
        return None
    r = top.iloc[0]
    return {
        "player": str(r.get("player_name", "?")),
        "xg_per90": float(r.get("avg_xg", 0) or 0),
        "xa_per90": 0.0,
        "p_play": min(1.0, float(r.get("appearances", 0) or 0) / 4.0),
    }


def _render_tournament_enjeux_ui(
    pool_tree: list[dict],
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    prob_lookup: dict[str, MergedPrediction],
) -> None:
    """Équipes en danger, leaders, matchs à enjeu."""
    with st.expander("🏁 Enjeux & qualification", expanded=False):
        at_risk: list[str] = []
        leaders: list[str] = []
        for pool_data in pool_tree:
            pool = pool_data["pool"]
            for tr in pool_data.get("teams", []):
                t = tr["team"]
                pq, pw, pts = tr["p_qualify"], tr["p_win_group"], tr["points"]
                if pq < 0.40 and pts <= 4:
                    at_risk.append(
                        f'<div class="enjeux-risk"><b>{_team_label(t)}</b> (grp {pool}) — '
                        f'{pts} pts · qualif. <b>{pq:.0%}</b> · risque élimination</div>'
                    )
                if pw >= 0.40 or pts >= 7:
                    leaders.append(
                        f'<div class="enjeux-lead"><b>{_team_label(t)}</b> (grp {pool}) — '
                        f'{pts} pts · 1er du groupe <b>{pw:.0%}</b></div>'
                    )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**⚠️ Sous pression**", unsafe_allow_html=True)
            if at_risk:
                st.markdown("".join(at_risk[:8]), unsafe_allow_html=True)
            else:
                st.caption("Aucune équipe en zone rouge (< 40 % qualif.).")
        with c2:
            st.markdown("**⭐ En tête**", unsafe_allow_html=True)
            if leaders:
                st.markdown("".join(leaders[:8]), unsafe_allow_html=True)
            else:
                st.caption("Classements encore ouverts.")
        st.markdown("**📋 Prochains matchs à enjeu**")
        group_sim = {
            tr["team"]: {"p_qualify": tr["p_qualify"], "p_win_group": tr["p_win_group"]}
            for pool_data in pool_tree
            for tr in pool_data.get("teams", [])
        }
        upcoming = overview[
            ~overview.apply(_is_finished, axis=1) & ~overview.apply(_match_past_kickoff, axis=1)
        ].sort_values("match_date")
        upcoming_slice = upcoming.head(10)
        if upcoming_slice.empty:
            st.caption("Plus de matchs de poule à venir.")
        for _, m in upcoming_slice.iterrows():
            mid = str(m["match_id"])
            mp = prob_lookup.get(mid)
            stakes = calculate_match_stakes(
                str(m["league"]),
                str(m["match_date"])[:10],
                str(m["home_team"]),
                str(m["away_team"]),
                competition=str(m.get("competition") or ""),
                matches_df=overview,
                wc_groups=wc_groups,
                group_sim=group_sim,
            )
            fav = ""
            if mp:
                fav_code, fav_p = pick_favored_outcome({
                    "home": mp.prob_home,
                    "draw": mp.prob_draw,
                    "away": mp.prob_away,
                })
                fav_lbl = _outcome_to_team(fav_code, str(m["home_team"]), str(m["away_team"]))
                fav = f"{fav_lbl} ({fav_p:.0%})"
            st.markdown(
                f'<div class="enjeux-match">'
                f'<b>{_team_label(m["home_team"])} vs {_team_label(m["away_team"])}</b> '
                f'({str(m["match_date"])[:10]})<br>'
                f'{stakes.summary}'
                + (f'<br>Favori Pollux : <b>{fav}</b>' if fav else "")
                + "</div>",
                unsafe_allow_html=True,
            )
            impact = analyze_wc_group_match_impact(
                str(m["home_team"]),
                str(m["away_team"]),
                pd.Timestamp(m["match_date"]).date(),
                overview,
                wc_groups,
                group_sim=group_sim,
            )
            detail_html = (
                str(impact.get("pool_header_html") or "")
                + str(impact.get("scenarios_html") or "")
            )
            if detail_html:
                with st.expander("Enjeux de ce match", expanded=False):
                    st.markdown(detail_html, unsafe_allow_html=True)


def _render_match_videos_ui(
    vids: dict | None,
    *,
    match_id: str,
    home: str,
    away: str,
    competition: str,
    match_date: str,
    finished: bool,
    loading: bool = False,
) -> None:
    if loading:
        st.caption("⏳ Chargement vidéos YouTube…")
    elif not getattr(settings, "youtube_api_key", ""):
        st.caption("⚠️ `YOUTUBE_API_KEY` dans `.env` — recherche auto au changement de match.")
    st.markdown(
        render_match_videos_block(
            vids,
            home=home,
            away=away,
            competition=competition,
            finished=finished,
            loading=loading,
            has_api_key=bool(getattr(settings, "youtube_api_key", "")),
        ),
        unsafe_allow_html=True,
    )

_TAB_LEGACY: dict[str, str] = {
    "hub": "home",
    "analyse": "match",
    "tree": "tournament",
    "ia": "match",
    "markets": "match",
    "stakes": "match",
    "cal": "system",
    "data": "system",
    "logs": "system",
}

# Fuseau stade (CDM 2026 USA/Canada/Mexique) pour affichage local — voir pollux_config.CITY_TIMEZONES
_CITY_TZ: dict[str, str] = {}  # legacy; _venue_timezone utilise venue_timezone()

_FIFA3: dict[str, str] = {
    "US": "USA", "GB": "ENG", "KR": "KOR", "IR": "IRN", "CI": "CIV",
    "BA": "BIH", "CD": "COD", "TR": "TUR",
}

PARIS_TZ = ZoneInfo("Europe/Paris")
MATCH_LIVE_WINDOW_MIN = 105

SCOPE_LABELS: dict[str, str] = {
    "cdm": "Coupe du Monde 2026",
    "clubs": "Championnats clubs",
    "all": "Catalogue complet",
}


def _is_cdm_row(row: pd.Series) -> bool:
    league = str(row.get("league", "")).lower()
    comp = str(row.get("competition", "")).lower()
    return league == "int-world cup" or "world cup" in comp


def apply_scope_filter(
    df: pd.DataFrame,
    scope: str,
    *,
    competition: str = "",
    league: str = "",
) -> pd.DataFrame:
    """Focus CDM par défaut — extensible clubs / tout."""
    out = df.copy()
    if scope == "cdm":
        out = out[out.apply(_is_cdm_row, axis=1)]
    elif scope == "clubs":
        out = out[~out.apply(_is_cdm_row, axis=1)]
    if competition and scope != "cdm":
        out = out[out["competition"] == competition]
    if league:
        out = out[out["league"] == league]
    return out.sort_values("match_date", ascending=True)


def _scope_hub_title(scope: str) -> str:
    if scope == "cdm":
        return "Calendrier & groupes — Coupe du Monde"
    if scope == "clubs":
        return "Calendrier — championnats clubs"
    return "Calendrier — toutes compétitions"


def _render_sidebar_stats_html(n_match: int, n_played: int, n_future: int, n_groups: int) -> str:
    return (
        f'<div class="sb-stat-grid">'
        f'<div class="sb-stat"><div class="n">{n_match}</div><div class="l">Matchs</div></div>'
        f'<div class="sb-stat"><div class="n">{n_played}</div><div class="l">Joués</div></div>'
        f'<div class="sb-stat"><div class="n">{n_future}</div><div class="l">À venir</div></div>'
        f'<div class="sb-stat"><div class="n">{n_groups}</div><div class="l">Groupes</div></div>'
        f"</div>"
    )


def _api_dot_class(stat: str) -> str:
    return {"online": "on", "offline": "off", "disabled": "dis", "fallback": "wait"}.get(stat, "wait")


def _infer_api_status(settings, bundle: dict) -> dict[str, str]:
    """Statuts sans appel réseau — config + dernier sync session + snapshots DuckDB."""
    sources = set(bundle.get("sources_online") or [])
    sources |= recent_odds_sources(hours=96)
    has_odds = bool(getattr(settings, "oddsapi_key", ""))
    has_or = bool(getattr(settings, "openrouter_api_key", ""))
    return {
        "oddsapi": "online" if has_odds and ("betclic" in sources or "winamax" in sources) else ("offline" if has_odds else "disabled"),
        "betclic": "online" if "betclic" in sources else ("offline" if has_odds else "disabled"),
        "winamax": "online" if "winamax" in sources else ("offline" if has_odds else "disabled"),
        "polymarket": "online" if "polymarket" in sources else "offline",
        "openrouter": "online" if has_or else "disabled",
    }


def _run_sync_fbref_quick() -> None:
    scope = st.session_state.get("scope_mode", "cdm")
    league = st.session_state.get("selected_league") or ""
    st.session_state.fbref_result = quick_fbref_sync(scope, league)
    st.session_state.fbref_scores = sum(
        v.get("scores_or_new", 0) for v in st.session_state.fbref_result.values()
        if isinstance(v, dict) and "scores_or_new" in v
    )


def _run_sync_fbref_players() -> None:
    scope = st.session_state.get("scope_mode", "cdm")
    league = st.session_state.get("selected_league") or ""
    st.session_state.fbref_players = players_fbref_batch(scope, league, max_new_rows=500)


def _run_sync_fbref_full() -> None:
    scope = st.session_state.get("scope_mode", "cdm")
    league = st.session_state.get("selected_league") or ""
    st.session_state.fbref_result = full_fbref_sync(scope, league, player_batch=100)
    st.session_state.fbref_scores = sum(
        v.get("scores_or_new", 0) for v in (st.session_state.fbref_result or {}).values()
        if isinstance(v, dict) and "scores_or_new" in v
    )


def _run_sync_fbref_bg(mode: str = "quick") -> None:
    scope = st.session_state.get("scope_mode", "cdm")
    league = st.session_state.get("selected_league") or ""

    def _work() -> dict:
        if mode == "players":
            return players_fbref_batch(scope, league, max_new_rows=500)
        if mode == "full":
            return full_fbref_sync(scope, league, player_batch=100)
        return quick_fbref_sync(scope, league)

    labels = {"quick": "Scores FBref", "players": "Joueurs FBref", "full": "FBref complet"}
    start_background(f"fbref_{mode}", _work, message=labels.get(mode, "FBref"))


def _run_sync_markets(mid: str, *, force: bool = False) -> None:
    bundle = smart_markets_sync(mid, force=force)
    st.session_state.market_bundle = bundle
    if not bundle.get("skipped"):
        st.session_state.api_status = probe_api_status(mid)
        st.session_state.api_status_match = mid


def _run_sync_markets_bg(mid: str, *, force: bool = False) -> None:
    def _work() -> dict:
        return smart_markets_sync(mid, force=force)

    start_background("markets", _work, message="Marchés (Betclic · Winamax)")


def _run_refresh_all_bg(mid: str, *, force_markets: bool = False) -> None:
    scope = st.session_state.get("scope_mode", "cdm")
    league = st.session_state.get("selected_league") or ""

    def _work() -> dict:
        return refresh_all(
            scope=scope,
            league=league,
            match_id=mid,
            include_players=True,
            include_markets=True,
            include_predictions=True,
            markets_force=force_markets,
            markets_max_age=90.0,
        )

    start_background("refresh_all", _work, message="Refresh Tout (scores · joueurs · marchés · ML)")


def _apply_bg_sync_results() -> None:
    """Apply finished background jobs to session_state."""
    _drain_pending_ui_logs()
    for key in ("fbref_quick", "fbref_players", "fbref_full", "startup", "dossiers", "refresh_all"):
        job = get_job(key)
        if not job or job.status not in ("done", "error"):
            continue
        applied = st.session_state.get(f"_applied_{key}")
        if applied == job.finished_at:
            continue
        if job.status == "done" and job.result:
            if key.startswith("fbref") or key in ("startup", "refresh_all"):
                res = job.result
                if key in ("startup", "refresh_all"):
                    st.session_state.fbref_result = res.get("fbref", {})
                    mk = res.get("markets", {})
                    if mk:
                        st.session_state.market_bundle = mk
                        st.session_state.api_status_match = res.get("match_id")
                else:
                    st.session_state.fbref_result = res
                    if isinstance(res, dict):
                        st.session_state.fbref_scores = sum(
                            v.get("scores_or_new", 0) for v in res.values()
                            if isinstance(v, dict) and "scores_or_new" in v
                        )
                        pl = res.get("players")
                        if isinstance(pl, dict):
                            st.session_state.fbref_players = sum(
                                v.get("players_ingested", 0) for v in pl.values()
                                if isinstance(v, dict)
                            )
            if key == "markets" and isinstance(job.result, dict):
                st.session_state.market_bundle = job.result
        st.session_state[f"_applied_{key}"] = job.finished_at
        clear_job(key)
        if key in ("refresh_all", "markets"):
            st.cache_data.clear()

    _sel_mid = st.session_state.get("selected_match_id")
    if _sel_mid:
        yt_key = f"yt_{_sel_mid}"
        yt_job = get_job(yt_key)
        if yt_job and yt_job.status == "done":
            applied = st.session_state.get(f"_applied_{yt_key}")
            if applied != yt_job.finished_at:
                st.session_state[f"_applied_{yt_key}"] = yt_job.finished_at
                clear_job(yt_key)
                st.rerun()

    mk_job = get_job("markets")
    if mk_job and mk_job.status == "done" and mk_job.result:
        applied = st.session_state.get("_applied_markets")
        if applied != mk_job.finished_at:
            st.session_state.market_bundle = mk_job.result
            st.session_state["_applied_markets"] = mk_job.finished_at
            clear_job("markets")


def _render_sync_status_bar() -> None:
    """Show background sync status (no blocking rerun)."""
    jobs = [
        ("startup", "Démarrage"),
        ("refresh_all", "Refresh"),
        ("dossiers", "Équipes"),
        ("fbref_quick", "Scores"),
        ("fbref_players", "Joueurs"),
        ("fbref_full", "FBref"),
        ("markets", "Marchés"),
    ]
    running = [(label, get_job(k)) for k, label in jobs if is_running(k)]
    if running:
        msgs = " · ".join(j.message or label for label, j in running)
        st.markdown(
            f'<div class="sync-banner running">⟳ {msgs}</div>',
            unsafe_allow_html=True,
        )
        return
    done_recent = [
        (label, j) for k, label in jobs
        if (j := get_job(k)) and j.status == "done" and (time.time() - j.finished_at) < 6
    ]
    if done_recent:
        st.markdown(
            '<div class="sync-banner done">✓ Sync terminé — données locales à jour</div>',
            unsafe_allow_html=True,
        )


def _select_match(match_id: str) -> None:
    st.session_state.selected_match_id = match_id
    st.session_state._user_picked_match = True
    st.session_state.main_tab = "match"
    st.session_state.pop("fixture_pred", None)
    st.session_state.pop("player_pick_home", None)
    st.session_state.pop("player_pick_away", None)
    for k in list(st.session_state.keys()):
        if k.startswith("_lazy_open_") or k.startswith("_lazy_payload_"):
            del st.session_state[k]
    st.rerun()


def _render_fifa_card_html(card: dict) -> str:
    stats = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")
    grid = "".join(
        f'<div class="fifa-stat"><span class="k">{k}</span><span class="v">{card[k]}</span></div>'
        for k in stats
    )
    return (
        f'<div class="fifa-card">'
        f'<div class="fc-head"><div><div class="fc-pos">{card["position"]}</div>'
        f'<div class="fc-name">{card["player_name"]}</div>'
        f'<div class="fc-team">{_team_label(card["team"])}</div></div>'
        f'<div class="fc-ovr">{card["ovr"]}</div></div>'
        f'<div class="fifa-stat-grid">{grid}</div>'
        f'<div class="fifa-meta">'
        f'{card["appearances"]} matchs · {card["goals"]} buts · {card["minutes"]} min<br>'
        f'xG/90 {card["xg_per90"]} · xA/90 {card["xa_per90"]} · SCA/90 {card["sca_per90"]}'
        f'</div></div>'
    )


def _render_pitch_html(team: str, formation: str, slots: list[dict]) -> str:
    if not slots:
        slots = formation_skeleton_slots(formation, team)
    slots = _normalize_pitch_slots(slots, formation, team)
    skeleton = bool(slots and slots[0].get("skeleton"))
    by_line: dict[int, list[dict]] = {}
    for s in slots:
        by_line.setdefault(int(s.get("line", 0)), []).append(s)
    lines_html = []
    for line_i in sorted(by_line):
        players = "".join(
            f'<div class="pitch-slot{" skeleton" if skeleton else ""}" title="{s["player_name"]}">'
            f'<span class="ps-role">{s["role"]}</span>'
            f'<span class="ps-name">{s["player_name"].split()[-1][:14]}</span>'
            f'<span class="ps-ovr">{s.get("ovr", "—")}</span></div>'
            for s in by_line[line_i]
        )
        lines_html.append(f'<div class="pitch-line">{players}</div>')
    note = (
        "<div class='pitch-note'>⚠️ XI projeté — non définitif · basé sur minutes récentes (dossier FBref)</div>"
        if not skeleton and not any(s.get("skeleton") for s in slots)
        else (
            "<div class='pitch-note'>⚠️ XI type (skeleton) · ⟳ Sync FBref pour noms réels</div>"
            if skeleton else ""
        )
    )
    return (
        f"<div class='pitch'>"
        f"<div class='pitch-team'>{_team_label(team)} <span class='pitch-fmt'>{formation}</span></div>"
        f"{''.join(lines_html)}{note}</div>"
    )


def _normalize_pitch_slots(slots: list[dict], formation: str, team: str) -> list[dict]:
    """Assure line / player_name / ovr — remap positions sur le terrain."""
    if not slots:
        return formation_skeleton_slots(formation, team)
    base = []
    for s in slots:
        base.append({
            **s,
            "player_name": s.get("player_name") or s.get("player", team),
            "ovr": s.get("ovr", "—"),
            "role": s.get("role") or normalize_player_position(s.get("position", "")) or "MID",
        })
    return map_lineup_to_pitch_lines(base, formation)


def _render_team_dossier_html(team: str, formation: str, form: dict, next_opps: list[dict]) -> str:
    nxt = ", ".join(
        f"{o.get('opponent', '?')} ({o.get('home_away', '?')})" for o in (next_opps or [])[:2]
    ) or "—"
    return (
        f'<div class="team-dossier">'
        f'<div class="td-title">{_team_label(team)}</div>'
        f'<div class="td-row">Formation habituelle · <b>{formation}</b></div>'
        f'<div class="td-row">Forme ({form.get("played", 0)} j) · '
        f'<span class="td-form">{form.get("form_str") or "—"}</span> · '
        f'{form.get("won", 0)}V-{form.get("drawn", 0)}N-{form.get("lost", 0)}D · '
        f'Buts {form.get("goals_for", 0)}-{form.get("goals_against", 0)}</div>'
        f'<div class="td-row">Prochains · {nxt}</div></div>'
    )


def _render_squad_table(squad: pd.DataFrame, team_name: str) -> None:
    """Effectif complet en tableau — pas de boutons (évite rerun Streamlit)."""
    if squad.empty:
        st.caption(f"{team_name} — pas de logs joueurs (⟳ Sync FBref pour ingérer l'effectif CDM).")
        return
    rows: list[dict] = []
    for _, r in squad.iterrows():
        card = build_player_fifa_card(r)
        rows.append({
            "Joueur": card["player_name"],
            "Pos": card["position"],
            "OVR": card["ovr"],
            "PAC": card["PAC"],
            "SHO": card["SHO"],
            "PAS": card["PAS"],
            "DRI": card["DRI"],
            "DEF": card["DEF"],
            "PHY": card["PHY"],
            "Matchs": card.get("appearances", 0),
            "Buts": card.get("goals", 0),
            "Min": card.get("minutes", 0),
            "xG/90": card.get("xg_per90", 0),
            "xA/90": card.get("xa_per90", 0),
        })
    df = pd.DataFrame(rows).sort_values(["OVR", "Min"], ascending=[False, False])
    st.caption(f"{len(df)} joueurs — stats FIFA dérivées des logs CDM")
    render_table(df)


@st.cache_data(ttl=3600, show_spinner=False)
def _player_minutes_window(
    *,
    team: str,
    competition: str,
    league: str | None,
    ref_date_iso: str,
    max_matches: int = 6,
) -> pd.DataFrame:
    """Minutes récents pour estimer proba de jouer (sans données lineup officielles)."""
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        # Derniers matchs joués par l'équipe (score connu) avant la date
        m = con.execute(
            """
            SELECT match_id, match_date
            FROM matches
            WHERE competition = ?
              AND (? IS NULL OR league = ?)
              AND match_date < CAST(? AS DATE)
              AND (home_team = ? OR away_team = ?)
              AND home_score IS NOT NULL AND away_score IS NOT NULL
            ORDER BY match_date DESC
            LIMIT ?
            """,
            [competition, league, league, ref_date_iso, team, team, max_matches],
        ).df()
        if m is None or m.empty:
            return pd.DataFrame()
        mids = [str(x) for x in m["match_id"].tolist()]
        q_marks = ",".join(["?"] * len(mids))
        # Minutes cumulées / stats simples sur ces matchs
        df = con.execute(
            f"""
            SELECT
              player_name,
              team,
              SUM(COALESCE(minutes, 0)) AS minutes,
              SUM(COALESCE(goals, 0)) AS goals,
              SUM(COALESCE(xg, 0)) AS xg
            FROM player_match_logs
            WHERE team = ?
              AND match_id IN ({q_marks})
            GROUP BY player_name, team
            """,
            [team, *mids],
        ).df()
    if df is None or df.empty:
        return pd.DataFrame()
    df["matches_window"] = int(len(mids))
    return df


def _estimate_play_probs(
    *,
    team: str,
    competition: str,
    league: str | None,
    ref_date_iso: str,
) -> pd.DataFrame:
    """P(jouer) / P(titulaire) — heuristique minutes + dossier équipe."""
    df = _player_minutes_window(team=team, competition=competition, league=league, ref_date_iso=ref_date_iso)
    if df is None or df.empty:
        return pd.DataFrame()
    mw = df["matches_window"].max()
    denom = max(1.0, float(mw) * 90.0)
    df["min_per_match"] = df["minutes"].astype(float) / max(1.0, float(mw))
    df["exp_min"] = df["player_name"].apply(
        lambda p: get_expected_minutes(team, str(p), league=league, competition=competition) or None,
    )
    df["exp_min"] = df["exp_min"].fillna(df["min_per_match"])
    df["p_play"] = (df["exp_min"] / 70.0).clip(0, 1)
    df["p_start"] = (df["exp_min"] / 85.0).clip(0, 1)
    df["goals_per90"] = (df["goals"].astype(float) / (df["minutes"].astype(float).clip(lower=1.0))) * 90.0
    df["xg_per90"] = (df["xg"].astype(float) / (df["minutes"].astype(float).clip(lower=1.0))) * 90.0
    df = df.sort_values(["p_start", "p_play", "minutes"], ascending=False)
    df = df.rename(columns={"player_name": "Joueur", "exp_min": "Min attendues"})
    return df[[
        "Joueur", "minutes", "Min attendues", "min_per_match", "p_start", "p_play",
        "goals_per90", "xg_per90", "matches_window",
    ]]


def _render_pool_standings_block(
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    league: str,
    selected_id: str,
) -> None:
    pools = sorted({g for g in wc_groups.values() if g and g != "—"})
    if not pools:
        st.caption("Aucun groupe détecté")
        return
    as_of = date.today() + timedelta(days=1)
    for pool in pools:
        teams = sorted(t for t, g in wc_groups.items() if g == pool)
        pool_matches = overview[overview["Pool"] == pool].sort_values("match_date")
        stand = compute_pool_standings(overview, teams, league, as_of)
        pts_map: dict[str, int] = {}
        played_map: dict[str, int] = {}
        if not stand.empty:
            for r in stand.itertuples(index=False):
                pts_map[str(r.team)] = int(r.points)
                played_map[str(r.team)] = int(r.played)
        team_rows = "".join(
            f'<div class="team-row"><span>{_team_label(t)}</span>'
            f'<span class="pts">{pts_map.get(t, 0)} pts · {played_map.get(t, 0)} j</span></div>'
            for t in teams
        )
        n_played = int(pool_matches["home_score"].notna().sum()) if "home_score" in pool_matches else 0
        st.markdown(
            f'<div class="pool-card"><div class="pool-head">GROUPE {pool} · {n_played}/{len(pool_matches)} terminés</div>'
            f"{team_rows}</div>",
            unsafe_allow_html=True,
        )
        for _, m in pool_matches.iterrows():
            mid = str(m["match_id"])
            is_sel = mid == selected_id
            label = _fixture_button_label(m, selected=is_sel)
            if st.button(
                label,
                key=f"fx_{pool}_{mid}",
                use_container_width=True,
                type="secondary",
            ):
                _select_match(mid)


def _clean_venue(venue: str | None) -> str:
    if not venue or str(venue).strip() in ("", "nan", "None"):
        return "—"
    v = str(venue).replace("(Neutral Site)", "").strip()
    return v or "—"


def _venue_detail(venue: str | None) -> str:
    clean = _clean_venue(venue)
    if not clean or clean == "—":
        return "—"
    for name, meta in STADIUMS.items():
        if name.lower() in clean.lower() or clean.lower() in name.lower():
            return f"{clean} · {meta['city']}"
    return clean


_MOIS_FR = ("jan.", "fév.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc.")
_JOURS_FR = ("lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim.")


def _venue_timezone(venue: str | None) -> ZoneInfo | None:
    tz_name = _venue_tz_name(venue)
    return ZoneInfo(tz_name) if tz_name else None


def _team_abbr(team: str) -> str:
    iso = team_iso_code(team)
    if iso:
        return _FIFA3.get(iso, iso)
    letters = "".join(c for c in str(team) if c.isalnum())
    return (letters[:3] or str(team)[:3]).upper()


def _format_kickoff_fr(match_date, kickoff_ts, venue: str | None = None) -> str:
    """Heure Paris en premier (+ stade local si connu)."""
    if kickoff_ts is not None and pd.notna(kickoff_ts):
        ts = pd.Timestamp(kickoff_ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        ts_paris = ts.tz_convert(PARIS_TZ)
        wd = _JOURS_FR[ts_paris.weekday()]
        mo = _MOIS_FR[ts_paris.month - 1]
        base = f"{wd} {ts_paris.day} {mo} {ts_paris.year} · {ts_paris.strftime('%H:%M')} (Paris)"
        vtz = _venue_timezone(venue)
        if vtz:
            local = ts.tz_convert(vtz)
            city = ""
            for _n, meta in STADIUMS.items():
                if _n.lower() in str(venue or "").lower():
                    city = str(meta.get("city", ""))
                    break
            base += f" · {local.strftime('%H:%M')} {city or 'stade'}"
        return base
    if match_date is not None and pd.notna(match_date):
        d = pd.Timestamp(match_date).date()
        wd = _JOURS_FR[pd.Timestamp(d).weekday()]
        mo = _MOIS_FR[pd.Timestamp(d).month - 1]
        return f"{wd} {d.day} {mo} {d.year}"
    return "—"


def _format_kickoff(match_date, kickoff_ts, venue: str | None = None) -> str:
    return _format_kickoff_fr(match_date, kickoff_ts, venue)


def _is_finished(row: pd.Series) -> bool:
    return pd.notna(row.get("home_score")) and pd.notna(row.get("away_score"))


def _match_past_kickoff(row: pd.Series, *, grace_hours: float = 2.5) -> bool:
    """Match dont le coup d'envoi est passé (sans score encore en base)."""
    if _is_finished(row):
        return False
    try:
        grace = pd.Timedelta(hours=grace_hours)
        now_utc = pd.Timestamp.now(tz="UTC")
        if pd.notna(row.get("kickoff_ts")):
            ko = _row_kickoff_utc(row)
            if pd.isna(ko):
                return False
            return ko + grace < now_utc
        # Sans kickoff_ts : fin de journée au stade (+ marge), pas minuit UTC
        md = pd.Timestamp(row["match_date"]).date()
        vtz = _venue_timezone(row.get("venue"))
        if vtz:
            end_local = pd.Timestamp(
                year=md.year, month=md.month, day=md.day, hour=23, minute=59, tzinfo=vtz,
            )
            end_utc = end_local.tz_convert("UTC")
        else:
            end_paris = pd.Timestamp(md, tz=PARIS_TZ) + pd.Timedelta(hours=23, minutes=59)
            end_utc = end_paris.tz_convert("UTC")
        return end_utc + grace < now_utc
    except Exception:
        return False


def _prob_labels(team_a: str, team_b: str) -> tuple[str, str, str]:
    """Libellés clairs — pas Home/Away (terrain neutre CDM)."""
    return (team_a, "Nul", team_b)


def _stage_label(is_knockout: bool, league: str) -> str:
    if is_knockout:
        return "Knockout"
    if "world cup" in str(league).lower():
        return "Group stage"
    return "League"


def render_info_chips(chips: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="info-chip"><div class="lbl">{lbl}</div><div class="val">{val}</div></div>'
        for lbl, val in chips
    )
    st.markdown(f'<div class="info-grid">{cells}</div>', unsafe_allow_html=True)


def _flag_img(team: str, size: int = 18) -> str:
    iso = team_iso_code(team)
    if iso:
        h = max(10, int(size * 0.72))
        return (
            f'<img class="flag-img" src="https://flagcdn.com/w40/{iso.lower()}.png" '
            f'width="{size}" height="{h}" alt="{iso}" onerror="this.style.display=\'none\'"/>'
        )
    return "🏳️ "


def _team_label(team: str) -> str:
    return f"{_flag_img(team)}{team}"


def _match_score_row(r: pd.Series) -> str:
    if pd.notna(r.get("home_score")) and pd.notna(r.get("away_score")):
        return f"{int(r['home_score'])}-{int(r['away_score'])}"
    return "—"


def _row_kickoff_utc(row: pd.Series) -> pd.Timestamp:
    if pd.notna(row.get("kickoff_ts")):
        kickoff = pd.Timestamp(row["kickoff_ts"])
        if kickoff.tzinfo is None:
            kickoff = kickoff.tz_localize("UTC")
        return kickoff
    md = pd.Timestamp(row["match_date"]).date()
    vtz = _venue_timezone(row.get("venue"))
    if vtz:
        local = pd.Timestamp(year=md.year, month=md.month, day=md.day, hour=15, minute=0, tzinfo=vtz)
        return local.tz_convert("UTC")
    kickoff = pd.Timestamp(row["match_date"])
    if kickoff.tzinfo is None:
        kickoff = kickoff.tz_localize("UTC")
    return kickoff


def _kickoff_mins(row: pd.Series) -> float:
    return (_row_kickoff_utc(row) - pd.Timestamp.now(tz="UTC")).total_seconds() / 60


def _match_status(row: pd.Series) -> str:
    if _is_finished(row):
        return "finished"
    mins = _kickoff_mins(row)
    if -MATCH_LIVE_WINDOW_MIN <= mins <= 15:
        return "live"
    if 15 < mins <= 60:
        return "imminent"
    return "upcoming"


def _status_badge_html(status: str) -> str:
    labels = {
        "finished": ("TERMINÉ", "done"),
        "upcoming": ("À JOUER", "soon"),
        "live": ("EN COURS", "live"),
        "imminent": ("IMMINENT", "imminent"),
    }
    text, css = labels.get(status, ("—", "soon"))
    return f'<span class="status-badge {css}">{text}</span>'


def _pick_default_match(df: pd.DataFrame) -> pd.Series:
    """Dernier match terminé en priorité, sinon prochain à jouer."""
    if df.empty:
        raise ValueError("empty dataframe")
    played = df[df.apply(_is_finished, axis=1)].copy()
    if not played.empty:
        played["_ko"] = played.apply(_row_kickoff_utc, axis=1)
        return played.sort_values("_ko", ascending=False).iloc[0]
    now = pd.Timestamp.now(tz="UTC")
    unfinished = df[~df.apply(_is_finished, axis=1)].copy()
    if unfinished.empty:
        return df.sort_values("match_date", ascending=False).iloc[0]
    unfinished["_ko"] = unfinished.apply(_row_kickoff_utc, axis=1)
    future = unfinished[unfinished["_ko"] >= now - pd.Timedelta(minutes=MATCH_LIVE_WINDOW_MIN)]
    if future.empty:
        return unfinished.sort_values("_ko", ascending=False).iloc[0]
    return future.sort_values("_ko").iloc[0]


def _lineup_squad_from_dossier(dossier: dict) -> pd.DataFrame:
    for key in ("squad_df", "top_players_df"):
        sdf = dossier.get(key)
        if isinstance(sdf, pd.DataFrame) and not sdf.empty:
            return sdf
    return pd.DataFrame()


def _scope_crumb_text(df: pd.DataFrame, scope: str, n_groups: int) -> str:
    played = int(df.apply(_is_finished, axis=1).sum())
    total = len(df)
    if scope == "cdm":
        return f"CDM 2026 · {total} matchs de poule · {played} terminés · {n_groups} groupes"
    return f"{SCOPE_LABELS.get(scope, 'Vue')} · {total} matchs · {played} terminés"


def _wc_rules_html() -> str:
    return (
        "<div class='rules-box'>"
        "<b>Format CDM 2026</b> — 48 équipes, <b>12 groupes</b> (A à L) de 4. "
        "Chaque équipe joue 3 matchs de poule.<br>"
        "<b>Points</b> : victoire <b>3</b> · nul <b>1</b> · défaite <b>0</b>. "
        "Classement : points → différence de buts → buts marqués → fair-play → tirage.<br>"
        "<b>Qualification</b> : les 2 premiers de chaque groupe + les <b>8 meilleurs 3e</b> "
        "→ 32 équipes en phase à élimination directe (1/16 → finale).<br>"
        "<b>Tableau</b> : croisement des poules selon le planning FIFA "
        "(ex. 1er A vs 2e/3e B · 1er B vs 2e/3e A — détail dans l'onglet Tournoi).</div>"
    )


def _render_timeline_card_html(
    row: pd.Series,
    *,
    merged: MergedPrediction | None,
    selected: bool,
) -> str:
    status = _match_status(row)
    css = "timeline-card"
    if selected:
        css += " sel"
    if status == "finished":
        css += " done"
    elif status == "live":
        css += " live"
    ko = _format_kickoff_fr(row["match_date"], row.get("kickoff_ts"), row.get("venue"))
    sc = _match_score_row(row)
    ab_h, ab_a = _team_abbr(str(row["home_team"])), _team_abbr(str(row["away_team"]))
    if status == "finished":
        body = f"{_team_label(row['home_team'])} <b style='color:#fbbf24'>{sc}</b> {_team_label(row['away_team'])}"
    else:
        body = f"{_team_label(row['home_team'])} vs {_team_label(row['away_team'])}"
    if merged:
        prob = (
            f"PolluxBot {ab_h} {merged.prob_home:.0%} · N {merged.prob_draw:.0%} · "
            f"{ab_a} {merged.prob_away:.0%}"
        )
    else:
        prob = "Prédiction en attente — sync ou entraînement ML"
    badge = _status_badge_html(status)
    return (
        f"<div class='{css}'>"
        f"<div class='tl-ko'>{ko} · {_venue_detail(row.get('venue'))}</div>"
        f"<div class='tl-body'>{badge} {body}</div>"
        f"<div class='tl-prob'>{prob}</div></div>"
    )


def _render_score_hero_html(row: pd.Series, home: str, away: str) -> str:
    status = _match_status(row)
    badge = _status_badge_html(status)
    if status == "finished":
        sc = f"{int(row['home_score'])} — {int(row['away_score'])}"
        sc_class = "sh-sc"
    else:
        sc = "vs"
        sc_class = "sh-sc vs"
    return (
        f'<div class="score-hero">'
        f'<div class="sh-team">{_team_label(home)}</div>'
        f'<div class="sh-mid">{badge}<div class="{sc_class}">{sc}</div></div>'
        f'<div class="sh-team">{_team_label(away)}</div>'
        f"</div>"
    )


def _fixture_button_label(m: pd.Series, *, selected: bool) -> str:
    prefix = "▶ " if selected else ""
    sc = _match_score_row(m)
    status = _match_status(m)
    icon = "✅ " if status == "finished" else ("🔴 " if status == "live" else "📅 ")
    ko = _format_kickoff_fr(m["match_date"], m.get("kickoff_ts"), m.get("venue"))
    if status == "finished":
        body = f"{m['home_team']} {sc} {m['away_team']}"
    else:
        body = f"{m['home_team']} — {m['away_team']}"
    return f"{prefix}{icon}{ko} · {body} · {_venue_detail(m.get('venue'))}"


def _actual_outcome(home_score: int, away_score: int) -> str:
    if home_score > away_score:
        return "H"
    if home_score < away_score:
        return "A"
    return "D"


def _outcome_label(code: str, home: str, away: str) -> str:
    if code == "H":
        return home
    if code == "A":
        return away
    return "Nul"


def _render_postmatch_bilan_html(
    row: pd.Series,
    home: str,
    away: str,
    pred,
    merged: MergedPrediction | None,
    events: pd.DataFrame,
    plogs: pd.DataFrame,
) -> str:
    hs, as_ = int(row["home_score"]), int(row["away_score"])
    actual = _actual_outcome(hs, as_)
    pred_pick = pred.predicted_outcome if pred else "—"
    pred_probs = (
        f"{home} {pred.prob_home:.0%} · Nul {pred.prob_draw:.0%} · {away} {pred.prob_away:.0%}"
        if pred else "—"
    )
    hit = pred and pred_pick == actual
    result_lbl = _outcome_label(actual, home, away)
    pred_lbl = _outcome_label(pred_pick, home, away) if pred else "—"

    goals_html = ""
    if not events.empty:
        goals = events[events["event_type"].astype(str).str.contains("goal", case=False, na=False)]
        if not goals.empty:
            items = "".join(
                f"<li><b>{g['minute']}'</b> {_team_label(g['team'])} — "
                f"{g['player1']}"
                f"{(' → ' + str(g['player2'])) if g.get('player2') else ''}"
                f" <span style='color:#94a3b8'>({g['score']})</span></li>"
                for _, g in goals.iterrows()
            )
            goals_html = (
                f"<div class='merge-reason'><b>Chronologie buts</b>"
                f"<ul style='margin:0.3rem 0 0 1rem'>{items}</ul></div>"
            )

    stoppage = ""
    if not events.empty:
        cards_late = events[events["minute"].astype(str).str.contains(r"\+", na=False)]
        if len(cards_late) >= 2:
            stoppage = (
                "<div class='merge-reason'>⏱️ <b>Temps additionnel marqué</b> — "
                f"{len(cards_late)} événement(s) après 90'.</div>"
            )

    xg_html = ""
    if plogs is not None and not plogs.empty:
        from pollux_markets import _normalize_team
        nh, na = _normalize_team(home), _normalize_team(away)
        xg_h = float(plogs[plogs["team"].astype(str).map(_normalize_team) == nh]["xg"].sum())
        xg_a = float(plogs[plogs["team"].astype(str).map(_normalize_team) == na]["xg"].sum())
        if xg_h + xg_a > 0.01:
            xg_html = (
                f"<div class='merge-reason'>xG match : <b>{xg_h:.2f}</b> {_team_abbr(home)} · "
                f"<b>{xg_a:.2f}</b> {_team_abbr(away)}</div>"
            )

    retro = (
        f"<div class='merge-reason'>Résultat réel : <b style='color:#fbbf24'>{hs}–{as_}</b> "
        f"({result_lbl})</div>"
        f"<div class='merge-reason'>Prévision avant KO : {pred_probs} → pick <b>{pred_lbl}</b> "
        f"{'✅' if hit else '❌'}</div>"
    )
    if merged:
        retro += (
            f"<div class='merge-reason'>Fusion pré-match : "
            f"{merged.prob_home:.0%} / {merged.prob_draw:.0%} / {merged.prob_away:.0%}</div>"
        )
    return (
        f"<div class='merge-panel'>"
        f"<div class='mp-title'>Bilan post-match</div>"
        f"{retro}{xg_html}{goals_html}{stoppage}</div>"
    )


def _lineup_slots_from_db(lineup_df: pd.DataFrame, team: str, formation: str) -> list[dict]:
    if lineup_df is None or lineup_df.empty:
        return []
    from pollux_markets import _normalize_team

    nt = _normalize_team(team)
    sub = lineup_df[lineup_df["team"].astype(str).map(_normalize_team) == nt]
    if sub.empty:
        return []
    starters = sub[sub["is_starter"] == True]  # noqa: E712
    if starters.empty:
        starters = sub.nlargest(11, "minutes")
    players: list[dict] = []
    for _, r in starters.head(11).iterrows():
        card = build_player_fifa_card(r)
        players.append({
            "player_name": str(r["player_name"]),
            "role": card["position"],
            "ovr": card["ovr"],
            "skeleton": False,
        })
    return map_lineup_to_pitch_lines(players, formation)


def _fmt_pct(p: float) -> str:
    """Affichage proba — évite 0.0% trompeur sur valeurs > 0."""
    if p <= 0:
        return "0.0%"
    if p < 0.001:
        return "<0.1%"
    return f"{p:.1%}"


def _render_merged_panel_html(merged: MergedPrediction, labels: tuple[str, str, str]) -> str:
    reasons = "".join(f'<div class="merge-reason">{r}</div>' for r in merged.reasoning)

    layer_labels = {
        "elo": "Elo (formule)",
        "poisson": "Poisson (λ)",
        "classifier": "XGBoost / GBM",
        "ml_stored": "ML stocké",
    }
    book_labels = {"betclic": "Betclic", "winamax": "Winamax", "books_fr": "Books FR (moyenne)"}
    final_labels = {"pollux_stack": "Stack Pollux", "final": "FINAL 50/50"}

    def _row(name: str, probs: dict[str, float], wt: str, *, bold: bool = False) -> str:
        style = "font-weight:700;color:#fbbf24" if bold else ""
        return (
            f"<tr style='{style}'><td>{name}</td><td>{wt}</td>"
            f"<td>{_fmt_pct(probs.get('home', 0))}</td>"
            f"<td>{_fmt_pct(probs.get('draw', 0))}</td>"
            f"<td>{_fmt_pct(probs.get('away', 0))}</td></tr>"
        )

    src_rows = ""
    layers = merged.pollux_layers or {
        k: v for k, v in merged.sources_used.items()
        if k in ("elo", "poisson", "classifier", "ml_stored")
    }
    if layers:
        src_rows += "<tr><td colspan='5' style='color:#94a3b8;font-size:0.7rem'>Réflexions internes Pollux</td></tr>"
        for key, probs in layers.items():
            src_rows += _row(layer_labels.get(key, key), probs, "—")
    if "pollux_stack" in merged.sources_used:
        src_rows += _row(
            final_labels["pollux_stack"],
            merged.sources_used["pollux_stack"],
            f"{merged.weights_applied.get('pollux_stack', 0):.0%}",
            bold=True,
        )
    books = merged.books_detail or {
        k: v for k, v in merged.sources_used.items() if k in ("betclic", "winamax")
    }
    if books or "books_fr" in merged.sources_used:
        src_rows += "<tr><td colspan='5' style='color:#94a3b8;font-size:0.7rem'>Marché FR (Betclic · Winamax)</td></tr>"
        for key, probs in books.items():
            src_rows += _row(book_labels.get(key, key), probs, "—")
        if "books_fr" in merged.sources_used:
            src_rows += _row(
                book_labels["books_fr"],
                merged.sources_used["books_fr"],
                f"{merged.weights_applied.get('books_fr', 0):.0%}",
                bold=True,
            )
    if "final" in merged.sources_used:
        src_rows += _row(
            final_labels["final"],
            merged.sources_used["final"],
            "100%",
            bold=True,
        )

    ab_h, ab_a = _team_abbr(labels[0]), _team_abbr(labels[2])
    insights = ""
    meta = getattr(merged, "meta", {}) or {}
    if meta.get("lambda_home") is not None:
        insights += (
            f'<div class="merge-reason">λ buts attendus : '
            f'<b>{meta["lambda_home"]:.2f}</b> {_team_abbr(labels[0])} · '
            f'<b>{meta["lambda_away"]:.2f}</b> {_team_abbr(labels[2])}</div>'
        )
    for key, lbl in (("edge_home", ab_h), ("edge_draw", "Nul"), ("edge_away", ab_a)):
        if key in meta and abs(meta[key]) >= 0.005:
            insights += (
                f'<div class="merge-reason">Écart final vs books ({lbl}) : '
                f'<b>{"+" if meta[key] > 0 else ""}{meta[key]:.1%}</b></div>'
            )

    return (
        f'<div class="merge-panel">'
        f'<div class="mp-title">Prédiction fusionnée PolluxBot</div>'
        f'<div class="metric-grid">'
        f'<div class="metric-cell"><div class="lbl">{labels[0]}</div>'
        f'<div class="val">{merged.prob_home:.1%}</div></div>'
        f'<div class="metric-cell"><div class="lbl">{labels[1]}</div>'
        f'<div class="val">{merged.prob_draw:.1%}</div></div>'
        f'<div class="metric-cell"><div class="lbl">{labels[2]}</div>'
        f'<div class="val">{merged.prob_away:.1%}</div></div>'
        f"</div>"
        f'<div class="merge-conf" style="margin-top:0.5rem">'
        f"Confiance · {merged.confidence:.0%} · "
        f"{len(layers)} réflexion(s) · {len(books)} book(s)"
        f"</div>"
        f'<div class="bb-table-scroll" style="margin-top:0.6rem"><table class="bloomberg-table">'
        f"<thead><tr><th>Source</th><th>Poids final</th><th>{ab_h}</th><th>N</th><th>{ab_a}</th></tr></thead>"
        f"<tbody>{src_rows}</tbody></table></div>"
        f'<div style="margin-top:0.55rem">{insights}{reasons}</div></div>'
    )


def _render_detailed_explanations_html(
    merged: MergedPrediction,
    labels: tuple[str, str, str],
    *,
    layers=None,
    markets=None,
    stakes_summary: str = "",
) -> str:
    """Panneau portfolio : décomposition 1X2, λ, marchés dérivés, edges, lecture métier."""
    ab_h, ab_d, ab_a = _team_abbr(labels[0]), "Nul", _team_abbr(labels[2])
    pick_code, pick_p = pick_favored_outcome({
        "home": merged.prob_home,
        "draw": merged.prob_draw,
        "away": merged.prob_away,
    })
    pick_lbl = labels[0] if pick_code == "home" else (labels[1] if pick_code == "draw" else labels[2])

    layer_rows = ""
    if layers is not None:
        for key, lbl in (
            ("elo", "Elo — ratings pré-match"),
            ("poisson", "Poisson — matrice λ"),
            ("classifier", "Classifieur — XGBoost/GBM calibré"),
        ):
            probs = getattr(layers, key, None)
            if probs:
                layer_rows += (
                    f"<tr><td>{lbl}</td>"
                    f"<td>{_fmt_pct(probs['home'])}</td>"
                    f"<td>{_fmt_pct(probs['draw'])}</td>"
                    f"<td>{_fmt_pct(probs['away'])}</td></tr>"
                )
        layer_rows += (
            f"<tr style='font-weight:700;color:#fbbf24'>"
            f"<td>Stack Pollux (moyenne)</td>"
            f"<td>{_fmt_pct(layers.pollux_stack['home'])}</td>"
            f"<td>{_fmt_pct(layers.pollux_stack['draw'])}</td>"
            f"<td>{_fmt_pct(layers.pollux_stack['away'])}</td></tr>"
        )

    market_block = ""
    if markets is not None:
        market_block = (
            f"<div class='panel' style='margin-top:0.75rem'>"
            f"<div class='panel-title'>Marchés dérivés (Poisson λ)</div>"
            f"<div class='metric-grid'>"
            f"<div class='metric-cell'><div class='lbl'>Over 1.5</div><div class='val'>{markets.over_15:.1%}</div></div>"
            f"<div class='metric-cell'><div class='lbl'>Over 2.5</div><div class='val'>{markets.over_25:.1%}</div></div>"
            f"<div class='metric-cell'><div class='lbl'>Over 3.5</div><div class='val'>{markets.over_35:.1%}</div></div>"
            f"<div class='metric-cell'><div class='lbl'>BTTS Oui</div><div class='val'>{markets.btts_yes:.1%}</div></div>"
            f"</div>"
            f"<div style='margin-top:0.5rem;font-size:0.8rem;color:#94a3b8'>Scores exacts les plus probables</div>"
            f"<div class='metric-grid'>"
            + "".join(
                f"<div class='metric-cell'><div class='lbl'>{sc}</div><div class='val'>{p:.1%}</div></div>"
                for sc, p in markets.top_scorelines[:6]
            )
            + "</div></div>"
        )

    reasons = "".join(f'<div class="merge-reason">• {r}</div>' for r in merged.reasoning)
    stakes_line = (
        f'<div class="merge-reason"><b>Contexte</b> — {stakes_summary}</div>'
        if stakes_summary else ""
    )
    meta = merged.meta or {}
    lambda_line = ""
    if layers is not None:
        lambda_line = (
            f'<div class="merge-reason">λ buts attendus : '
            f'<b>{layers.lambda_home:.2f}</b> {ab_h} · '
            f'<b>{layers.lambda_away:.2f}</b> {ab_a} '
            f"(total {layers.lambda_home + layers.lambda_away:.2f})</div>"
        )
    elif meta.get("lambda_home") is not None:
        lambda_line = (
            f'<div class="merge-reason">λ archivés : '
            f"<b>{meta['lambda_home']:.2f}</b> · <b>{meta['lambda_away']:.2f}</b></div>"
        )

    edge_lines = ""
    for key, lbl in (("edge_home", ab_h), ("edge_draw", ab_d), ("edge_away", ab_a)):
        if key in meta and abs(meta[key]) >= 0.005:
            edge_lines += (
                f'<div class="merge-reason">Écart Pollux vs books ({lbl}) : '
                f'<b>{"+" if meta[key] > 0 else ""}{meta[key]:.1%}</b></div>'
            )

    return (
        f'<div class="merge-panel">'
        f'<div class="mp-title">Explications détaillées</div>'
        f'<div class="merge-reason" style="margin-bottom:0.5rem">'
        f"Verdict PolluxBot : <b style='color:#fbbf24'>{pick_lbl}</b> "
        f"({pick_p:.1%}) · confiance modèle {merged.confidence:.0%}"
        f"</div>"
        f"{stakes_line}{lambda_line}{edge_lines}"
        f'<div class="metric-grid" style="margin-top:0.5rem">'
        f'<div class="metric-cell"><div class="lbl">{labels[0]}</div>'
        f'<div class="val">{merged.prob_home:.1%}</div></div>'
        f'<div class="metric-cell"><div class="lbl">{labels[1]}</div>'
        f'<div class="val">{merged.prob_draw:.1%}</div></div>'
        f'<div class="metric-cell"><div class="lbl">{labels[2]}</div>'
        f'<div class="val">{merged.prob_away:.1%}</div></div>'
        f"</div>"
        + (
            f'<div class="bb-table-scroll" style="margin-top:0.65rem"><table class="bloomberg-table">'
            f"<thead><tr><th>Couche interne</th><th>{ab_h}</th><th>N</th><th>{ab_a}</th></tr></thead>"
            f"<tbody>{layer_rows}</tbody></table></div>"
            if layer_rows else ""
        )
        + market_block
        + f'<div style="margin-top:0.65rem"><div style="font-size:0.75rem;color:#94a3b8;margin-bottom:0.25rem">Chaîne de raisonnement</div>{reasons}</div>'
        f"</div>"
    )


def _render_methodology_html(layers=None, *, home: str = "", away: str = "") -> str:
    """Explication pédagogique : origine Elo / Poisson / classifieur."""
    elo_vals = ""
    if layers is not None:
        e = layers.elo
        elo_vals = (
            f"<div class='merge-reason' style='margin-top:0.35rem'>"
            f"Elo pré-match actuel : <b>{e['home']:.0%}</b> {home} · "
            f"<b>{e['draw']:.0%}</b> nul · "
            f"<b>{e['away']:.0%}</b> {away}"
            f" (ratings recalculés sur historique DuckDB, strictement avant KO)</div>"
        )
    feat_list = ", ".join(TEAM_FEATURES[:8]) + "…"
    rows = [
        (
            "1 · Elo",
            "Historique des matchs en base → rating par équipe (départ 1500, K=40). "
            "ΔElo = Elo_dom − Elo_ext (terrain neutre CDM). "
            "P(nul) = 27% × exp(−|ΔElo|/250), borné 8–32%. Le reste est partagé entre victoire domicile et extérieur.",
        ),
        (
            "2 · Poisson (λ)",
            "λ = 35% régression GBM + 65% prior (45% carrière tous matchs, 35% Elo implicite, "
            "20% tendance 5 matchs + xG effectif joueurs). Matrice scores Poisson → P(H/D/A). "
            "Terrain neutre : priors symétriques.",
        ),
        (
            "3 · Classifieur ML",
            f"Modèle 3 classes entraîné sur historique international ({feat_list}). "
            "Calibrage isotonique out-of-fold. Probabilités H/D/A directes.",
        ),
        (
            "Stack Pollux",
            "Moyenne arithmétique des 3 couches ci-dessus (renormalisée à 100%).",
        ),
        (
            "Fusion finale",
            "50 % stack Pollux + 50 % moyenne de-vig Betclic & Winamax (OddsAPI) si cotes dispo, "
            "sinon 100 % stack.",
        ),
    ]
    body = "".join(
        f"<div class='merge-reason'><b>{title}</b> — {txt}</div>" for title, txt in rows
    )
    lam = ""
    if layers is not None:
        lam = (
            f"<div class='merge-reason'>λ utilisés : "
            f"<b>{layers.lambda_home:.2f}</b> buts attendus {home} · "
            f"<b>{layers.lambda_away:.2f}</b> {away}</div>"
        )
    return (
        f"<div class='rules-box' style='margin-top:0.5rem'>"
        f"<b>Origine des probabilités</b> — tout est calculé localement depuis DuckDB + modèle joblib "
        f"(pas de boîte noire externe pour le stack).{elo_vals}{lam}{body}</div>"
    )


def _heuristic_shap_drivers(layers, home: str, away: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Drivers explicables quand SHAP phase2 absent — depuis λ breakdown + couches."""
    pos: list[tuple[str, float]] = []
    neg: list[tuple[str, float]] = []
    if layers is None:
        return pos, neg
    br = layers.lambda_breakdown or {}
    bh, ba = br.get("home", {}), br.get("away", {})
    if bh.get("career") and ba.get("career"):
        d = float(bh["career"]) - float(ba["career"])
        (pos if d > 0 else neg).append((f"Attaque carrière ({home})", abs(d)))
    if bh.get("form5") and ba.get("form5"):
        d = float(bh["form5"]) - float(ba["form5"])
        (pos if d > 0 else neg).append((f"Tendance 5m ({home})", abs(d)))
    if bh.get("elo") and ba.get("elo"):
        d = float(bh["elo"]) - float(ba["elo"])
        (pos if d > 0 else neg).append((f"λ Elo implicite ({home})", abs(d)))
    if layers.elo:
        ed = layers.elo["home"] - layers.elo["away"]
        (pos if ed > 0 else neg).append(("Elo win prob Δ", abs(ed)))
    pd_ = layers.poisson["home"] - layers.poisson["away"]
    (pos if pd_ > 0 else neg).append(("Poisson win mass Δ", abs(pd_)))
    return pos[:3], neg[:3]


def _render_poisson_explainer_ui(layers, home: str, away: str) -> None:
    if layers is None:
        st.caption("Couches Poisson indisponibles.")
        return
    p = layers.poisson
    st.markdown(
        f"Le modèle **Poisson** donne **{p['home']:.0%}** à {home} car les buts attendus "
        f"sont **λ {home} = {layers.lambda_home:.2f}** vs **λ {away} = {layers.lambda_away:.2f}**. "
        f"Un écart de λ de ~{layers.lambda_home - layers.lambda_away:.1f} buts déplace fortement la masse "
        f"de probabilité vers l'équipe qui marque plus (matrice scores 0–7)."
    )
    br = layers.lambda_breakdown or {}
    if br:
        st.caption(br.get("weights", "35% GBM + 65% prior multi-sources"))
        c1, c2 = st.columns(2)
        for col, side, label in ((c1, "home", home), (c2, "away", away)):
            b = br.get(side, {})
            with col:
                st.markdown(
                    f"**{label}** — prior λ\n"
                    f"- Carrière (tous matchs) : {b.get('career', 0):.2f} buts/m\n"
                    f"- Elo implicite : {b.get('elo', 0):.2f}\n"
                    f"- Tendance 5 matchs : {b.get('form5', 0):.2f}\n"
                    f"- xG effectif carrière : {b.get('squad_xg', 0):.2f}"
                )
        if br.get("neutral"):
            st.info("Terrain neutre CDM — priors symétriques (pas d'avantage domicile artificiel).")
        if p["home"] > 0.6 and layers.elo.get("away", 0) > layers.elo.get("home", 0):
            st.warning(
                "Écart Poisson vs Elo/books : la forme récente + carrière attaque tire λ vers "
                f"{home}, alors que le marché et l'Elo favorisent plutôt {away}. "
                "La fusion finale 50/50 books atténue cet écart."
            )


def _render_prediction_detail_ui(
    merged_current,
    prob_lbl,
    *,
    layers,
    markets,
    stakes,
    floor,
    has_odds,
    sharp,
    massive,
    home: str,
    away: str,
    finished: bool,
    show_header: bool = True,
    compact: bool = False,
) -> None:
    if show_header:
        pick_code, pick_p = pick_favored_outcome({
            "home": merged_current.prob_home,
            "draw": merged_current.prob_draw,
            "away": merged_current.prob_away,
        })
        pick_lbl = _outcome_to_team(pick_code, home, away)
        st.markdown(
            f"### Verdict : **{pick_lbl}** ({pick_p:.0%}) · confiance {merged_current.confidence:.0%}"
        )
        m1, m2, m3 = st.columns(3)
        m1.metric(prob_lbl[0], f"{merged_current.prob_home:.1%}")
        m2.metric(prob_lbl[1], f"{merged_current.prob_draw:.1%}")
        m3.metric(prob_lbl[2], f"{merged_current.prob_away:.1%}")

    if compact:
        if merged_current.reasoning:
            for r in merged_current.reasoning[:3]:
                st.markdown(f"- {r}")
        if markets is not None:
            st.caption(
                f"Over 2.5 **{markets.over_25:.0%}** · BTTS **{markets.btts_yes:.0%}** · "
                f"Over 1.5 **{markets.over_15:.0%}**"
            )
        if massive:
            for e in massive[:3]:
                st.markdown(
                    f"<span class='badge-edge'>Edge {e['outcome']}: "
                    f"{e['stack']:.0%} vs {e['consensus']:.0%}</span>",
                    unsafe_allow_html=True,
                )
        with st.expander("🔬 Détail technique (λ, couches, cotes)", expanded=False):
            _render_prediction_detail_ui(
                merged_current, prob_lbl,
                layers=layers, markets=markets, stakes=stakes, floor=floor,
                has_odds=has_odds, sharp=sharp, massive=massive,
                home=home, away=away, finished=finished,
                show_header=False, compact=False,
            )
        return

    with st.expander("🎯 Pourquoi ce verdict ?", expanded=False):
        for r in merged_current.reasoning[:4]:
            st.markdown(f"- {r}")

    with st.expander("📐 Poisson — pourquoi ces λ ?", expanded=False):
        _render_poisson_explainer_ui(layers, home, away)

    with st.expander("🧮 Couches internes (Elo · Poisson · ML)", expanded=False):
        if layers is not None:
            rows = [
                ("Elo", layers.elo),
                ("Poisson λ", layers.poisson),
                ("Classifieur ML", layers.classifier),
                ("Stack Pollux", layers.pollux_stack),
            ]
            tbl = pd.DataFrame(
                {prob_lbl[0]: [r[1]["home"] for r in rows], "Nul": [r[1]["draw"] for r in rows],
                 prob_lbl[2]: [r[1]["away"] for r in rows]},
                index=[r[0] for r in rows],
            )
            render_table(tbl.reset_index().rename(columns={"index": "Modèle"}), pct_cols=(prob_lbl[0], "Nul", prob_lbl[2]))
        else:
            st.caption("Couches non chargées — lance refresh ML.")

    if markets is not None:
        with st.expander("📊 Marchés dérivés (Over/BTTS/scores)", expanded=False):
            st.markdown(
                f"Over 1.5 **{markets.over_15:.0%}** · Over 2.5 **{markets.over_25:.0%}** · "
                f"BTTS **{markets.btts_yes:.0%}**"
            )
            sc_txt = " · ".join(f"{sc} {p:.0%}" for sc, p in markets.top_scorelines[:5])
            st.caption(f"Scores exacts : {sc_txt}")

    with st.expander("💱 Fusion books & edges", expanded=False):
        st.markdown(_render_merged_panel_html(merged_current, prob_lbl), unsafe_allow_html=True)
        if has_odds and not floor.empty:
            render_table(
                floor,
                pct_cols=("Stack", "Betclic", "Winamax", "Polymarket", "Consensus"),
                signed_pct_cols=("Edge vs Cons.",),
            )
        else:
            st.caption("Pas de cotes FR — verdict = 100 % stack Pollux.")
        if massive:
            for e in massive:
                st.markdown(f"- **{e['outcome']}** — stack {e['stack']:.1%} vs books {e['consensus']:.1%}")

    with st.expander("📚 Méthodologie complète", expanded=False):
        st.markdown(_render_methodology_html(layers, home=home, away=away), unsafe_allow_html=True)


@st.cache_data(ttl=180, show_spinner=False)
def _cached_reflection_layers(match_id: str, _rev: str):
    return compute_reflection_layers(match_id)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_match_events(match_id: str, _rev: str) -> pd.DataFrame:
    return get_match_events(match_id)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_match_plogs(
    match_id: str,
    home_team: str,
    away_team: str,
    match_date: str,
    _rev: str,
) -> pd.DataFrame:
    return get_match_player_logs(
        match_id,
        home_team=home_team,
        away_team=away_team,
        match_date=match_date,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_match_lineups(match_id: str, _rev: str) -> pd.DataFrame:
    return get_match_lineups(match_id)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_prob_lookup(match_ids: tuple[str, ...], version: str) -> dict[str, dict]:
    """Serializable cache wrapper — returns dict mid -> merged dict fields."""
    store = DataStore()
    with store.connection() as con:
        mdf = con.execute(
            "SELECT * FROM matches WHERE match_id IN (SELECT UNNEST(?))",
            [list(match_ids)],
        ).df()
    markets = load_markets_from_snapshots(list(match_ids))
    lookup = build_prob_lookup(mdf, market_by_match=markets)
    out: dict[str, dict] = {}
    for mid, mp in lookup.items():
        out[mid] = {
            "prob_home": mp.prob_home,
            "prob_draw": mp.prob_draw,
            "prob_away": mp.prob_away,
            "sources_used": mp.sources_used,
            "weights_applied": mp.weights_applied,
            "reasoning": mp.reasoning,
            "confidence": mp.confidence,
            "pollux_layers": mp.pollux_layers,
            "books_detail": mp.books_detail,
            "meta": mp.meta,
        }
    return out


def _get_prob_lookup(overview: pd.DataFrame) -> dict[str, MergedPrediction]:
    mids = tuple(sorted(str(x) for x in overview["match_id"].tolist()))
    ver = prob_lookup_version(overview)
    raw = _cached_prob_lookup(mids, ver)
    return {mid: _merged_from_ser(v) for mid, v in raw.items()}


def _render_stat_lineage_html(title: str, rows: list[tuple[str, str]]) -> str:
    body = "".join(
        f'<div class="sl-row"><b>{label}</b> — {detail}</div>' for label, detail in rows
    )
    return f'<div class="stat-lineage"><div class="sl-title">{title}</div>{body}</div>'


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_champ_probs(
    qual_tuple: tuple[tuple[str, float], ...],
    strength_tuple: tuple[tuple[str, float], ...],
    db_rev: str,
    sim_seed: int,
) -> dict[str, float]:
    qual = dict(qual_tuple)
    strength = dict(strength_tuple)
    return estimate_tournament_winner(qual, strength, seed=sim_seed)


def _render_home_match_rows(
    block: pd.DataFrame,
    *,
    home_prob_lookup: dict[str, MergedPrediction],
    selected_id: str,
    key_prefix: str,
) -> None:
    for _, m in block.iterrows():
        mid = str(m["match_id"])
        mp = home_prob_lookup.get(mid)
        st.markdown(
            _render_timeline_card_html(m, merged=mp, selected=mid == selected_id),
            unsafe_allow_html=True,
        )
        if st.button(
            f"Analyser · {m['home_team']} vs {m['away_team']}",
            key=f"{key_prefix}_{mid}",
            use_container_width=True,
            type="secondary",
        ):
            _select_match(mid)


def _render_comp_match_detail(
    mid: str,
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    prob_lookup: dict[str, MergedPrediction],
) -> None:
    """Fiche compacte sous la grille groupes."""
    fx = overview[overview["match_id"].astype(str) == str(mid)]
    if fx.empty:
        return
    fx_row = fx.iloc[0]
    mp = prob_lookup.get(str(mid))
    h, a = str(fx_row["home_team"]), str(fx_row["away_team"])
    pool = wc_groups.get(h, "—")
    st.markdown(
        f'<div class="comp-detail-bar">'
        f'<b>{_team_label(h)}</b> vs <b>{_team_label(a)}</b> · Groupe {pool}'
        f'</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        if _is_finished(fx_row):
            st.metric("Score", _match_score_row(fx_row))
        elif mp:
            st.metric("Pollux H·N·A", f"{mp.prob_home:.0%} · {mp.prob_draw:.0%} · {mp.prob_away:.0%}")
        st.caption(_format_kickoff_fr(fx_row["match_date"], fx_row.get("kickoff_ts"), fx_row.get("venue")))
    with c2:
        hd = get_team_dossier(h, league="INT-World Cup")
        st.caption(f"{h} · {hd.get('formation', '—')} · forme {hd.get('form', {}).get('form_str', '—')}")
    with c3:
        ad = get_team_dossier(a, league="INT-World Cup")
        st.caption(f"{a} · {ad.get('formation', '—')} · forme {ad.get('form', {}).get('form_str', '—')}")
    if st.button("⚽ Analyser ce match", key=f"comp_analyze_{mid}", type="primary", use_container_width=True):
        _select_match(mid)
        st.session_state.main_tab = "match"
        st.rerun()


@st.fragment
def _fragment_competition_home(
    overview: pd.DataFrame,
    wc_groups: dict[str, str],
    ui_rev: str,
    *,
    selected_id: str | None,
) -> None:
    """12 groupes — léger, clic match → détail (pas de recherche)."""
    wc_tuple = tuple(sorted(wc_groups.items()))
    mids = tuple(sorted(str(x) for x in overview["match_id"].tolist()))
    tree = _cached_light_pool_view(mids, ui_rev, wc_tuple)

    if "comp_pick_mid" not in st.session_state:
        st.session_state.comp_pick_mid = selected_id

    for row_start in range(0, len(tree), 4):
        cols = st.columns(4)
        for col, pool_data in zip(cols, tree[row_start: row_start + 4]):
            with col:
                pool = pool_data["pool"]
                st.markdown(
                    f'<div class="comp-pool-head">Groupe {pool} · '
                    f'{pool_data.get("n_played", 0)}/{pool_data.get("n_total", 0)}</div>',
                    unsafe_allow_html=True,
                )
                for i, tr in enumerate(pool_data.get("teams", [])):
                    medal = "🥇" if i == 0 else ("🥈" if i == 1 else "")
                    st.markdown(
                        f'{medal} {_flag_img(tr["team"], 14)}'
                        f'<span style="font-size:0.78rem">{_short_team_name(tr["team"])}</span> '
                        f'<b>{tr["points"]}</b> <span style="color:#64748b;font-size:0.65rem">'
                        f'Q{tr["p_qualify"]:.0%}</span>',
                        unsafe_allow_html=True,
                    )
                for fx in pool_data.get("fixtures", []):
                    mid = str(fx["match_id"])
                    sc = fx.get("score", "—") if fx.get("finished") else str(fx.get("date", ""))[5:]
                    label = f"{_team_abbr(fx['home'])} {sc} {_team_abbr(fx['away'])}"
                    sel = mid == str(st.session_state.get("comp_pick_mid") or "")
                    if st.button(
                        label,
                        key=f"comp_fx_{mid}",
                        use_container_width=True,
                        type="primary" if sel else "secondary",
                    ):
                        st.session_state.comp_pick_mid = mid

    pick = st.session_state.get("comp_pick_mid")
    if pick:
        _mids_one = (str(pick),)
        _ver = prob_lookup_version(overview[overview["match_id"].astype(str) == str(pick)])
        _raw = _cached_prob_lookup(_mids_one, _ver)
        _plookup = {k: _merged_from_ser(v) for k, v in _raw.items()}
        _render_comp_match_detail(pick, overview, wc_groups, _plookup)


def _short_team_name(team: str, n: int = 13) -> str:
    t = str(team)
    return t if len(t) <= n else t[: n - 1] + "…"


@st.fragment
def _fragment_match_verdict_radar(
    *,
    demo: dict,
    row: pd.Series,
    match_id: str,
    merged_current: MergedPrediction,
    prob_lbl: tuple[str, str, str],
    finished: bool,
    ui_rev: str,
) -> None:
    """Bloc verdict + radar — rechargement isolé (st.fragment)."""
    _ref_iso = str(row["match_date"])[:10]
    _hero = _cached_match_hero(
        match_id, demo["home_team"], demo["away_team"], _ref_iso, _row_sig(row), ui_rev,
        str(row["league"] or "") or None, str(row["competition"] or ""), finished,
    )
    _radar_h, _radar_a = _hero["radar"]
    _pick_code, _ = pick_favored_outcome({
        "home": merged_current.prob_home,
        "draw": merged_current.prob_draw,
        "away": merged_current.prob_away,
    })
    _pick_lbl = _outcome_to_team(_pick_code, demo["home_team"], demo["away_team"])

    col1, col2 = st.columns([2, 1], gap="medium")
    with col1:
        _vc1, _vc2, _vc3, _vc4 = st.columns(4)
        _vc1.metric("Verdict Pollux", f"{_pick_lbl}")
        _vc2.metric(prob_lbl[0], f"{merged_current.prob_home:.0%}")
        _vc3.metric(prob_lbl[1], f"{merged_current.prob_draw:.0%}")
        _vc4.metric(prob_lbl[2], f"{merged_current.prob_away:.0%}")
        if merged_current.confidence:
            st.caption(f"Confiance {merged_current.confidence:.0%}")
        if merged_current.reasoning:
            st.caption(merged_current.reasoning[0] if merged_current.reasoning else "")
    with col2:
        with st.container(border=True):
            st.markdown("**Radar tactique**")
            st.caption("Percentiles vs pool CDM")
            st.markdown(
                f'<div class="radar-panel">{render_radar_svg(_radar_h, _radar_a, demo["home_team"], demo["away_team"])}</div>',
                unsafe_allow_html=True,
            )


def _prepare_match_context(
    row: pd.Series,
    match_id: str,
    wc_groups: dict[str, str],
    ui_rev: str,
) -> dict:
    """Contexte match — cache disque + overlay bundle session si dispo."""
    wc_tuple = tuple(sorted(wc_groups.items()))
    ctx = dict(_prepare_match_ctx_cached(match_id, _row_sig(row), ui_rev, wc_tuple))
    if not ctx:
        return {}
    live_bundle = st.session_state.get("market_bundle") or {}
    if live_bundle.get("1x2") or live_bundle.get("consensus"):
        bundle = dict(live_bundle)
        if not bundle.get("consensus") and bundle.get("1x2"):
            dev = bundle["1x2"]
            bundle["consensus"] = {
                k: float(np.mean([dev[b][k] for b in dev])) for k in ("home", "draw", "away")
            }
        merged_current = merge_match_probabilities(
            {},
            bundle if bundle.get("1x2") or bundle.get("consensus") else None,
            match_id=match_id,
        )
        stack_probs = hda_to_ml_codes(merged_current.sources_used.get("pollux_stack", {}))
        ctx["bundle"] = bundle
        ctx["consensus"] = bundle.get("consensus") or {}
        ctx["has_odds"] = bool(bundle.get("1x2"))
        ctx["merged_current"] = merged_current
        ctx["ml_probs"] = stack_probs
        ctx["massive"] = (
            detect_massive_edges(ctx["consensus"], stack_probs)
            if sum(ctx["consensus"].values()) > 0.05 else []
        )
        ctx["floor"] = build_trading_floor_table(bundle, stack_probs) if bundle.get("1x2") else pd.DataFrame()
        if "sharp_match" not in st.session_state or st.session_state.sharp_match != match_id:
            st.session_state.sharp_match = match_id
            st.session_state.sharp = detect_sharp_money(match_id, "betclic") if bundle.get("1x2") else {}
        ctx["sharp"] = st.session_state.sharp or ctx.get("sharp", {})
    venue_raw = str(row.get("venue") or "").strip()
    if not is_running(f"wx_{match_id}") and venue_raw and venue_raw not in {"—", "-", "nan"}:
        wx = get_weather_for_match(match_id)
        if not wx.get("available"):
            kickoff = pd.Timestamp(row["match_date"]).to_pydatetime().replace(tzinfo=timezone.utc)
            if pd.notna(row.get("kickoff_ts")):
                kickoff = pd.Timestamp(row["kickoff_ts"]).to_pydatetime()
                if kickoff.tzinfo is None:
                    kickoff = kickoff.replace(tzinfo=timezone.utc)
            start_background(
                f"wx_{match_id}",
                lambda _mid=match_id, _ven=venue_raw, _ko=kickoff: ensure_weather_for_match(_mid, _ven, _ko),
                message="Météo Open-Meteo",
            )
        elif wx.get("temperature_c") is not None:
            ctx["weather_txt"] = (
                f"{float(wx['temperature_c']):.0f}°C · pluie {float(wx.get('precipitation_mm') or 0):.1f}mm · "
                f"vent {float(wx.get('wind_speed_kmh') or 0):.0f} km/h"
            )
    return ctx


def _render_match_cards_html(
    df: pd.DataFrame,
    *,
    selected_id: str,
    css_class: str,
) -> str:
    if df.empty:
        return f"<div class='match-card {css_class}'>— aucun match —</div>"
    cards: list[str] = []
    for _, r in df.iterrows():
        mid = str(r["match_id"])
        sel = " selected" if mid == selected_id else ""
        score = _match_score_row(r)
        venue = _venue_detail(r.get("venue"))
        ko = _format_kickoff(r["match_date"], r.get("kickoff_ts"), r.get("venue"))
        cards.append(
            f'<div class="match-card {css_class}{sel}">'
            f'<div class="mc-date">{str(r["match_date"])[:10]} · {ko}</div>'
            f'<div class="mc-teams">{_team_label(r["home_team"])} vs {_team_label(r["away_team"])}</div>'
            f'<div class="mc-meta">Score {score} · {venue}</div>'
            f"</div>"
        )
    return "".join(cards)


def _render_team_history_block(
    team: str,
    league: str,
    competition: str,
    ref_date,
    *,
    recent: list[dict] | None = None,
) -> None:
    st.markdown(f"**{_team_label(team)}** — historique", unsafe_allow_html=True)
    if recent:
        rows = []
        for r in recent[:4]:
            opp = r["away_team"] if r["home_team"] == team else r["home_team"]
            ha = "D" if r["home_team"] == team else "E"
            if r.get("home_score") is not None and r.get("away_score") is not None:
                sc = f"{int(r['home_score'])}-{int(r['away_score'])}"
            else:
                sc = "—"
            rows.append({
                "Date": str(r["match_date"])[:10],
                "Adv.": f"{_flag_img(opp)}{opp} ({ha})",
                "Score": sc,
            })
        if rows:
            render_table(pd.DataFrame(rows))
            return
    st.caption("Historique disponible après sync Scores (sidebar).")


# ── Load fixture context from DuckDB (cached — instant) ─────────────────────

DB_REV = get_db_revision()
matches = _load_matches_db()
_ensure_dossiers_background()

if matches.empty:
    st.markdown(
        "<div class='panel'><div class='panel-title'>No matches in DB</div>"
        "Base DuckDB vide. Clique <b>⟳ Sync FBref</b> (barre du haut ou panneau latéral) pour ingérer la Coupe du Monde.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

matches["match_date"] = pd.to_datetime(matches["match_date"])
comp_options_all = sorted([c for c in matches["competition"].dropna().unique().tolist() if str(c).strip()])
league_options_all = sorted([c for c in matches["league"].dropna().unique().tolist() if str(c).strip()])
league_options_clubs = [l for l in league_options_all if "world cup" not in str(l).lower()]
cdm_df = matches[matches.apply(_is_cdm_row, axis=1)]
clubs_df = matches[~matches.apply(_is_cdm_row, axis=1)]

if "scope_mode" not in st.session_state:
    st.session_state.scope_mode = "cdm"
if "selected_competition" not in st.session_state:
    st.session_state.selected_competition = ""
if "selected_league" not in st.session_state:
    st.session_state.selected_league = ""
if "main_tab" not in st.session_state:
    st.session_state.main_tab = "home"
elif st.session_state.main_tab in _TAB_LEGACY:
    st.session_state.main_tab = _TAB_LEGACY[st.session_state.main_tab]
if st.session_state.main_tab not in {k for k, _ in NAV_TABS}:
    st.session_state.main_tab = "home"

health = _cached_system_health()
cdm_ids = tuple(sorted(str(x) for x in cdm_df["match_id"].tolist())) if not cdm_df.empty else ()
UI_REV = _ui_cache_rev(cdm_df if not cdm_df.empty else matches)
wc_groups = _cached_wc_groups_from_df(cdm_ids, UI_REV) if cdm_ids else {}

scoped = apply_scope_filter(
    matches,
    st.session_state.scope_mode,
    competition=st.session_state.selected_competition,
    league=st.session_state.selected_league,
)
n_played_sc = int(scoped["home_score"].notna().sum()) if not scoped.empty else 0
n_future_sc = len(scoped) - n_played_sc
n_groups_sc = len({g for g in wc_groups.values() if g}) if st.session_state.scope_mode == "cdm" else 0

# ── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        f'<div class="sb-brand">'
        f'<div class="ver">CDM 2026</div>'
        f'<div class="logo">{PROJECT_NAME}</div>'
        f'<div class="tag">Filtres · données · APIs</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption("Navigation → barre en haut de page")

    _sel_id = st.session_state.get("selected_match_id")
    if _sel_id and not scoped.empty:
        _sm = scoped["match_id"].astype(str) == str(_sel_id)
        if _sm.any():
            _sr = scoped[_sm].iloc[0]
            st.markdown(
                f'<div class="sb-match-chip">⚽ {_team_label(_sr["home_team"])} vs '
                f'{_team_label(_sr["away_team"])}</div>',
                unsafe_allow_html=True,
            )

    with st.expander("Filtres & actions", expanded=st.session_state.scope_mode != "cdm"):
        scope = st.radio(
            "Scope",
            options=["cdm", "clubs", "all"],
            format_func=lambda k: SCOPE_LABELS[k],
            index=["cdm", "clubs", "all"].index(st.session_state.scope_mode),
            label_visibility="collapsed",
            key="scope_radio",
        )
        if scope != st.session_state.scope_mode:
            st.session_state.scope_mode = scope
            st.session_state.selected_competition = ""
            st.session_state.selected_league = ""
            st.rerun()
        st.session_state.scope_mode = scope
        st.markdown(
            f'<span class="sb-scope-pill">{SCOPE_LABELS[scope]}</span>',
            unsafe_allow_html=True,
        )

        if scope == "clubs":
            club_leagues = [""] + league_options_clubs
            st.session_state.selected_league = st.selectbox(
                "Ligue",
                options=club_leagues,
                index=club_leagues.index(st.session_state.selected_league)
                if st.session_state.selected_league in club_leagues else 0,
                label_visibility="collapsed",
            )
            st.session_state.selected_competition = ""
        elif scope == "all":
            comp_opts = [""] + comp_options_all
            st.session_state.selected_competition = st.selectbox(
                "Compétition",
                options=comp_opts,
                index=comp_opts.index(st.session_state.selected_competition)
                if st.session_state.selected_competition in comp_opts else 0,
                label_visibility="collapsed",
            )
            league_opts = [""] + league_options_all
            st.session_state.selected_league = st.selectbox(
                "League",
                options=league_opts,
                index=league_opts.index(st.session_state.selected_league)
                if st.session_state.selected_league in league_opts else 0,
                label_visibility="collapsed",
            )
        else:
            st.session_state.selected_competition = ""
            st.session_state.selected_league = "INT-World Cup"

        st.markdown(
            _render_sidebar_stats_html(len(scoped), n_played_sc, n_future_sc, n_groups_sc),
            unsafe_allow_html=True,
        )
        if not scoped.empty:
            st.caption(
                f"{str(scoped['match_date'].min())[:10]} → {str(scoped['match_date'].max())[:10]}"
            )
        qa1, qa2 = st.columns(2)
        with qa1:
            if st.button("⟳ Refresh", key="sb_refresh_all", use_container_width=True):
                st.cache_data.clear()
                _refresh_mid = st.session_state.get("selected_match_id")
                if _refresh_mid:
                    _run_refresh_all_bg(str(_refresh_mid), force_markets=False)
                st.rerun()
        with qa2:
            if st.button("📍 Dernier", key="sb_last_result", use_container_width=True):
                st.session_state._user_picked_match = False
                st.session_state._force_default_match = True
                st.rerun()
        if scope == "cdm" and st.button("📥 Backfill CDM", key="sb_backfill_cdm", use_container_width=True):
            start_background(
                "backfill_cdm",
                lambda: backfill_cdm_data(player_batch=800, match_details=True),
                message="Backfill CDM FBref",
            )
            st.toast("Backfill CDM lancé — voir Système → Logs")

    with st.expander("Base & APIs", expanded=False):
        st.markdown(
            f'<div class="sb-stat-grid">'
            f'<div class="sb-stat"><div class="n">{health["matches"]:,}</div><div class="l">Total DB</div></div>'
            f'<div class="sb-stat"><div class="n">{health["predictions"]:,}</div><div class="l">Prédictions</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Joueurs {health['player_logs']:,} · sync {health['last_sync']}")

        bundle_preview = st.session_state.market_bundle or {}
        api = st.session_state.get("api_status") or _infer_api_status(settings, bundle_preview)
        api_labels = {
            "oddsapi": "Odds API",
            "betclic": "Betclic",
            "winamax": "Winamax",
            "polymarket": "Polymarket",
            "openrouter": "OpenRouter",
        }
        for key, label in api_labels.items():
            stat = api.get(key, "disabled")
            dot = _api_dot_class(stat)
            st.markdown(
                f'<div class="sb-api-row"><span><span class="sb-api-dot {dot}"></span>{label}</span>'
                f'<span class="status-{stat}">{stat}</span></div>',
                unsafe_allow_html=True,
            )

        if not getattr(settings, "oddsapi_key", ""):
            st.caption("ODDSAPI_KEY → cotes FR")
        if not getattr(settings, "openrouter_api_key", ""):
            st.caption("OPENROUTER_API_KEY → scripts IA")
        if not getattr(settings, "youtube_api_key", ""):
            st.caption("YOUTUBE_API_KEY → vidéos auto")
        if not getattr(settings, "newsapi_key", ""):
            st.caption("NEWSAPI_KEY → newsfeed")

    with st.expander("Terminal session", expanded=False):
        raw_logs = list(st.session_state.sync_logs or [])
        compact = [l for l in raw_logs if ("WARN" in l or "ERROR" in l)]
        view = (compact or raw_logs)[-10:]
        st.text_area(
            "Logs (copiable)",
            value="\n".join(view) if view else "—",
            height=140,
            label_visibility="collapsed",
        )

filtered = scoped.copy()
UI_REV = _ui_cache_rev(filtered if not filtered.empty else matches)
if st.session_state.scope_mode == "cdm" and cdm_ids:
    _warm_tab_caches(UI_REV, cdm_ids, tuple(sorted(wc_groups.values())))
if filtered.empty:
    st.warning(
        f"Aucun match pour **{SCOPE_LABELS.get(st.session_state.scope_mode, 'ce périmètre')}**. "
        "Lance **FBref** ou change de périmètre dans la sidebar."
    )
    st.stop()

filtered["label"] = filtered.apply(
    lambda r: (
        f"{str(r['match_date'])[:10]}  {r['home_team']} vs {r['away_team']}"
        f"  · {_clean_venue(r.get('venue'))}"
    ),
    axis=1,
)

# Sync auto des scores manquants (tous onglets)
if st.session_state.scope_mode == "cdm" and not is_running("fbref_scores"):
    _lg_auto = str(filtered.iloc[0]["league"]) if not filtered.empty else "INT-World Cup"
    _n_missing = count_past_matches_missing_scores(_lg_auto)
    _last_sc = float(st.session_state.get("_last_score_sync_ts") or 0.0)
    if _n_missing > 0 and (time.time() - _last_sc) > 120:
        st.session_state._last_score_sync_ts = time.time()
        start_background(
            "fbref_scores",
            lambda _lg=_lg_auto: quick_fbref_sync("cdm", _lg),
            message=f"Scores FBref ({_n_missing})",
        )

if "_user_picked_match" not in st.session_state:
    st.session_state._user_picked_match = False

valid_match_ids = set(filtered["match_id"].astype(str))
if st.session_state.get("_force_default_match"):
    st.session_state._user_picked_match = False
    st.session_state._force_default_match = False

# Sélection par défaut: prochain match de la France (si disponible) — CDM uniquement.
def _next_france_match_id(_df: pd.DataFrame) -> str | None:
    try:
        df2 = _df.copy()
        df2["_ko"] = df2.apply(_row_kickoff_utc, axis=1)
        now_utc = pd.Timestamp.now(tz="UTC")
        mask_fr = (df2["home_team"].astype(str) == "France") | (df2["away_team"].astype(str) == "France")
        up = df2[mask_fr & df2["_ko"].notna() & (df2["_ko"] > now_utc)].sort_values("_ko", ascending=True)
        if not up.empty:
            return str(up.iloc[0]["match_id"])
    except Exception:
        pass
    return None

if (
    st.session_state.get("scope_mode") == "cdm"
    and not st.session_state.get("_user_picked_match")
    and st.session_state.get("selected_match_id") is None
):
    pass  # reste sur Accueil — pas d'ouverture auto Match (navigation instantanée)

selected_mid = st.session_state.get("selected_match_id")
if selected_mid is not None and str(selected_mid) not in valid_match_ids:
    selected_mid = None
    st.session_state.selected_match_id = None

row = None
match_id = None
if selected_mid is not None:
    row = filtered[filtered["match_id"] == str(selected_mid)].iloc[0]
    match_id = str(row["match_id"])

_apply_bg_sync_results()
if match_id and not st.session_state.get("market_bundle"):
    _cached_mk = load_market_bundle_from_db(match_id)
    if _cached_mk:
        st.session_state.market_bundle = _cached_mk

kickoff_display = "—"
hero_home = "—"
hero_away = "—"
if row is not None:
    kickoff_display = _format_kickoff_fr(row["match_date"], row.get("kickoff_ts"), row.get("venue"))
    hero_home = _team_label(str(row["home_team"]))
    hero_away = _team_label(str(row["away_team"]))

# Auto-refresh non bloquant: adaptatif (live/KO proche) + ensuite périodique en arrière-plan.
now_ts = time.time()
if "_auto_refresh_done" not in st.session_state:
    st.session_state._auto_refresh_done = True
    st.session_state._last_auto_refresh = 0.0

cooldown_s = 15 * 60  # défaut 15 min (FBref incremental ; cotes cache 90 min)
try:
    # si match live → refresh très fréquent ; si KO proche → fréquent ; sinon calme
    _ko = pd.to_datetime(filtered.get("kickoff_ts", pd.Series([pd.NaT] * len(filtered))), errors="coerce")
    nearest = None
    if len(_ko) > 0 and _ko.notna().any():
        nearest = (_ko - pd.Timestamp.now(tz="UTC")).dt.total_seconds().min()
    if nearest is not None and nearest <= 0 and nearest >= -2 * 3600:
        cooldown_s = 60  # live/recent: 1 min
    elif nearest is not None and 0 < nearest <= 3 * 3600:
        cooldown_s = 180  # KO proche: 3 min
except Exception:
    pass
last = float(st.session_state.get("_last_auto_refresh") or 0.0)
if (
    st.session_state.get("main_tab") == "match"
    and match_id
    and (now_ts - last) >= cooldown_s
    and not is_running("refresh_all")
):
    st.session_state._last_auto_refresh = now_ts
    _run_refresh_all_bg(match_id, force_markets=False)

# ── En-tête & navigation ─────────────────────────────────────────────────────

main_tab = st.session_state.main_tab
_render_main_nav()

scope_label = SCOPE_LABELS.get(st.session_state.scope_mode, "")
crumb = _scope_crumb_text(filtered, st.session_state.scope_mode, n_groups_sc)
sel = (
    f" · sélection : {hero_home} vs {hero_away} · {kickoff_display}"
    if row is not None
    else " · sélection : — (choisis un match)"
)
hero_html = (
    f'<div class="app-hero">'
    f"<h1>{PROJECT_NAME}</h1>"
    f'<div class="sub">Prédiction ML · cotes multi-books · analyse tactique · {scope_label}</div>'
    f'<div class="crumb">{crumb}{sel}</div>'
    f"</div>"
)
if main_tab == "home":
    st.markdown(hero_html, unsafe_allow_html=True)
    try:
        _mids_for_ticker = tuple(str(x) for x in filtered["match_id"].astype(str).head(60).tolist())
    except Exception:
        _mids_for_ticker = tuple()
    _ticker_items = _cached_ticker_items(_mids_for_ticker, UI_REV)
    if _ticker_items:
        st.markdown(render_ticker_html(_ticker_items), unsafe_allow_html=True)
else:
    st.markdown(
        f'<div class="compact-crumb"><b>{_TAB_TITLES.get(main_tab, main_tab)}</b> · '
        f'{scope_label} · {crumb}{sel}</div>',
        unsafe_allow_html=True,
    )

if "visitor_id" not in st.session_state:
    st.session_state.visitor_id = str(uuid.uuid4())

_apply_bg_sync_results()
_render_sync_status_bar()

hub_title = _scope_hub_title(st.session_state.scope_mode)

# ═══════════════════════════════════════════════════════════════════════════
# TAB — Accueil (timeline + groupes)
# ═══════════════════════════════════════════════════════════════════════════

if main_tab == "home":
    st.markdown(
        f'<div class="panel"><div class="panel-title">{hub_title}</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.scope_mode == "cdm":
        with st.expander("📖 Règles format CDM 2026", expanded=False):
            st.markdown(_wc_rules_html(), unsafe_allow_html=True)
    st.markdown(
        "<div class='hub-note'>"
        "ℹ️ Terrain neutre — horaires en <b>heure de Paris</b> (+ stade local). "
        "Clique <b>Analyser</b> pour ouvrir l'onglet Match.</div>",
        unsafe_allow_html=True,
    )
    overview = filtered.copy()
    overview["Pool"] = overview.apply(
        lambda r: wc_groups.get(str(r["home_team"]), wc_groups.get(str(r["away_team"]), "—")),
        axis=1,
    )
    if "kickoff_ts" not in overview.columns:
        overview["kickoff_ts"] = pd.NaT
    overview["_ko"] = overview.apply(_row_kickoff_utc, axis=1)
    played = overview[overview.apply(_is_finished, axis=1)]
    future_df = overview[~overview.apply(_is_finished, axis=1)].sort_values("_ko")
    league_ref = str(overview.iloc[0]["league"]) if not overview.empty else "INT-World Cup"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matchs poule", len(overview))
    m2.metric("Terminés", len(played))
    m3.metric("À venir", len(future_df))
    m4.metric("Groupes", n_groups_sc if st.session_state.scope_mode == "cdm" else "—")

    if len(played) == 0:
        st.info("Aucun score en base — le refresh arrière-plan met à jour FBref automatiquement.")

    now_paris = pd.Timestamp.now(tz=PARIS_TZ)
    today_start = now_paris.normalize().tz_convert("UTC")
    today_end = (now_paris.normalize() + pd.Timedelta(days=1)).tz_convert("UTC")
    stale_rows = future_df[future_df.apply(_match_past_kickoff, axis=1)].sort_values("_ko")
    future_df = future_df[~future_df["match_id"].isin(stale_rows["match_id"])].sort_values("_ko")
    live_rows = future_df[future_df.apply(lambda r: _match_status(r) == "live", axis=1)].sort_values("_ko")
    today_rows = future_df[
        (future_df["_ko"] >= today_start)
        & (future_df["_ko"] < today_end)
        & ~future_df.apply(lambda r: _match_status(r) == "live", axis=1)
    ].sort_values("_ko")
    next_rows = future_df[future_df["_ko"] >= today_end].sort_values("_ko")
    recent_done = played.sort_values("_ko", ascending=False).head(24)
    pending_score = stale_rows.drop_duplicates(subset=["match_id"]).sort_values("_ko", ascending=False)
    upcoming_block = pd.concat([live_rows, today_rows, next_rows]).drop_duplicates(subset=["match_id"])

    # Probas instantanées (cache Streamlit — pas de job arrière-plan + rerun)
    mids_needed = (
        set(str(x) for x in upcoming_block["match_id"].tolist())
        | set(str(x) for x in recent_done["match_id"].tolist())
        | set(str(x) for x in pending_score["match_id"].tolist())
    )
    lookup_df = overview[overview["match_id"].astype(str).isin(mids_needed)].copy()
    home_prob_lookup: dict[str, MergedPrediction] = {}
    if not lookup_df.empty:
        mids = tuple(sorted(str(x) for x in lookup_df["match_id"].tolist()))
        ver = prob_lookup_version(lookup_df)
        raw = _cached_prob_lookup(mids, ver)
        home_prob_lookup = {mid: _merged_from_ser(v) for mid, v in raw.items()}

    with st.expander(f"⏭ Prochains matchs ({len(upcoming_block)})", expanded=False):
        if upcoming_block.empty:
            st.caption("Aucun match à venir dans le périmètre.")
        else:
            if not live_rows.empty:
                st.markdown("**🔴 En cours**")
                _render_home_match_rows(live_rows, home_prob_lookup=home_prob_lookup, selected_id=match_id, key_prefix="home_live")
            if not today_rows.empty:
                st.markdown("**📅 Aujourd'hui (Paris)**")
                _render_home_match_rows(today_rows, home_prob_lookup=home_prob_lookup, selected_id=match_id, key_prefix="home_today")
            if not next_rows.empty:
                st.markdown("**📆 Prochains**")
                _render_home_match_rows(next_rows.head(14), home_prob_lookup=home_prob_lookup, selected_id=match_id, key_prefix="home_next")

    if not pending_score.empty:
        with st.expander(f"⏳ En attente du score ({len(pending_score)})", expanded=False):
            st.caption("Coup d'envoi passé — sync FBref en cours pour récupérer le score.")
            _render_home_match_rows(
                pending_score, home_prob_lookup=home_prob_lookup, selected_id=match_id, key_prefix="home_pending",
            )

    with st.expander(f"✅ Derniers résultats ({len(recent_done)})", expanded=False):
        if recent_done.empty:
            st.caption("Pas encore de résultat enregistré.")
        else:
            _render_home_match_rows(recent_done, home_prob_lookup=home_prob_lookup, selected_id=match_id, key_prefix="home_done")

    if st.session_state.scope_mode == "cdm":
        with st.expander("🗺️ Vue compétition — 12 groupes", expanded=False):
            _fragment_competition_home(
                overview, wc_groups, UI_REV, selected_id=match_id,
            )

    if st.session_state.scope_mode == "cdm":
        st.caption(
            "🏆 Simulation qualification & probabilités de titre → onglet **Tournoi**."
        )
    else:
        st.markdown('<div class="home-section"><h3>📊 Calendrier</h3></div>', unsafe_allow_html=True)
        for _, m in overview.sort_values("_ko").head(20).iterrows():
            mid = str(m["match_id"])
            if st.button(
                _fixture_button_label(m, selected=mid == match_id),
                key=f"hub_club_{mid}",
                use_container_width=True,
                type="secondary",
            ):
                _select_match(mid)

    st.markdown("</div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Analyse match
# ═══════════════════════════════════════════════════════════════════════════

elif main_tab == "match":
    if row is None or match_id is None:
        st.info("Aucun match sélectionné. Va dans **Accueil** (ou **Tournoi**) et clique **Analyser** sur un match.")
        st.stop()
    if st.session_state.get("_lazy_mid") != match_id:
        for k in list(st.session_state.keys()):
            if k.startswith("_lazy_open_") or k.startswith("_lazy_payload_"):
                del st.session_state[k]
        st.session_state._lazy_mid = match_id
    ctx = _prepare_match_context(row, match_id, wc_groups, UI_REV)
    demo = ctx["demo"]
    stakes = ctx["stakes"]
    weather_txt = ctx["weather_txt"]
    pred = ctx["pred"]
    has_stored_ml = ctx["has_stored_ml"]
    ml_probs = ctx["ml_probs"]
    bundle = ctx["bundle"]
    sharp = ctx["sharp"]
    massive = ctx["massive"]
    floor = ctx["floor"]
    has_odds = ctx["has_odds"]
    merged_current = ctx["merged_current"]
    prob_lbl = ctx["prob_lbl"]
    mins_to_ko = ctx["mins_to_ko"]
    h1_active = ctx["h1_active"]

    live_tag = '<span class="badge-live">LIVE ODDS</span> ' if has_odds else ""
    status = _match_status(row)
    finished = _is_finished(row)
    if finished:
        st.info(
            "Match terminé — bilan & stats réelles ci-dessous. "
            "Prévision pré-match archivée (section repliée)."
        )
    st.markdown(
        f"<div class='bb-header'>"
        f"<div class='bb-title'>Analyse match {live_tag}{_status_badge_html(status)}</div>"
        f"<div class='bb-meta'>{demo['competition']} · {demo['stage']} · Groupe {demo['pool']}</div>"
        f"<div class='bb-meta'><b>{_format_kickoff_fr(row['match_date'], row.get('kickoff_ts'), row.get('venue'))}</b>"
        f" · 📍 {demo['venue']}</div>"
        f"<div class='bb-meta'><span class='weather-pill'>⛅ {weather_txt}</span></div>"
        + (
            f"<div class='bb-meta' style='margin-top:0.35rem;font-size:0.75rem'>"
            f"Score final <b style='color:#fbbf24'>{_match_score_row(row)}</b> — voir bilan post-match</div>"
            if _is_finished(row)
            else ""
        )
        + f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(_render_score_hero_html(row, demo["home_team"], demo["away_team"]), unsafe_allow_html=True)

    _ref_iso = str(row["match_date"])[:10]
    _league_name = str(row["league"] or "") or None
    _comp = str(row["competition"] or "")
    _hero = _cached_match_hero(
        match_id, demo["home_team"], demo["away_team"], _ref_iso, _row_sig(row), UI_REV,
        _league_name, _comp, finished,
    )
    _mvp_h, _mvp_a = _hero["mvp_h"], _hero["mvp_a"]
    plogs = _hero["plogs"]

    _fragment_match_verdict_radar(
        demo=demo,
        row=row,
        match_id=match_id,
        merged_current=merged_current,
        prob_lbl=prob_lbl,
        finished=finished,
        ui_rev=UI_REV,
    )

    _vids = _cached_match_videos_ui(
        match_id,
        demo["home_team"],
        demo["away_team"],
        demo["competition"],
        str(row["match_date"])[:10],
        finished,
    ) or load_cached_match_videos(match_id)
    _yt_key = getattr(settings, "youtube_api_key", "")
    _yt_loading = False
    if _yt_key:
        if finished:
            _needs_yt = videos_cache_needs_refresh(_vids, finished=True, home=demo["home_team"], away=demo["away_team"])
        else:
            _needs_yt = videos_cache_needs_refresh(_vids, finished=False, home=demo["home_team"], away=demo["away_team"])
        if _needs_yt and not is_running(f"yt_{match_id}"):
            start_background(
                f"yt_{match_id}",
                lambda _mid=match_id, _h=demo["home_team"], _a=demo["away_team"], _c=demo["competition"], _d=str(row["match_date"])[:10], _fin=finished: sync_match_videos_job(_mid, _h, _a, _c, _d, finished=_fin),
                message="Vidéos YouTube",
            )
        _yt_loading = is_running(f"yt_{match_id}")
        if not _yt_loading:
            _vids = load_cached_match_videos(match_id)

    _mvp_col, _vid_col = st.columns([1, 1.35])
    with _mvp_col:
        st.markdown('<div class="panel"><div class="panel-title">⭐ Joueur clé</div>', unsafe_allow_html=True)
        if _mvp_h or _mvp_a:
            if _mvp_h:
                st.markdown(render_mvp_card_html(_mvp_h, demo["home_team"]), unsafe_allow_html=True)
            if _mvp_a:
                st.markdown(render_mvp_card_html(_mvp_a, demo["away_team"]), unsafe_allow_html=True)
        else:
            st.caption("Données joueurs insuffisantes — lance **Backfill CDM** (sidebar).")
        st.markdown("</div>", unsafe_allow_html=True)
    with _vid_col:
        _render_match_videos_ui(
            _vids,
            match_id=match_id,
            home=demo["home_team"],
            away=demo["away_team"],
            competition=demo["competition"],
            match_date=str(row["match_date"])[:10],
            finished=finished,
            loading=_yt_loading,
        )

    _detail = _cached_match_detail_bundle(match_id, UI_REV)
    _layers = _detail["layers"]
    _markets = _detail["markets"]
    _events_df = _detail["events"]
    _lineup_df = _detail["lineups"]
    _lh_slots = demo["lineup_home_slots"]
    _la_slots = demo["lineup_away_slots"]
    if _lineup_df is not None and not _lineup_df.empty:
        _lh_db = _lineup_slots_from_db(_lineup_df, demo["home_team"], demo["formation_home"])
        _la_db = _lineup_slots_from_db(_lineup_df, demo["away_team"], demo["formation_away"])
        if _lh_db:
            _lh_slots = _lh_db
        if _la_db:
            _la_slots = _la_db

    tab_pred, tab_tac, tab_eff = st.tabs(["📊 Prédiction", "⚽ Tactique", "👥 Effectifs & marchés"])

    with tab_pred:
        if finished:
            st.markdown(
                _render_postmatch_bilan_html(
                    row, demo["home_team"], demo["away_team"],
                    pred, merged_current, _events_df, plogs,
                ),
                unsafe_allow_html=True,
            )
            if _layers is not None and not _events_df.empty:
                _live_df = build_live_probability_from_match(
                    match_id, demo["home_team"], demo["away_team"],
                    _layers.lambda_home, _layers.lambda_away, _events_df,
                    final_home=int(row["home_score"]), final_away=int(row["away_score"]),
                )
                if _live_df is not None and not _live_df.empty:
                    persist_live_ticks(match_id, _live_df)
                    _chart = _live_df[["minute", "prob_home", "prob_draw", "prob_away"]].rename(columns={
                        "prob_home": str(demo["home_team"])[:14],
                        "prob_draw": "Nul",
                        "prob_away": str(demo["away_team"])[:14],
                    })
                    st.markdown(
                        render_line_chart_html(_chart, list(_chart.columns[1:]), height=200),
                        unsafe_allow_html=True,
                    )
            if not _events_df.empty:
                render_table(_events_df.rename(columns={
                    "team": "Équipe", "minute": "Min", "score": "Score",
                    "player1": "Joueur", "player2": "Associé", "event_type": "Type",
                }))
        _render_prediction_detail_ui(
            merged_current, prob_lbl,
            layers=_layers, markets=_markets, stakes=stakes, floor=floor,
            has_odds=has_odds, sharp=sharp, massive=massive,
            home=demo["home_team"], away=demo["away_team"],
            finished=finished, show_header=False, compact=True,
        )
        if sharp.get("sharp_money_alert"):
            st.markdown(
                f"<span class='badge-edge'>⚡ Sharp money — {sharp.get('strongest_move', '')}</span>",
                unsafe_allow_html=True,
            )

    with tab_tac:
        st.markdown(f"**{stakes.summary}**")
        if st.session_state.scope_mode == "cdm" and not finished:
            _lt = _cached_light_pool_view(
                tuple(sorted(str(x) for x in filtered["match_id"].tolist())),
                UI_REV, tuple(sorted(wc_groups.items())),
            )
            _group_sim = {
                tr["team"]: {"p_qualify": tr["p_qualify"], "p_win_group": tr["p_win_group"]}
                for pool_data in _lt for tr in pool_data.get("teams", [])
            }
            _impact = analyze_wc_group_match_impact(
                demo["home_team"], demo["away_team"],
                pd.Timestamp(row["match_date"]).date(),
                filtered, wc_groups, group_sim=_group_sim,
            )
            _detail = (
                str(_impact.get("pool_header_html") or "")
                + str(_impact.get("scenarios_html") or "")
            )
            if _detail:
                with st.expander("Enjeux de ce match", expanded=False):
                    st.markdown(_detail, unsafe_allow_html=True)
        if h1_active:
            st.markdown("<span class='badge-h1'>🔴 H-1 — LINEUPS LOCKED</span>", unsafe_allow_html=True)
        elif not finished:
            st.caption(f"XI projeté · T−{max(0, mins_to_ko):.0f} min")
        _pitch_html = (
            _render_pitch_html(demo["home_team"], demo["formation_home"], _lh_slots)
            + "<hr class='pitch-divider'/>"
            + _render_pitch_html(demo["away_team"], demo["formation_away"], _la_slots)
            + (f"<div class='pitch-score'>Score {_match_score_row(row)}</div>" if finished
               else f"<div class='pitch-score'>Proj {demo.get('predicted_scoreline', '—')}</div>")
        )
        st.markdown(f"<div class='pitch-wrap'>{_pitch_html}</div>", unsafe_allow_html=True)
        if not finished:
            shap_data = read_prediction_shap(match_id)
            pos = shap_data.get("positive", [])[:3]
            neg = shap_data.get("negative", [])[:3]
            if not pos and not neg:
                pos, neg = _heuristic_shap_drivers(_layers, demo["home_team"], demo["away_team"])
            script_key = f"script_{match_id}"
            if script_key not in st.session_state:
                st.session_state[script_key] = explain_match({
                    "home_team": demo["home_team"], "away_team": demo["away_team"],
                    "prob_home": ml_probs["H"], "weather": weather_txt,
                    "stakes_summary": stakes.summary, "rest_differential": "+2j",
                    "referee_factor": "pen rate ~0.15", "shap_positive": pos, "sharp_money": sharp,
                })
            script = st.session_state[script_key]
            st.markdown(
                f"<div class='script-box' style='font-size:0.8rem'>"
                f"<b>Tactique</b> — {script.tactical_summary}</div>",
                unsafe_allow_html=True,
            )
            c_sh1, c_sh2 = st.columns(2)
            with c_sh1:
                render_shap_bars(pos, color="#22c55e", title="Drivers +")
            with c_sh2:
                render_shap_bars(neg, color="#ef4444", title="Drivers −")

    with tab_eff:
        render_info_chips([
            ("Groupe", demo["pool"]), ("Phase", demo["stage"]),
            ("Score", _match_score_row(row) if finished else "À jouer"),
            ("Forme H", demo["form_home"].get("form_str") or "—"),
            ("Forme A", demo["form_away"].get("form_str") or "—"),
        ])
        doss_l, doss_r = st.columns(2)
        with doss_l:
            st.markdown(_render_team_dossier_html(
                demo["home_team"], demo["formation_home"], demo["form_home"], demo["next_home"],
            ), unsafe_allow_html=True)
        with doss_r:
            st.markdown(_render_team_dossier_html(
                demo["away_team"], demo["formation_away"], demo["form_away"], demo["next_away"],
            ), unsafe_allow_html=True)
        sq_l, sq_r = st.columns(2)
        with sq_l:
            st.markdown(f"**{_team_label(demo['home_team'])}**", unsafe_allow_html=True)
            _render_squad_table(demo["squad_home"], demo["home_team"])
        with sq_r:
            st.markdown(f"**{_team_label(demo['away_team'])}**", unsafe_allow_html=True)
            _render_squad_table(demo["squad_away"], demo["away_team"])
        if not finished:
            ref_iso = str(row["match_date"])[:10]
            league_name = str(row["league"] or "") or None
            comp = str(row["competition"] or "")
            p1 = _cached_play_probs(demo["home_team"], comp, league_name, ref_iso, UI_REV)
            p2 = _cached_play_probs(demo["away_team"], comp, league_name, ref_iso, UI_REV)
            pt1, pt2 = st.columns(2)
            with pt1:
                if not p1.empty:
                    render_table(p1.head(10).rename(columns={
                        "Min attendues": "Min att.", "p_start": "P(tit.)", "p_play": "P(jouer)",
                    }), pct_cols=("P(tit.)", "P(jouer)"))
            with pt2:
                if not p2.empty:
                    render_table(p2.head(10).rename(columns={
                        "Min attendues": "Min att.", "p_start": "P(tit.)", "p_play": "P(jouer)",
                    }), pct_cols=("P(tit.)", "P(jouer)"))
        if plogs is not None and not plogs.empty:
            pl_sorted = plogs.sort_values(["goals", "xg", "minutes"], ascending=False)
            agg = pl_sorted.groupby("team", as_index=False)[["minutes", "goals", "xg", "xa"]].sum(numeric_only=True)
            render_table(agg.rename(columns={
                "team": "Équipe", "minutes": "Min", "goals": "Buts", "xg": "xG", "xa": "xA",
            }))
        alerts = []
        if sharp.get("sharp_money_alert"):
            alerts.append(f"⚡ SHARP — {sharp.get('strongest_move', '')}")
        for e in massive:
            alerts.append(f"Edge {e['outcome']}: {e['stack']:.0%} vs {e['consensus']:.0%}")
        if alerts:
            for a in alerts:
                st.markdown(f"<span class='badge-edge'>{a}</span>", unsafe_allow_html=True)
        if bundle.get("warnings"):
            st.warning(" · ".join(f"{k}: {v}" for k, v in bundle["warnings"].items()))

elif main_tab == "tournament":
    if st.session_state.scope_mode != "cdm":
        st.info("L'arbre tournoi est disponible en périmètre **Coupe du Monde** (sidebar).")
    else:
        st.markdown(
            f'<div class="panel"><div class="panel-title">Tournoi · qualification & probabilités</div>',
            unsafe_allow_html=True,
        )
        overview = filtered.copy()
        overview["Pool"] = overview.apply(
            lambda r: wc_groups.get(str(r["home_team"]), wc_groups.get(str(r["away_team"]), "—")),
            axis=1,
        )
        highlights = _cached_tournament_highlights(UI_REV)

        m1, m2, m3, m4 = st.columns(4)
        played_t = overview[overview.apply(_is_finished, axis=1)]
        future_t = overview[~overview.apply(_is_finished, axis=1)]
        m1.metric("Matchs poule", len(overview))
        m2.metric("Terminés", len(played_t))
        m3.metric("À venir", len(future_t))
        m4.metric("Groupes", n_groups_sc)

        with st.expander("⚽ Top buteurs & écarts", expanded=False):
            sc = highlights["top_scorers"]
            if not sc.empty:
                render_table(sc.rename(columns={
                    "player_name": "Joueur", "team": "Équipe", "goals": "Buts",
                    "minutes": "Min", "xg": "xG",
                }))
            else:
                st.caption("Classement buteurs en cours de chargement.")
            bw = highlights["biggest_wins"]
            if not bw.empty:
                view = bw.copy()
                view["match_date"] = view["match_date"].astype(str).str[:10]
                view["score"] = (
                    view["home_score"].astype(int).astype(str) + "-"
                    + view["away_score"].astype(int).astype(str)
                )
                render_table(view[[
                    "match_date", "home_team", "away_team", "score", "margin", "total_goals",
                ]].rename(columns={
                    "match_date": "Date", "home_team": "Équipe A", "away_team": "Équipe B",
                    "score": "Score", "margin": "Écart", "total_goals": "Buts tot.",
                }))

        _mids = tuple(sorted(str(x) for x in overview["match_id"].tolist()))
        _pack = _cached_tournament_data(_mids, UI_REV, tuple(sorted(wc_groups.values())))
        pool_tree = _pack["tree"]
        prob_lookup = {mid: _merged_from_ser(v) for mid, v in _pack["probs"].items()}
        champ_probs = _cached_champ_probs(
            _pack["qual"], _pack["strength"], UI_REV, int(_pack.get("sim_seed", 0)),
        )

        with st.expander("🏆 Phase finale — bracket & futurs adversaires", expanded=False):
            _hl_teams = tuple(
                t for t in (
                    str(row["home_team"]) if row is not None else "",
                    str(row["away_team"]) if row is not None else "",
                ) if t
            ) if row is not None else ()
            _bracket = _cached_bracket_state(
                _mids, UI_REV, _pack["strength"], int(_pack.get("sim_seed", 0)),
            )
            _t_r32, _t_r16, _t_qf, _t_sf, _t_fin = st.tabs(
                ["1/16 de finale", "1/8", "1/4", "1/2", "Finale"],
            )
            with _t_r32:
                st.markdown(
                    render_pro_bracket(
                        _bracket,
                        wc_groups=wc_groups,
                        highlight_teams=_hl_teams,
                        round_key="R32",
                    ),
                    unsafe_allow_html=True,
                )
            with _t_r16:
                st.caption(
                    "Les tours suivants se débloquent quand les slots R32 sont verrouillés "
                    f"(probabilité slot ≥ {int(_bracket.get('qual_threshold', 0.05) * 100)} %)."
                )
                st.markdown(
                    render_cdm_pools_path_html(pool_tree, highlight_teams=_hl_teams),
                    unsafe_allow_html=True,
                )
            for _tab_later in (_t_qf, _t_sf, _t_fin):
                with _tab_later:
                    st.caption("Simulation knockout complète — prochaine itération du moteur MC.")
            st.caption(
                f"Diagnostic : Σ qualif = {_bracket.get('diagnostics', {}).get('expected_qualifiers_sum', '—')} "
                f"· seed MC {int(_pack.get('sim_seed', 0))}"
            )

        _render_tournament_enjeux_ui(pool_tree, overview, wc_groups, prob_lookup)

        with st.expander("🏆 Probabilités de titre", expanded=False):
            st.caption(
                "Classement stable entre deux rechargements — recalcul uniquement quand un score réel "
                f"change (seed {int(_pack.get('sim_seed', 0))})."
            )
            qual_map = dict(_pack["qual"])
            champ_sorted = sorted(champ_probs.items(), key=lambda x: -x[1])
            rows_html = "".join(
                f'<div class="tree-champ-row">'
                f'<span>{i}. {_team_label(t)}</span>'
                f'<span class="pct">Titre {p:.2%} · Qualif {qual_map.get(t, 0):.0%}</span></div>'
                for i, (t, p) in enumerate(champ_sorted[:24], start=1)
            )
            st.markdown(f'<div class="pool-card">{rows_html}</div>', unsafe_allow_html=True)

        st.caption("Tous les groupes sont repliés par défaut — ouvre celui qui t'intéresse.")

        for pool_data in pool_tree:
            pool = pool_data["pool"]
            with st.expander(
                f"Groupe {pool} · {pool_data['n_played']}/{pool_data['n_total']} terminés",
                expanded=False,
            ):
                stand_html = "".join(
                    f'<div class="team-row"><span>{_team_label(tr["team"])}</span>'
                    f'<span class="pts">{tr["points"]} pts · Qual {tr["p_qualify"]:.0%} · '
                    f'1er {tr["p_win_group"]:.0%}</span></div>'
                    for tr in pool_data["teams"]
                )
                st.markdown(
                    f'<div class="pool-card"><div class="pool-head">CLASSEMENT & CHANCES</div>{stand_html}</div>',
                    unsafe_allow_html=True,
                )
                fix_rows = []
                for fx in pool_data["fixtures"]:
                    mp = prob_lookup.get(fx["match_id"])
                    if mp:
                        ab_h, ab_a = _team_abbr(fx["home"]), _team_abbr(fx["away"])
                        prob_txt = (
                            f"{ab_h} {mp.prob_home:.0%} · N {mp.prob_draw:.0%} · "
                            f"{ab_a} {mp.prob_away:.0%}"
                        )
                        conf = f"({len(mp.pollux_layers)} mod)"
                    else:
                        prob_txt = "—"
                        conf = ""
                    sc = fx["score"] if fx["finished"] else "—"
                    css = "done" if fx["finished"] else ""
                    fix_rows.append(
                        f'<div class="tree-fix {css}">'
                        f'<div class="dt">{fx["date"]}</div>'
                        f'<div>{_team_label(fx["home"])}</div>'
                        f'<div class="sc" style="text-align:center;font-weight:700;color:#fbbf24">{sc}</div>'
                        f'<div>{_team_label(fx["away"])}</div>'
                        f'<div class="prob">{prob_txt} {conf}</div></div>'
                    )
                st.markdown("".join(fix_rows), unsafe_allow_html=True)
                for fx in pool_data["fixtures"]:
                    if fx["finished"]:
                        continue
                    mid_fx = fx["match_id"]
                    if st.button(
                        f"Analyser · {fx['home']} vs {fx['away']}",
                        key=f"tree_go_{mid_fx}",
                        use_container_width=True,
                    ):
                        _select_match(mid_fx)
                        st.session_state.main_tab = "match"
                        st.rerun()
        _teams_news = sorted(
            set(overview["home_team"].astype(str)) | set(overview["away_team"].astype(str))
        )
        _news_scope = f"cdm_{overview.iloc[0]['league'] if not overview.empty else 'INT-World Cup'}"
        if not load_cached_news(_news_scope, limit=3) and not is_running(f"news_{_news_scope}"):
            start_background(
                f"news_{_news_scope}",
                lambda: sync_newsfeed_job(_news_scope, _teams_news[:14]),
                message="Newsfeed CDM",
            )
        with st.expander("📡 Newsfeed CDM", expanded=False):
            nf_c1, nf_c2 = st.columns(2)
            with nf_c1:
                _nf_team = st.selectbox(
                    "Filtrer par équipe",
                    ["Toutes"] + _teams_news,
                    key="news_team_filter",
                )
            with nf_c2:
                _nf_player = st.text_input("Filtrer par joueur", key="news_player_filter")
            st.markdown(
                render_newsfeed_filtered_html(
                    load_cached_news(_news_scope, limit=40),
                    team=_nf_team,
                    player=_nf_player,
                ),
                unsafe_allow_html=True,
            )
            if is_running(f"news_{_news_scope}"):
                st.caption("⏳ Actualisation RSS en arrière-plan…")
        st.markdown("</div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB — Système (calibration, données, logs)
# ═══════════════════════════════════════════════════════════════════════════

elif main_tab == "system":
    st.markdown(
        '<div class="panel"><div class="panel-title">Système PolluxBot</div>',
        unsafe_allow_html=True,
    )
    sh1, sh2, sh3, sh4 = st.columns(4)
    sh1.metric("Matchs DB", f"{health['matches']:,}")
    sh2.metric("Prédictions", f"{health['predictions']:,}")
    sh3.metric("Logs joueurs", f"{health['player_logs']:,}")
    sh4.metric("Dernier sync", str(health.get("last_sync", "—"))[:16])

    pred = load_stored_prediction(match_id) if match_id else None
    bundle = (
        st.session_state.market_bundle
        or (load_market_bundle_from_db(match_id) if match_id else None)
        or {}
    )
    sub_cal, sub_data, sub_logs = st.tabs(["Calibration", "Données", "Logs"])

    with sub_cal:
        st.caption(
            "Méthodologie détaillée (Elo, Poisson λ, fusion) → onglet **Match**, "
            "section *Prédiction & méthodologie*."
        )

        with st.expander("📊 Benchmark vs baselines naïves", expanded=True):
            _bench = _cached_baseline_benchmarks(150)
            if not _bench.empty:
                st.caption("Même échantillon de matchs joués — honnêteté du backtest.")
                _bench_disp = _bench.set_index("model")["brier"]
                st.markdown(
                    render_bar_chart_html(_bench_disp, highlight="PolluxBot"),
                    unsafe_allow_html=True,
                )
                render_table(
                    _bench.rename(columns={
                        "model": "Modèle", "accuracy": "Accuracy", "brier": "Brier",
                        "log_loss": "Log-loss", "rps": "RPS", "n": "N",
                    }),
                    pct_cols=("Accuracy",),
                )
            else:
                st.caption("Pas assez de matchs joués pour le benchmark.")

        _finished = filtered[filtered.apply(_is_finished, axis=1)].sort_values("match_date", ascending=False)
        if not _finished.empty:
            with st.expander("⏳ Rejouer en aveugle (anti-leakage)", expanded=False):
                _bl_labels = _finished.apply(
                    lambda r: f"{str(r['match_date'])[:10]} {r['home_team']} vs {r['away_team']}",
                    axis=1,
                ).tolist()
                _bl_ids = _finished["match_id"].astype(str).tolist()
                _bl_pick = st.selectbox("Match passé", _bl_labels, key="blind_match_pick")
                _bl_mid = _bl_ids[_bl_labels.index(_bl_pick)]
                _bl_row = _finished[_finished["match_id"].astype(str) == _bl_mid].iloc[0]
                _bl = predict_at_kickoff(_bl_mid)
                if _bl:
                    _actual = "H" if _bl_row["home_score"] > _bl_row["away_score"] else (
                        "A" if _bl_row["home_score"] < _bl_row["away_score"] else "D"
                    )
                    st.markdown(
                        render_blind_replay_html(
                            _bl["kickoff"],
                            _bl.get("today"),
                            _actual,
                            f"{int(_bl_row['home_score'])}-{int(_bl_row['away_score'])}",
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Features figées au { _bl['as_of_date'] } — aucune info post-KO.")

        with st.expander("🏆 Track Record — vitrine modèle (README live)", expanded=False):
            st.markdown(
                _render_stat_lineage_html(
                    "Comment lire le track record",
                    [
                        ("Sources", "Prédictions DuckDB + scores FBref + cotes OddsAPI archivées."),
                        ("Métrique", "Brier score par match — plus bas = meilleure calibration."),
                        ("Edge", "Écart max modèle vs consensus opening (si cotes en base)."),
                        ("Logs", "Onglet Logs · sync_logs · post-mortem OpenRouter."),
                    ],
                ),
                unsafe_allow_html=True,
            )
            _worst = _cached_track_record_worst(DB_REV, 5)
            _all = get_track_record(50, best=False)
            tc1, tc2 = st.columns(2)
            with tc1:
                st.markdown("**Meilleurs calls**")
                for i, (_, tr) in enumerate(_cached_track_record_best(DB_REV, 5).iterrows(), 1):
                    tr = tr.copy()
                    tr["edge_pct"] = get_market_edge_at_prediction(str(tr.get("match_id", "")))
                    st.markdown(render_track_record_trophy_html(tr, i), unsafe_allow_html=True)
            with tc2:
                st.markdown("**Pires calls**")
                for i, (_, tr) in enumerate(_worst.iterrows(), 1):
                    st.markdown(render_track_record_trophy_html(tr, i), unsafe_allow_html=True)
            if not _all.empty:
                st.markdown("**Historique complet (échantillon)**")
                _disp = _all[["match_date", "match_label", "score_label", "predicted_outcome", "actual", "brier_score", "hit"]].head(30)
                render_table(_disp.rename(columns={
                    "match_date": "Date", "match_label": "Match", "score_label": "Score",
                    "predicted_outcome": "Pred", "actual": "Réel", "brier_score": "Brier", "hit": "Hit",
                }))

        with st.expander("📈 Calibration — Coupe du Monde", expanded=True):
            store = DataStore()
            with store.connection() as con:
                mdf = con.execute("SELECT * FROM matches WHERE home_score IS NOT NULL LIMIT 500").df()
            if not mdf.empty:
                backfill_prediction_outcomes(mdf)

            hist = _cached_prediction_history_cal(200)
            if hist.empty:
                st.info("Entraîne le modèle (`run.ps1 phase2`) pour remplir les prédictions historiques.")
            else:
                scored = hist[hist["home_score"].notna()].copy()
                if not scored.empty:
                    scored["actual"] = scored.apply(
                        lambda r: "H" if r["home_score"] > r["away_score"]
                        else ("A" if r["home_score"] < r["away_score"] else "D"),
                        axis=1,
                    )
                    scored["hit"] = scored["actual"] == scored["predicted_outcome"]
                    y_true = [OUTCOME_IDX.get(str(a), 1) for a in scored["actual"]]
                    y_proba = scored[["prob_home", "prob_draw", "prob_away"]].values
                    try:
                        ll = log_loss(y_true, y_proba, labels=[0, 1, 2])
                    except Exception:
                        ll = float("nan")
                    brier_mean = scored["brier_score"].dropna().mean() if scored["brier_score"].notna().any() else float("nan")

                    render_metric_row(
                        ("Accuracy", "Brier", "Log Loss"),
                        (f"{scored['hit'].mean():.1%}", f"{brier_mean:.3f}" if pd.notna(brier_mean) else "—", f"{ll:.3f}" if pd.notna(ll) else "—"),
                    )

                    display_hist = scored[[
                        "match_date", "home_team", "away_team", "home_score", "away_score",
                        "predicted_outcome", "actual", "prob_home", "prob_draw", "prob_away", "brier_score", "hit",
                    ]].head(25).copy()
                    display_hist["Score"] = display_hist.apply(
                        lambda r: f"{int(r['home_score'])}-{int(r['away_score'])}", axis=1,
                    )
                    display_hist = display_hist.rename(columns={
                        "match_date": "Date", "home_team": "Équipe 1", "away_team": "Équipe 2",
                        "predicted_outcome": "Pred", "actual": "Réel",
                        "prob_home": "P(eq1)", "prob_draw": "P(nul)", "prob_away": "P(eq2)",
                        "brier_score": "Brier", "hit": "Hit",
                    })[["Date", "Équipe 1", "Équipe 2", "Score", "Pred", "Réel", "P(eq1)", "P(nul)", "P(eq2)", "Brier", "Hit"]]
                    display_hist["Pred"] = display_hist.apply(
                        lambda r: _outcome_to_team(r["Pred"], r["Équipe 1"], r["Équipe 2"]),
                        axis=1,
                    )
                    display_hist["Réel"] = display_hist.apply(
                        lambda r: _outcome_to_team(r["Réel"], r["Équipe 1"], r["Équipe 2"]),
                        axis=1,
                    )
                    display_hist["Brier"] = display_hist["Brier"].apply(
                        lambda x: f"{float(x):.3f}" if pd.notna(x) else "—",
                    )
                    display_hist["Hit"] = display_hist["Hit"].map({True: "✓", False: "✗"})
                    render_table(display_hist, pct_cols=("P(eq1)", "P(nul)", "P(eq2)"))

                    outliers = scored[scored["brier_score"].fillna(0) > 0.20].head(8)
                    if not outliers.empty:
                        st.markdown('<div class="panel-title" style="margin-top:1rem">Post-Mortem — High Brier (>0.20)</div>', unsafe_allow_html=True)
                        for _, row in outliers.iterrows():
                            review = post_mortem_review(
                                str(row["match_id"]),
                                {"outcome": row["predicted_outcome"]},
                                {"outcome": row["actual"], "score": f"{int(row['home_score'])}-{int(row['away_score'])}"},
                                {"brier": float(row["brier_score"] or 0)},
                            )
                            diag = fetch_agent_diagnosis(str(row["match_id"])) or review.diagnosis
                            st.markdown(
                                f"<div class='script-box' style='margin-bottom:0.5rem'>"
                                f"<b>{row.get('home_team', '?')} vs {row.get('away_team', '?')}</b> "
                                f"— Brier {row.get('brier_score', 0):.3f}<br>{diag}</div>",
                                unsafe_allow_html=True,
                            )
                else:
                    pending = hist[["match_id", "home_team", "away_team", "prob_home", "prob_draw", "prob_away", "predicted_outcome"]].head(20).copy()
                    pending["Match"] = pending.apply(
                        lambda r: f"{r.get('home_team', '?')} vs {r.get('away_team', '?')}", axis=1,
                    )
                    pending["Pred"] = pending.apply(
                        lambda r: _outcome_to_team(r["predicted_outcome"], r["home_team"], r["away_team"]),
                        axis=1,
                    )
                    pending = pending.rename(columns={
                        "prob_home": "P(éq.1)", "prob_draw": "P(nul)",
                        "prob_away": "P(éq.2)",
                    })[["Match", "P(éq.1)", "P(nul)", "P(éq.2)", "Pred"]]
                    render_table(pending, pct_cols=("P(éq.1)", "P(nul)", "P(éq.2)"))
                    st.caption("Scores manquants — calibration complète après résultats en base.")

    with sub_data:
        if st.session_state.scope_mode == "cdm":
            cov = get_data_coverage("INT-World Cup")
            with st.expander("📊 Couverture données CDM (audit)", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Matchs joués", cov["matches_played"])
                c2.metric("Avec logs joueurs", cov["matches_with_player_logs"])
                c3.metric("Couverture", f"{cov['player_log_coverage_pct']:.0f}%")
                c4.metric("À compléter", cov["matches_needing_player_logs"])
                c5, c6, c7, c8 = st.columns(4)
                c5.metric("Events FBref", cov["matches_with_events"])
                c6.metric("Compos", cov["matches_with_lineups"])
                c7.metric("fbref_game_id", cov["matches_with_fbref_gid"])
                c8.metric("Cotes archivées", cov["matches_with_odds_snapshots"])
                if cov["corrupt_player_rows"]:
                    st.warning(f"{cov['corrupt_player_rows']} lignes joueurs corrompues — relance purge/backfill.")
                if cov["matches_needing_player_logs"] > 0:
                    st.caption(
                        "Complète via sidebar **📥 Charger données CDM** ou "
                        "`python scripts/load_cdm_data.py --players 1200 --all-matches` (Streamlit fermé)."
                    )

        st.markdown('<div class="panel-title" style="margin-top:0.5rem">Match sélectionné — toutes les colonnes</div>', unsafe_allow_html=True)
        if not match_id:
            st.info("Aucun match sélectionné — choisis un match dans **Accueil** ou **Tournoi**.")
        else:
            feat = get_match_features(match_id)
            if feat is not None:
                feat_df = pd.DataFrame([feat.dropna(how="all")])
                render_table(feat_df)
            else:
                st.caption("Aucune feature trouvée pour ce match.")

            st.markdown('<div class="panel-title" style="margin-top:1rem">Prédiction ML</div>', unsafe_allow_html=True)
            if pred:
                pred_row = pd.DataFrame([{
                    "match_id": match_id,
                    "prob_home": pred.prob_home,
                    "prob_draw": pred.prob_draw,
                    "prob_away": pred.prob_away,
                    "lambda_home": pred.lambda_home,
                    "lambda_away": pred.lambda_away,
                    "predicted_outcome": pred.predicted_outcome,
                    "model_version": getattr(pred, "model_version", "—"),
                }])
                render_table(pred_row, pct_cols=("prob_home", "prob_draw", "prob_away"))
            else:
                st.caption("Pas de prédiction.")

            st.markdown('<div class="panel-title" style="margin-top:1rem">Cotes & consensus</div>', unsafe_allow_html=True)
            if bundle.get("1x2"):
                odds_rows = []
                for book, probs in bundle["1x2"].items():
                    odds_rows.append({"bookmaker": book, **probs})
                render_table(pd.DataFrame(odds_rows), pct_cols=("home", "draw", "away"))
            else:
                st.caption("Pas de cotes en cache pour ce match — le refresh arrière-plan tente OddsAPI/Polymarket.")

            store = DataStore()
            with store.connection() as con:
                n_players = int(con.execute(
                    "SELECT COUNT(*) FROM player_match_logs WHERE match_id = ?", [match_id],
                ).fetchone()[0])
                wx_row = con.execute(
                    "SELECT * FROM weather_snapshots WHERE match_id = ? ORDER BY captured_at DESC LIMIT 3",
                    [match_id],
                ).df()
            st.markdown('<div class="panel-title" style="margin-top:1rem">Joueur logs & météo</div>', unsafe_allow_html=True)
            st.caption(f"{n_players} lignes player_match_logs pour ce match")
            if not wx_row.empty:
                render_table(wx_row)
            else:
                st.caption("Pas de snapshot météo.")
        st.markdown("</div>", unsafe_allow_html=True)

    with sub_logs:
        st.markdown('<div class="panel"><div class="panel-title">Logs applicatifs</div>', unsafe_allow_html=True)

        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            log_source = st.radio("Source", ["DuckDB (persistant)", "Session UI"], horizontal=True)
        with col_f2:
            log_level = st.selectbox("Niveau", ["Tous", "INFO", "WARN", "ERROR"])
        with col_f3:
            log_filter = st.selectbox("Filtre texte", ["Tous", "OddsAPI", "FBref", "OpenRouter", "Markets", "Player"])

        if match_id and st.button("🔍 Lancer diagnostic marchés (match courant)", key="logs_diag_odds"):
            st.session_state.odds_diag = diagnose_odds_pipeline(match_id)
        elif not match_id:
            st.caption("Sélectionne un match pour le diagnostic marchés.")

        if log_source.startswith("DuckDB"):
            db_logs = read_sync_logs(120)
            if not db_logs.empty:
                if log_level != "Tous":
                    db_logs = db_logs[db_logs["level"] == log_level]
                if log_filter != "Tous":
                    needle = {
                        "OddsAPI": "OddsAPI",
                        "FBref": "FBref",
                        "OpenRouter": "OpenRouter",
                        "Markets": "Sync Markets",
                        "Player": "player",
                    }.get(log_filter, log_filter)
                    db_logs = db_logs[
                        db_logs["message"].astype(str).str.contains(needle, case=False, na=False)
                        | db_logs["context_json"].astype(str).str.contains(needle, case=False, na=False)
                    ]
                display_logs = _format_logs_export_df(db_logs)
                st.caption(
                    f"{len(display_logs)} entrées (max 120) · messages tronqués pour lisibilité"
                )
                render_table(display_logs.head(50))
                csv_bytes = display_logs.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "⬇️ Exporter logs (CSV)",
                    data=csv_bytes,
                    file_name=f"polluxbot_logs_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    key="dl_logs_csv",
                )
                with st.expander("📋 Copier bloc texte (dev)", expanded=False):
                    lines = []
                    for r in display_logs.head(120).itertuples(index=False):
                        lines.append(
                            f"[{r.Timestamp}] {r.Level} [{r.Source}] {r.Message}"
                            + (f" | ctx={r.Contexte}" if r.Contexte else "")
                        )
                    st.code("\n".join(lines), language="text")
            else:
                st.info("Aucun log en base — lance Sync FBref ou Sync Markets.")
        else:
            ui_logs = st.session_state.sync_logs
            if log_level != "Tous":
                ui_logs = [ln for ln in ui_logs if f"[{log_level}]" in ln]
            if ui_logs:
                st.text_area(
                    "Logs session (copiable)",
                    value="\n".join(ui_logs[-250:]),
                    height=320,
                    label_visibility="collapsed",
                )
                st.download_button(
                    "⬇️ Exporter session (txt)",
                    data="\n".join(ui_logs).encode("utf-8"),
                    file_name="polluxbot_session_logs.txt",
                    mime="text/plain",
                    key="dl_session_logs",
                )
            else:
                st.info("Session vide — les actions de sync apparaîtront ici.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

st.caption(f"{PROJECT_NAME} v2.1 · DuckDB {settings.duckdb_path.name} · pyarrow-free UI")
