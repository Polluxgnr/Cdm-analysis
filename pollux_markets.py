"""PolluxBot CDM — marchés live, de-vig, Asian Handicap, Dropping Odds."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from pollux_config import ODDS_SOURCES, get_settings
from pollux_data import DataStore, sync_log

OUTCOME_KEYS = ("home", "draw", "away")
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PolluxBotCDM/2.1",
    "Accept": "application/json",
}

# The Odds API book keys → labels UI
ODDSAPI_BOOK_ALIASES: dict[str, str] = {
    "betclic": "betclic",
    "betclic_fr": "betclic",
    "winamax": "winamax",
    "winamax_fr": "winamax",
    "winamax_de": "winamax",
}


# ---------------------------------------------------------------------------
# De-vigging
# ---------------------------------------------------------------------------


def devig_multiplicative(odds: tuple[float, float, float]) -> tuple[float, float, float]:
    raw = np.array([1.0 / max(o, 1.01) for o in odds])
    fair = raw / raw.sum()
    return float(fair[0]), float(fair[1]), float(fair[2])


def devig_shin(odds: tuple[float, float, float], pi_init: float = 0.03) -> tuple[float, float, float]:
    q = np.array([1.0 / max(o, 1.01) for o in odds])
    q_sum = q.sum()

    def objective(pi: float) -> float:
        if pi >= 1.0:
            return 1e9
        p = (np.sqrt(pi**2 + 4 * (1 - pi) * (q**2) / q_sum) - pi) / (2 * (1 - pi))
        return float((p.sum() - 1.0) ** 2)

    res = minimize_scalar(objective, bounds=(0.0, 0.99), method="bounded")
    pi = float(res.x)
    p = (np.sqrt(pi**2 + 4 * (1 - pi) * (q**2) / q_sum) - pi) / (2 * (1 - pi))
    p = p / p.sum()
    return float(p[0]), float(p[1]), float(p[2])


def devig_player_market(player_odds: dict[str, float], method: str = "shin") -> dict[str, float]:
    if not player_odds:
        return {}
    names = list(player_odds.keys())
    odds_tuple = tuple(max(player_odds[n], 1.01) for n in names)
    if method == "shin" and len(names) >= 3:
        fair = devig_shin(odds_tuple[:3] + (odds_tuple[0],))[:3]
        raw = np.array([1.0 / max(player_odds[n], 1.01) for n in names])
        if len(names) > 3:
            tail = raw[3:] / raw[3:].sum() * max(0.0, 1.0 - sum(fair))
            probs = list(fair) + tail.tolist()
        else:
            probs = list(devig_shin(odds_tuple) if len(names) == 3 else devig_multiplicative(odds_tuple))
    else:
        raw = np.array([1.0 / max(player_odds[n], 1.01) for n in names])
        probs = (raw / raw.sum()).tolist()
    return {names[i]: float(probs[i]) for i in range(len(names))}


def devig_1x2(odds: tuple[float, float, float], method: str | None = None) -> dict[str, float]:
    m = method or ODDS_SOURCES.get("devig_1x2", "multiplicative")
    if m == "shin":
        p = devig_shin(odds)
    else:
        p = devig_multiplicative(odds)
    return {"home": p[0], "draw": p[1], "away": p[2]}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _resolve_external_id(match_id: str, provider: str) -> str:
    return match_id


def _provider_headers(provider: str) -> dict[str, str]:
    cfg = ODDS_SOURCES["providers"].get(provider, {})
    headers = dict(DEFAULT_HEADERS)
    headers.update(cfg.get("headers") or {})
    return headers


def _normalize_book_label(bkey: str, btitle: str = "") -> str | None:
    """Map OddsAPI bookmaker key/title → betclic | winamax."""
    raw = f"{bkey} {btitle}".lower()
    if "betclic" in raw:
        return "betclic"
    if "winamax" in raw:
        return "winamax"
    return ODDSAPI_BOOK_ALIASES.get(bkey.lower())


def _load_match_row(match_id: str) -> pd.Series | None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        m = con.execute(
            """
            SELECT match_id, match_date, home_team, away_team, competition, league
            FROM matches WHERE match_id = ? LIMIT 1
            """,
            [match_id],
        ).df()
    return None if m.empty else m.iloc[0]


def _fetch_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
) -> Any | None:
    try:
        with httpx.Client(timeout=20.0, headers=headers or DEFAULT_HEADERS, follow_redirects=True) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:
        status = None
        try:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        except Exception:
            status = None
        suffix = f" (status={status})" if status else ""
        sync_log("WARN", f"Market fetch failed {url}{suffix}: {exc}")
        return None


def _fetch_oddsapi_json(url: str, *, params: dict[str, Any]) -> tuple[Any | None, dict[str, str]]:
    """GET OddsAPI + log quota headers into sync_logs."""
    meta: dict[str, str] = {}
    try:
        with httpx.Client(timeout=25.0, headers=DEFAULT_HEADERS, follow_redirects=True) as client:
            resp = client.get(url, params=params)
            for hdr in ("x-requests-remaining", "x-requests-used", "x-requests-last"):
                if hdr in resp.headers:
                    meta[hdr.replace("x-requests-", "")] = str(resp.headers[hdr])
            if meta:
                sync_log(
                    "INFO",
                    f"OddsAPI quota — restant {meta.get('remaining', '?')} · utilisé {meta.get('used', '?')}",
                    meta,
                )
            resp.raise_for_status()
            return resp.json(), meta
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        suffix = f" (status={status})" if status else ""
        sync_log("WARN", f"OddsAPI request failed{suffix}: {exc}", meta or None)
        return None, meta


def _parse_json_field(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return []
    return []


def _odds_from_probs(probs: dict[str, float]) -> tuple[float, float, float]:
    return (
        1.0 / max(probs["home"], 0.02),
        1.0 / max(probs["draw"], 0.02),
        1.0 / max(probs["away"], 0.02),
    )


_TEAM_CANONICAL: dict[str, str] = {
    "turkiye": "turkey",
    "turkey": "turkey",
    "unitedstates": "usa",
    "usa": "usa",
    "usmnt": "usa",
    "korearepublic": "southkorea",
    "southkorea": "southkorea",
    "korea": "southkorea",
    "bosniaandherzegovina": "bosnia",
    "bosniaherz": "bosnia",
    "czechia": "czechrepublic",
    "czechrepublic": "czechrepublic",
    "ivorycoast": "cotedivoire",
    "cotedivoire": "cotedivoire",
}


def _normalize_team(s: str) -> str:
    import unicodedata

    raw = unicodedata.normalize("NFKD", str(s))
    ascii_s = "".join(c for c in raw if not unicodedata.combining(c))
    key = "".join(ch.lower() for ch in ascii_s if ch.isalnum())
    return _TEAM_CANONICAL.get(key, key)


def _team_tokens(s: str) -> list[str]:
    raw = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in str(s).lower())
    skip = {"and", "the", "of", "de", "la", "el", "rep", "republic"}
    return [t for t in raw.split() if t and t not in skip]


def _team_name_match_score(team: str, candidate: str) -> int:
    if _normalize_team(team) == _normalize_team(candidate):
        return 10
    ta, tb = _team_tokens(team), _team_tokens(candidate)
    if not ta or not tb:
        return 0
    score = 0
    if ta[0] == tb[0]:
        score += 2
    for x in ta:
        for y in tb:
            if x == y:
                score += 3
            elif len(x) >= 3 and (x in y or y in x):
                score += 2
    return score


def _oddsapi_price_for_team(
    prices: dict[str, Any],
    team: str,
    *,
    event_home: str = "",
    event_away: str = "",
) -> float | None:
    """Resolve decimal odds when bookmaker team labels differ from FBref (e.g. Bosnia & Herz.)."""
    if not prices:
        return None
    direct = prices.get(team)
    if direct is not None:
        return float(direct)
    best: tuple[float, int] | None = None
    for name, price in prices.items():
        if price is None:
            continue
        nn = _normalize_team(str(name))
        if nn in ("draw", "tie", "x", "nul"):
            continue
        score = _team_name_match_score(team, str(name))
        if event_home and str(name) == event_home:
            score += 1
        if event_away and str(name) == event_away:
            score += 1
        if score >= 3 and (best is None or score > best[1]):
            best = (float(price), score)
    return best[0] if best else None


def _oddsapi_draw_price(prices: dict[str, Any]) -> float | None:
    for name, price in prices.items():
        if price is None:
            continue
        if _normalize_team(str(name)) in ("draw", "tie", "x", "nul"):
            return float(price)
    return float(prices["Draw"]) if prices.get("Draw") is not None else None


def _oddsapi_sport_key(competition: str, league: str | None) -> str | None:
    c = (competition or "").lower()
    l = (league or "").lower()
    if "premier" in c or "premier" in l or "eng-" in l:
        return "soccer_epl"
    if "la liga" in c or "spain" in c or "esp-" in l:
        return "soccer_spain_la_liga"
    if "ligue 1" in c or "france" in c or "fra-" in l:
        return "soccer_france_ligue_one"
    if "world cup" in c or "int-world cup" in l:
        return "soccer_fifa_world_cup"
    return None


def _oddsapi_date_bonus(kickoff_iso: str | None, commence_time: str | None) -> int:
    if not kickoff_iso or not commence_time:
        return 0
    try:
        want = pd.Timestamp(kickoff_iso).date()
        got = pd.Timestamp(commence_time).date()
        delta = abs((got - want).days)
        if delta == 0:
            return 4
        if delta == 1:
            return 2
    except Exception:
        pass
    return 0


def _oddsapi_pick_event(events: list[dict[str, Any]], home: str, away: str, kickoff_iso: str | None) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = -1
    for ev in events:
        eh = str(ev.get("home_team", ""))
        ea = str(ev.get("away_team", ""))
        direct = _team_name_match_score(home, eh) + _team_name_match_score(away, ea)
        swapped = _team_name_match_score(home, ea) + _team_name_match_score(away, eh)
        score = direct if direct >= swapped else max(swapped - 2, 0)
        score += _oddsapi_date_bonus(kickoff_iso, str(ev.get("commence_time", "")))
        if score > best_score:
            best_score = score
            best = ev
    return best if best_score >= 12 else None


def fetch_oddsapi_1x2(match_id: str) -> dict[str, dict[str, float]] | None:
    """Official odds feed via The Odds API → Betclic/Winamax (clés betclic_fr, winamax_fr)."""
    cfg = ODDS_SOURCES["providers"].get("oddsapi", {})
    if not cfg.get("enabled"):
        sync_log("INFO", "OddsAPI désactivé (ODDS_SOURCES.providers.oddsapi.enabled=false)")
        return None
    api_key = getattr(get_settings(), "oddsapi_key", "")
    if not api_key:
        sync_log("WARN", "ODDSAPI_KEY manquant — ajoute ta clé gratuite sur https://the-odds-api.com dans .env")
        return None

    row = _load_match_row(match_id)
    if row is None:
        sync_log("WARN", f"OddsAPI: match_id inconnu en base: {match_id}")
        return None

    sport_key = _oddsapi_sport_key(str(row["competition"]), str(row.get("league")))
    if not sport_key:
        sync_log(
            "WARN",
            f"OddsAPI: sport_key introuvable pour {row['competition']} / {row.get('league')}",
            {"competition": str(row["competition"]), "league": str(row.get("league"))},
        )
        return None

    url = f"{cfg.get('base_url', 'https://api.the-odds-api.com')}/v4/sports/{sport_key}/odds"
    params: dict[str, Any] = {
        "apiKey": api_key,
        "regions": cfg.get("regions", "eu"),
        "markets": cfg.get("markets", "h2h"),
        "oddsFormat": cfg.get("odds_format", "decimal"),
        "dateFormat": "iso",
    }
    books = cfg.get("bookmakers") or []
    if books:
        params["bookmakers"] = ",".join(books)

    sync_log(
        "INFO",
        f"OddsAPI → {sport_key} · {row['home_team']} vs {row['away_team']}",
        {
            "sport_key": sport_key,
            "regions": params.get("regions"),
            "bookmakers": params.get("bookmakers"),
            "match_date": str(row["match_date"]),
        },
    )
    data, _meta = _fetch_oddsapi_json(url, params=params)
    if not isinstance(data, list) or not data:
        sync_log("WARN", "OddsAPI: liste vide — quota épuisé ou compétition sans cotes", {"sport_key": sport_key})
        return None

    ev = _oddsapi_pick_event(data, str(row["home_team"]), str(row["away_team"]), str(row["match_date"]))
    if not ev:
        sync_log(
            "WARN",
            "OddsAPI: match absent du flux (noms équipes / date)",
            {"home": str(row["home_team"]), "away": str(row["away_team"]), "events": len(data)},
        )
        return None

    out: dict[str, dict[str, float]] = {}
    seen_books: list[str] = []
    for bm in ev.get("bookmakers") or []:
        bkey = str(bm.get("key", ""))
        btitle = str(bm.get("title", ""))
        seen_books.append(bkey)
        label = _normalize_book_label(bkey, btitle)
        if not label:
            continue
        h2h = next((mk for mk in (bm.get("markets") or []) if mk.get("key") == "h2h"), None)
        if not h2h:
            continue
        prices = {str(o.get("name")): o.get("price") for o in (h2h.get("outcomes") or [])}
        ev_home = str(ev.get("home_team", row["home_team"]))
        ev_away = str(ev.get("away_team", row["away_team"]))
        home = _oddsapi_price_for_team(prices, str(row["home_team"]), event_home=ev_home, event_away=ev_away)
        away = _oddsapi_price_for_team(prices, str(row["away_team"]), event_home=ev_home, event_away=ev_away)
        draw = _oddsapi_draw_price(prices)
        if home and away and draw:
            out[label] = {"home": float(home), "draw": float(draw), "away": float(away)}
            sync_log(
                "INFO",
                f"OddsAPI ✓ {label} ({bkey}) — {row['home_team']} {home} / Nul {draw} / {row['away_team']} {away}",
                {"book_key": bkey, "decimal_home": home, "decimal_draw": draw, "decimal_away": away},
            )

    if not out:
        sync_log(
            "WARN",
            "OddsAPI: événement trouvé mais Betclic/Winamax absents du plan ou clés incorrectes",
            {"bookmakers_seen": seen_books, "expected": books or ["betclic_fr", "winamax_fr"]},
        )
        return None

    sync_log("INFO", f"OddsAPI OK — {', '.join(sorted(out.keys()))}", {"books": sorted(out.keys())})
    return out


# ---------------------------------------------------------------------------
# Live scrapers
# ---------------------------------------------------------------------------


def fetch_betclic_1x2(match_id: str) -> dict[str, float] | None:
    cfg = ODDS_SOURCES["providers"]["betclic"]
    if not cfg.get("enabled"):
        return None
    ext_id = _resolve_external_id(match_id, "betclic")
    url = cfg["base_url"] + cfg["match_odds_json"].format(match_id=ext_id)
    data = _fetch_json(url, headers=_provider_headers("betclic"))
    if not data:
        return None
    try:
        if "markets" in data and isinstance(data["markets"], dict):
            m = data["markets"].get("1x2", data["markets"].get("match_result", {}))
            return {"home": float(m["home"]), "draw": float(m["draw"]), "away": float(m["away"])}
        return {"home": float(data["home"]), "draw": float(data["draw"]), "away": float(data["away"])}
    except (KeyError, TypeError, ValueError):
        sync_log("WARN", "Betclic JSON contract changed")
        return None


def fetch_betclic_goalscorers(match_id: str) -> dict[str, float] | None:
    cfg = ODDS_SOURCES["providers"]["betclic"]
    if not cfg.get("enabled") or "goalscorer_json" not in cfg:
        return None
    ext_id = _resolve_external_id(match_id, "betclic")
    url = cfg["base_url"] + cfg["goalscorer_json"].format(match_id=ext_id)
    data = _fetch_json(url, headers=_provider_headers("betclic"))
    if not data:
        return None
    try:
        players = data.get("players") or data.get("goalscorers") or data
        if isinstance(players, dict):
            return {str(k): float(v) for k, v in players.items()}
        if isinstance(players, list):
            out: dict[str, float] = {}
            for item in players:
                out[str(item["name"])] = float(item["odds"])
            return out
    except (KeyError, TypeError, ValueError):
        sync_log("WARN", "Betclic goalscorer JSON contract changed")
    return None


def fetch_winamax_1x2(match_id: str) -> dict[str, float] | None:
    cfg = ODDS_SOURCES["providers"]["winamax"]
    if not cfg.get("enabled"):
        return None
    ext_id = _resolve_external_id(match_id, "winamax")
    url = cfg["base_url"] + cfg["match_odds_json"].format(match_id=ext_id)
    data = _fetch_json(url, headers=_provider_headers("winamax"))
    if not data:
        return None
    try:
        m = data.get("markets", {}).get("1x2", data)
        if "1" in m:
            return {"home": float(m["1"]), "draw": float(m["X"]), "away": float(m["2"])}
        return {"home": float(m["home"]), "draw": float(m["draw"]), "away": float(m["away"])}
    except (KeyError, TypeError, ValueError):
        sync_log("WARN", "Winamax JSON contract changed")
        return None


def fetch_winamax_goalscorers(match_id: str) -> dict[str, float] | None:
    cfg = ODDS_SOURCES["providers"]["winamax"]
    if not cfg.get("enabled") or "goalscorer_json" not in cfg:
        return None
    ext_id = _resolve_external_id(match_id, "winamax")
    url = cfg["base_url"] + cfg["goalscorer_json"].format(match_id=ext_id)
    data = _fetch_json(url, headers=_provider_headers("winamax"))
    if not data:
        return None
    try:
        players = data.get("players") or data.get("markets", {}).get("goalscorers") or data
        if isinstance(players, dict):
            return {str(k): float(v) for k, v in players.items()}
        if isinstance(players, list):
            return {str(item["name"]): float(item["odds"]) for item in players}
    except (KeyError, TypeError, ValueError):
        sync_log("WARN", "Winamax goalscorer JSON contract changed")
    return None


def _extract_polymarket_1x2_from_market(market: dict[str, Any]) -> dict[str, float] | None:
    outcomes = _parse_json_field(market.get("outcomes"))
    prices = _parse_json_field(market.get("outcomePrices"))
    if len(outcomes) >= 3 and len(prices) >= 3:
        return {
            "home": float(prices[0]),
            "draw": float(prices[1]),
            "away": float(prices[2]),
        }
    if len(outcomes) == 2 and len(prices) == 2:
        yes = float(prices[0])
        return {"home": yes, "draw": max(0.05, 1.0 - yes) * 0.25, "away": max(0.05, 1.0 - yes) * 0.75}
    return None


def _polymarket_event_match(event: dict[str, Any], home_team: str, away_team: str) -> bool:
    title = str(event.get("title") or event.get("question") or "").lower()
    if not title:
        return False
    h = _normalize_team(home_team)
    a = _normalize_team(away_team)
    return h in _normalize_team(title) and a in _normalize_team(title)


def fetch_polymarket_probs(
    slug: str | None = None,
    *,
    home_team: str = "",
    away_team: str = "",
    competition: str = "",
) -> dict[str, float] | None:
    """Gamma API — events then markets fallback."""
    cfg = ODDS_SOURCES["providers"]["polymarket"]
    if not cfg.get("enabled"):
        return None

    base = cfg["base_url"].rstrip("/")
    comp = (competition or "").lower()
    slug_candidates: list[str] = []
    if slug:
        slug_candidates.append(slug)
    if "world cup" in comp:
        slug_candidates += ["fifa-world-cup", "world-cup", "soccer"]
    else:
        slug_candidates += ["soccer"]
    slug_candidates = [s for s in slug_candidates if s]

    events_ep = cfg.get("events_endpoint", "/events")
    for s in slug_candidates:
        events = _fetch_json(f"{base}{events_ep}", params={"slug": s, "active": "true", "limit": 40})
        if not events:
            events = _fetch_json(f"{base}{events_ep}", params={"active": "true", "limit": 80, "tag_slug": "soccer"})
        if isinstance(events, dict):
            events = events.get("data") or events.get("events") or [events]

        if isinstance(events, list):
            for event in events:
                if home_team and away_team and not _polymarket_event_match(event, home_team, away_team):
                    if s not in str(event.get("slug", "")):
                        continue
                for market in event.get("markets") or []:
                    parsed = _extract_polymarket_1x2_from_market(market)
                    if parsed:
                        sync_log("INFO", f"Polymarket event '{event.get('title', s)[:60]}' parsed")
                        return parsed

    markets_ep = cfg.get("markets_endpoint", "/markets")
    for s in slug_candidates:
        markets = _fetch_json(f"{base}{markets_ep}", params={"slug": s, "active": "true"})
        if isinstance(markets, list) and markets:
            parsed = _extract_polymarket_1x2_from_market(markets[0])
            if parsed:
                return parsed
        if isinstance(markets, dict):
            parsed = _extract_polymarket_1x2_from_market(markets)
            if parsed:
                return parsed

    sync_log("WARN", "Polymarket: no parseable 1X2 market found")
    return None


def fetch_asian_handicap(match_id: str, provider: str = "betclic") -> dict[str, float] | None:
    cfg = ODDS_SOURCES["providers"].get(provider, {})
    if not cfg.get("enabled"):
        return None
    key = "asian_handicap_json"
    if key not in cfg:
        return None
    ext_id = _resolve_external_id(match_id, provider)
    url = cfg["base_url"] + cfg[key].format(match_id=ext_id)
    data = _fetch_json(url, headers=_provider_headers(provider))
    if not data:
        return None
    try:
        return {
            "line": float(data.get("line", 0)),
            "home_odds": float(data.get("home_odds", data.get("home", 1.9))),
            "away_odds": float(data.get("away_odds", data.get("away", 1.9))),
        }
    except (TypeError, ValueError):
        sync_log("WARN", f"{provider} Asian Handicap JSON contract changed")
        return None


def demo_market_bundle() -> dict[str, Any]:
    """Kept for backward compat; returns empty (no demo)."""
    return {"1x2": {}, "goalscorers": {}, "asian_handicap": {}, "consensus": {}, "demo": False}


def build_odds_comparison(
    ml_probs: dict[str, float],
    market_probs: dict[str, float],
) -> pd.DataFrame:
    labels = [("H", "home"), ("D", "draw"), ("A", "away")]
    rows = []
    for code, key in labels:
        ml = ml_probs.get(code, ml_probs.get(key, 0.0))
        mk = market_probs.get(key, 0.0)
        rows.append({"Outcome": code, "ML": ml, "Market": mk, "Edge": ml - mk})
    return pd.DataFrame(rows)


def sync_match_odds(match_id: str) -> dict[str, Any]:
    """Fetch all sources; never crash — NO demo fallback."""
    warnings: dict[str, str] = {}
    raw_1x2: dict[str, tuple[float, float, float]] = {}
    goalscorers: dict[str, dict[str, float]] = {}

    mrow = _load_match_row(match_id)
    home = str(mrow["home_team"]) if mrow is not None else ""
    away = str(mrow["away_team"]) if mrow is not None else ""
    comp = str(mrow["competition"]) if mrow is not None else ""
    sync_log(
        "INFO",
        f"Sync Markets démarré — {home} vs {away}",
        {"match_id": match_id, "home": home, "away": away},
    )

    # 1) OddsAPI (official feed) → Betclic/Winamax sans scraping
    if ODDS_SOURCES["providers"].get("oddsapi", {}).get("enabled"):
        try:
            books = fetch_oddsapi_1x2(match_id) or {}
            for book, o in books.items():
                raw_1x2[book] = (o["home"], o["draw"], o["away"])
                save_odds_snapshot(match_id, book, "1x2", o)
            if not books:
                warnings["oddsapi"] = "Aucune cote Betclic/Winamax — voir Logs (clés betclic_fr / winamax_fr)"
        except Exception as exc:
            warnings["oddsapi"] = str(exc)
            sync_log("WARN", f"OddsAPI fetch failed: {exc}")
    else:
        sync_log("INFO", "OddsAPI désactivé — active ODDS_SOURCES.providers.oddsapi.enabled")

    fetchers_1x2: list[tuple[str, Any]] = []
    if ODDS_SOURCES["providers"].get("polymarket", {}).get("enabled"):
        fetchers_1x2.append(
            ("polymarket", lambda: fetch_polymarket_probs(home_team=home, away_team=away, competition=comp)),
        )
    if ODDS_SOURCES["providers"].get("betclic", {}).get("enabled"):
        sync_log("INFO", "Scraping Betclic direct activé (non recommandé — 403 fréquent)")
        fetchers_1x2.append(("betclic", lambda: fetch_betclic_1x2(match_id)))
    if ODDS_SOURCES["providers"].get("winamax", {}).get("enabled"):
        sync_log("INFO", "Scraping Winamax direct activé (non recommandé — 403 fréquent)")
        fetchers_1x2.append(("winamax", lambda: fetch_winamax_1x2(match_id)))
    for name, fn in fetchers_1x2:
        try:
            o = fn()
            if o:
                if name == "polymarket" and all(0 < o[k] <= 1 for k in OUTCOME_KEYS):
                    raw_1x2[name] = _odds_from_probs(o)
                else:
                    raw_1x2[name] = (o["home"], o["draw"], o["away"])
                save_odds_snapshot(
                    match_id, name, "1x2",
                    {"home": raw_1x2[name][0], "draw": raw_1x2[name][1], "away": raw_1x2[name][2]},
                )
            else:
                warnings[name] = f"Source {name} temporairement indisponible"
        except Exception as exc:
            warnings[name] = str(exc)
            sync_log("WARN", f"sync_match_odds {name}: {exc}")

    fetchers_gs: list[tuple[str, Any]] = []
    if ODDS_SOURCES["providers"].get("betclic", {}).get("enabled"):
        fetchers_gs.append(("betclic", lambda: fetch_betclic_goalscorers(match_id)))
    if ODDS_SOURCES["providers"].get("winamax", {}).get("enabled"):
        fetchers_gs.append(("winamax", lambda: fetch_winamax_goalscorers(match_id)))

    for name, fn in fetchers_gs:
        try:
            raw_gs = fn()
            if raw_gs:
                goalscorers[name] = devig_player_market(
                    raw_gs, method=ODDS_SOURCES.get("devig_goalscorer", "shin"),
                )
        except Exception as exc:
            sync_log("WARN", f"Goalscorer {name}: {exc}")

    sources_live = list(raw_1x2.keys())

    if not raw_1x2:
        enabled = [k for k, v in ODDS_SOURCES["providers"].items() if v.get("enabled")]
        if not enabled:
            sync_log("WARN", "Aucune source activée (ODDS_SOURCES.providers.*.enabled = false)")
        else:
            sync_log(
                "WARN",
                f"Aucune cote live — sources actives: {', '.join(enabled)}. "
                "Betclic/Winamax → ODDSAPI_KEY sur https://the-odds-api.com (pas de scraping).",
                {"enabled": enabled, "match_id": match_id},
            )
        return {
            "1x2": {},
            "consensus": {},
            "goalscorers": {},
            "spreads": [],
            "asian_handicap": {},
            "warnings": warnings,
            "sources_online": [],
            "demo": False,
        }

    devigged = {src: devig_1x2(odds) for src, odds in raw_1x2.items()}
    consensus = {k: float(np.mean([devigged[s][k] for s in devigged])) for k in OUTCOME_KEYS}
    spreads = detect_book_spreads(devigged)
    ah_data: dict[str, Any] = {}
    for prov in ("betclic", "winamax"):
        if not ODDS_SOURCES["providers"].get(prov, {}).get("enabled"):
            continue
        try:
            ah = fetch_asian_handicap(match_id, prov)
            if ah:
                ah_data[prov] = ah
        except Exception:
            pass

    if sources_live:
        sync_log("INFO", f"Cotes live: {', '.join(sources_live)}")

    return {
        "1x2": devigged,
        "consensus": consensus,
        "goalscorers": goalscorers,
        "spreads": spreads,
        "asian_handicap": ah_data,
        "warnings": warnings,
        "sources_online": sources_live,
        "demo": False,
    }


# ---------------------------------------------------------------------------
# Dropping odds / sharp money
# ---------------------------------------------------------------------------


def save_odds_snapshot(
    match_id: str,
    provider: str,
    market_type: str,
    odds: dict[str, float] | None = None,
    *,
    is_opening: bool = False,
    ah: dict[str, float] | None = None,
) -> str:
    store = DataStore()
    store.init_schema()
    snap_id = str(uuid.uuid4())[:12]
    row = {
        "snapshot_id": snap_id,
        "match_id": match_id,
        "provider": provider,
        "market_type": market_type,
        "captured_at": datetime.now(timezone.utc),
        "odds_home": odds.get("home") if odds else None,
        "odds_draw": odds.get("draw") if odds else None,
        "odds_away": odds.get("away") if odds else None,
        "ah_line": ah.get("line") if ah else None,
        "ah_home_odds": ah.get("home_odds") if ah else None,
        "ah_away_odds": ah.get("away_odds") if ah else None,
        "is_opening": is_opening,
        "sharp_money_alert": False,
        "raw_json": json.dumps({"odds": odds, "ah": ah}),
    }
    df = pd.DataFrame([row])
    with store.connection() as con:
        con.register("_os", df)
        con.execute("INSERT INTO odds_snapshots SELECT * FROM _os")
    return snap_id


def detect_sharp_money(match_id: str, provider: str = "consensus") -> dict[str, Any]:
    store = DataStore()
    store.init_schema()
    threshold = float(ODDS_SOURCES.get("dropping_odds_threshold", 0.05))
    with store.connection() as con:
        df = con.execute(
            """
            SELECT * FROM odds_snapshots
            WHERE match_id = ? AND provider = ? AND market_type = '1x2'
            ORDER BY captured_at
            """,
            [match_id, provider],
        ).df()
    if len(df) < 2:
        return {"sharp_money_alert": False, "reason": "insufficient snapshots"}

    opening = df[df["is_opening"] == True]  # noqa: E712
    if opening.empty:
        opening = df.iloc[:1]
    latest = df.iloc[-1]

    def implied(h: float, d: float, a: float) -> dict[str, float]:
        t = 1 / h + 1 / d + 1 / a
        return {"home": (1 / h) / t, "draw": (1 / d) / t, "away": (1 / a) / t}

    o = implied(opening.iloc[0]["odds_home"], opening.iloc[0]["odds_draw"], opening.iloc[0]["odds_away"])
    c = implied(latest["odds_home"], latest["odds_draw"], latest["odds_away"])
    moves = {k: c[k] - o[k] for k in OUTCOME_KEYS}
    best = max(moves, key=lambda k: abs(moves[k]))
    alert = abs(moves[best]) >= threshold
    if alert:
        sync_log("INFO", f"Sharp money alert on {best}: {moves[best]:+.1%}")
        with store.connection() as con:
            con.execute(
                "UPDATE odds_snapshots SET sharp_money_alert = TRUE WHERE snapshot_id = ?",
                [str(latest["snapshot_id"])],
            )
    return {
        "sharp_money_alert": alert,
        "strongest_move": best,
        "move_pct": moves[best],
        "opening": o,
        "closing": c,
    }


## Demo dropping-odds seeding removed (real-data-only).


# ---------------------------------------------------------------------------
# API health & trading floor
# ---------------------------------------------------------------------------


def probe_api_status(match_id: str) -> dict[str, str]:
    """online = données reçues · offline = rien · disabled = source coupée."""
    status: dict[str, str] = {}
    mrow = _load_match_row(match_id)
    home = str(mrow["home_team"]) if mrow is not None else ""
    away = str(mrow["away_team"]) if mrow is not None else ""
    comp = str(mrow["competition"]) if mrow is not None else ""

    oddsapi_on = ODDS_SOURCES["providers"].get("oddsapi", {}).get("enabled", False)
    api_key = getattr(get_settings(), "oddsapi_key", "")

    if oddsapi_on and not api_key:
        status["oddsapi"] = "offline"
        status["betclic"] = "offline"
        status["winamax"] = "offline"
    elif oddsapi_on:
        books = fetch_oddsapi_1x2(match_id) or {}
        status["oddsapi"] = "online" if books else "offline"
        status["betclic"] = "online" if "betclic" in books else "offline"
        status["winamax"] = "online" if "winamax" in books else "offline"
    else:
        status["oddsapi"] = "disabled"
        status["betclic"] = "disabled"
        status["winamax"] = "disabled"

    # Scraping direct (désactivé par défaut)
    for name in ("betclic", "winamax"):
        if ODDS_SOURCES["providers"].get(name, {}).get("enabled"):
            try:
                fn = fetch_betclic_1x2 if name == "betclic" else fetch_winamax_1x2
                result = fn(match_id)
                status[name] = "online" if result else "offline"
            except Exception:
                status[name] = "offline"

    if ODDS_SOURCES["providers"].get("polymarket", {}).get("enabled", False):
        try:
            result = fetch_polymarket_probs(home_team=home, away_team=away, competition=comp)
            status["polymarket"] = "online" if result else "offline"
        except Exception:
            status["polymarket"] = "offline"
    else:
        status["polymarket"] = "disabled"

    return status


def diagnose_odds_pipeline(match_id: str) -> dict[str, Any]:
    """Checklist lisible pour l'UI — pourquoi Betclic/Winamax marchent ou non."""
    settings = get_settings()
    mrow = _load_match_row(match_id)
    checks: list[dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str, fix: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail, "fix": fix})

    _add(
        "ODDSAPI_KEY",
        bool(getattr(settings, "oddsapi_key", "")),
        "Clé API The Odds API (gratuit ~500 req/mois)",
        "Crée un compte sur https://the-odds-api.com → copie la clé dans .env",
    )
    _add(
        "Scraping Betclic/Winamax",
        False,
        "Désactivé volontairement (403 Forbidden — anti-bot)",
        "Ne pas activer betclic/winamax dans pollux_config — utilise OddsAPI",
    )
    if mrow is not None:
        sk = _oddsapi_sport_key(str(mrow["competition"]), str(mrow.get("league")))
        _add(
            "sport_key",
            bool(sk),
            f"{mrow['competition']} → {sk or 'non mappé'}",
            "Ajoute le mapping dans pollux_markets._oddsapi_sport_key",
        )
    else:
        _add("match_en_base", False, f"match_id {match_id} introuvable", "Sync FBref d'abord")

    books = fetch_oddsapi_1x2(match_id) if getattr(settings, "oddsapi_key", "") and mrow is not None else {}
    _add("betclic_fr", "betclic" in books, "Cotes Betclic via OddsAPI", "Vérifie plan EU + région eu")
    _add("winamax_fr", "winamax" in books, "Cotes Winamax via OddsAPI", "Vérifie plan EU + région eu")

    _add(
        "OPENROUTER_API_KEY",
        bool(getattr(settings, "openrouter_api_key", "")),
        "Scripts IA (onglet IA & SHAP)",
        "https://openrouter.ai/keys → OPENROUTER_API_KEY dans .env",
    )

    return {
        "checks": checks,
        "books_found": sorted(books.keys()) if books else [],
        "match": None if mrow is None else f"{mrow['home_team']} vs {mrow['away_team']}",
    }


def detect_book_spreads(devigged: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    books = list(devigged.keys())
    alerts = []
    for i, b1 in enumerate(books):
        for b2 in books[i + 1:]:
            for outcome in OUTCOME_KEYS:
                p1 = devigged[b1].get(outcome, 0)
                p2 = devigged[b2].get(outcome, 0)
                spread = abs(p1 - p2)
                if spread >= 0.03:
                    alerts.append({
                        "book_a": b1, "book_b": b2, "outcome": outcome,
                        "prob_a": p1, "prob_b": p2, "spread": spread,
                    })
    return alerts


def detect_massive_edges(
    consensus: dict[str, float],
    stack_probs: dict[str, float],
    threshold: float = 0.08,
) -> list[dict[str, Any]]:
    code_map = {"H": "home", "D": "draw", "A": "away"}
    edges = []
    for code, key in code_map.items():
        model_p = stack_probs.get(code, stack_probs.get(key, 0))
        mk = consensus.get(key, 0)
        edge = model_p - mk
        if abs(edge) >= threshold:
            edges.append({"outcome": code, "stack": model_p, "consensus": mk, "edge": edge})
    return edges


def build_trading_floor_table(
    bundle: dict[str, Any],
    stack_probs: dict[str, float],
) -> pd.DataFrame:
    devigged = bundle.get("1x2", {})
    consensus = bundle.get("consensus") or {}
    rows = []
    for code, key in [("H", "home"), ("D", "draw"), ("A", "away")]:
        stack_p = stack_probs.get(code, stack_probs.get(key, 0))
        row: dict[str, Any] = {"Outcome": code, "Stack": stack_p}
        for book in ("betclic", "winamax", "polymarket"):
            row[book.title()] = devigged.get(book, {}).get(key)
        row["Consensus"] = consensus.get(key)
        cons = row["Consensus"]
        row["Edge vs Cons."] = (stack_p - cons) if cons else None
        rows.append(row)
    return pd.DataFrame(rows)
