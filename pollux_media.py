"""YouTube highlights / rediff / preview — DuckDB cache."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import quote_plus

import httpx

from pollux_config import YOUTUBE_HIGHLIGHT_CHANNELS, get_settings
from pollux_data import DataStore, sync_log

_DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")

HIGHLIGHT_MIN_SEC = 180
HIGHLIGHT_MAX_SEC = 900
REPLAY_MIN_SEC = 1800
REPLAY_MAX_SEC = 7200
RECENCY_DAYS_SOFT = 45
RECENCY_DAYS_HARD = 120

_youtube_last_error: str | None = None
_video_fetch_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
VIDEO_FETCH_CACHE_TTL_SEC = 3600


def youtube_api_status() -> str | None:
    """Dernier échec API (quota, clé invalide) — pour l'UI."""
    return _youtube_last_error


def _set_youtube_error(kind: str | None) -> None:
    global _youtube_last_error
    _youtube_last_error = kind


def _handle_youtube_http_error(exc: Exception, context: str) -> bool:
    """Log et marque quota/auth — retourne True si erreur fatale (arrêter les recherches)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    msg = str(exc).lower()
    if status in (403, 429) or "quota" in msg:
        _set_youtube_error("quota")
        sync_log("ERROR", f"YouTube {context}: quota ou limite API — {exc}")
        return True
    if status in (401, 400) or "invalid" in msg and "key" in msg:
        _set_youtube_error("auth")
        sync_log("ERROR", f"YouTube {context}: clé API invalide — {exc}")
        return True
    sync_log("WARN", f"YouTube {context}: {exc}")
    return False


def _parse_iso_duration(iso: str) -> int:
    m = _DURATION_RE.match(iso or "")
    if not m:
        return 0
    h = int(m.group(1) or 0)
    mi = int(m.group(2) or 0)
    s = int(m.group(3) or 0)
    return h * 3600 + mi * 60 + s


def youtube_watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def youtube_thumbnail_url(video_id: str, *, quality: str = "mqdefault") -> str:
    return f"https://i.ytimg.com/vi/{video_id}/{quality}.jpg"


def youtube_search_url(home: str, away: str, competition: str = "", *, kind: str = "highlights") -> str:
    if kind == "replay":
        q = f"{home} vs {away} full match replay {competition}".strip()
    elif kind == "preview":
        q = f"{home} vs {away} preview analyse {competition}".strip()
    else:
        q = f"{home} vs {away} highlights {competition}".strip()
    return f"https://www.youtube.com/results?search_query={quote_plus(q)}"


def format_duration(sec: int) -> str:
    if not sec:
        return "—"
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_view_count(n: int | None) -> str:
    if not n:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M vues"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k vues"
    return f"{n} vues"


def _official_channel_names() -> set[str]:
    return {c["name"].lower() for c in YOUTUBE_HIGHLIGHT_CHANNELS}


def _parse_published_at(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return None


def _recency_bonus(published_at: str | None, match_date: str, *, finished: bool) -> float:
    pub = _parse_published_at(published_at or "")
    if pub is None:
        return 0.0
    try:
        mdt = datetime.fromisoformat(str(match_date)[:10]).replace(tzinfo=timezone.utc)
    except Exception:
        mdt = datetime.now(timezone.utc)
    if finished:
        delta = abs((pub - mdt).days)
        if delta <= 3:
            return 3.0
        if delta <= 14:
            return 1.5
        if delta > RECENCY_DAYS_HARD:
            return -4.0
        if delta > RECENCY_DAYS_SOFT:
            return -1.5
        return 0.5
    now = datetime.now(timezone.utc)
    age = (now - pub).days
    if age <= 21:
        return 2.0
    if age <= 60:
        return 0.5
    if age > 180:
        return -3.0
    return -0.5


def _team_tokens(team: str) -> list[str]:
    raw = str(team or "").lower().strip()
    parts = [p for p in raw.replace("-", " ").split() if len(p) > 2]
    return parts or [raw[:4]] if raw else []


def _title_has_team(title: str, team: str) -> bool:
    t = title.lower()
    for tok in _team_tokens(team):
        if tok in t:
            return True
    return False


def _title_has_both_teams(title: str, home: str, away: str) -> bool:
    return _title_has_team(title, home) and _title_has_team(title, away)


def _score_highlight_title(title: str, home: str, away: str) -> float:
    t = title.lower()
    score = 0.0
    for kw in ("highlight", "highlights", "résumé", "resume", "goals", "but", "extended", "all goals"):
        if kw in t:
            score += 2.0
    for kw in ("full match", "intégral", "integral", "rediff", "replay", "reprise"):
        if kw in t:
            score -= 4.0
    if home.lower().split()[0] in t:
        score += 1.5
    if away.lower().split()[0] in t:
        score += 1.5
    if not _title_has_both_teams(t, home, away):
        score -= 6.0
    for kw in ("group ", "groupe ", "pool ", "world cup preview", "coupe du monde"):
        if kw in t and not _title_has_both_teams(t, home, away):
            score -= 5.0
    return score


def _score_replay_title(title: str, home: str, away: str) -> float:
    t = title.lower()
    score = 0.0
    for kw in ("full match", "intégral", "integral", "rediff", "replay", "reprise", "match complet"):
        if kw in t:
            score += 3.0
    for kw in ("highlight", "résumé", "resume", "short"):
        if kw in t:
            score -= 3.0
    if home.lower().split()[0] in t:
        score += 1.0
    if away.lower().split()[0] in t:
        score += 1.0
    return score


def _score_preview_title(title: str, home: str, away: str) -> float:
    t = title.lower()
    score = 0.0
    for kw in ("preview", "préview", "analyse", "analysis", "prediction", "prédiction", "avant-match"):
        if kw in t:
            score += 2.5
    if _title_has_team(t, home):
        score += 1.5
    if _title_has_team(t, away):
        score += 1.5
    if not _title_has_both_teams(t, home, away):
        score -= 8.0
    for kw in ("group ", "groupe ", "pool "):
        if kw in t:
            score -= 4.0
    return score


def _score_analyse_title(title: str, home: str, away: str) -> float:
    t = title.lower()
    score = 0.0
    for kw in ("analyse", "analysis", "tactical", "tactique", "breakdown", "preview"):
        if kw in t:
            score += 2.0
    if _title_has_both_teams(t, home, away):
        score += 3.0
    else:
        score -= 7.0
    return score


def _pick_best(
    candidates: list[dict[str, Any]],
    meta_map: dict[str, dict[str, Any]],
    score_fn,
    home: str,
    away: str,
    *,
    min_sec: int,
    max_sec: int,
    match_date: str = "",
    finished: bool = False,
    exclude_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    exclude_ids = exclude_ids or set()
    best: dict[str, Any] | None = None
    best_score = -999.0
    for c in candidates:
        vid = c["video_id"]
        if vid in exclude_ids:
            continue
        meta = meta_map.get(vid, {})
        dur = int(meta.get("duration_sec") or 0)
        if dur and (dur < min_sec or dur > max_sec):
            continue
        s = score_fn(c["title"], home, away)
        if dur:
            s += 0.3
        elif min_sec <= 300:
            s += 0.1
        s += _recency_bonus(meta.get("published_at"), match_date, finished=finished)
        views = int(meta.get("view_count") or 0)
        if views >= 50_000:
            s += 0.4
        elif views >= 5_000:
            s += 0.15
        if s > best_score:
            best_score = s
            best = {
                **c,
                "duration_sec": dur,
                "view_count": views,
                "published_at": meta.get("published_at", ""),
                "thumbnail_url": meta.get("thumbnail_url") or youtube_thumbnail_url(vid),
                "watch_url": youtube_watch_url(vid),
            }
    return best


def _search_candidates(
    client: httpx.Client,
    key: str,
    query: str,
    *,
    video_duration: str | None = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    official = _official_channel_names()

    for ch in YOUTUBE_HIGHLIGHT_CHANNELS:
        ch_id = ch.get("channel_id", "")
        if not ch_id:
            continue
        try:
            params: dict[str, Any] = {
                "part": "snippet",
                "q": query,
                "channelId": ch_id,
                "type": "video",
                "maxResults": 5,
                "key": key,
            }
            if video_duration:
                params["videoDuration"] = video_duration
            r = client.get("https://www.googleapis.com/youtube/v3/search", params=params)
            r.raise_for_status()
            for item in r.json().get("items", []):
                vid = item.get("id", {}).get("videoId")
                snip = item.get("snippet", {})
                if vid:
                    candidates.append({
                        "video_id": vid,
                        "title": snip.get("title", ""),
                        "channel": snip.get("channelTitle", ch.get("name", "")),
                    })
        except httpx.HTTPStatusError as exc:
            if _handle_youtube_http_error(exc, ch.get("name", "channel")):
                return candidates
        except Exception as exc:
            sync_log("WARN", f"YouTube search {ch.get('name')}: {exc}")

    if len(candidates) < 3:
        try:
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": 15,
                "key": key,
            }
            if video_duration:
                params["videoDuration"] = video_duration
            r = client.get("https://www.googleapis.com/youtube/v3/search", params=params)
            r.raise_for_status()
            for item in r.json().get("items", []):
                snip = item.get("snippet", {})
                ch_title = str(snip.get("channelTitle", "")).lower()
                vid = item.get("id", {}).get("videoId")
                if not vid:
                    continue
                if any(c["video_id"] == vid for c in candidates):
                    continue
                score_boost = 1.0 if any(n in ch_title for n in official) else 0.0
                candidates.append({
                    "video_id": vid,
                    "title": snip.get("title", ""),
                    "channel": snip.get("channelTitle", ""),
                    "_boost": score_boost,
                })
        except httpx.HTTPStatusError as exc:
            _handle_youtube_http_error(exc, "broad search")
        except Exception as exc:
            sync_log("WARN", f"YouTube broad search: {exc}")

    seen: set[str] = set()
    unique = []
    for c in candidates:
        if c["video_id"] not in seen:
            seen.add(c["video_id"])
            unique.append(c)
    return unique


def _fetch_video_meta(client: httpx.Client, key: str, video_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not video_ids:
        return {}
    try:
        dr = client.get(
            "https://www.googleapis.com/youtube/v3/videos",
            params={
                "part": "contentDetails,statistics,snippet",
                "id": ",".join(video_ids[:20]),
                "key": key,
            },
        )
        dr.raise_for_status()
        out: dict[str, dict[str, Any]] = {}
        for v in dr.json().get("items", []):
            vid = v["id"]
            cd = v.get("contentDetails", {})
            st = v.get("statistics", {})
            sn = v.get("snippet", {})
            thumbs = sn.get("thumbnails", {})
            thumb = (
                thumbs.get("medium", {}).get("url")
                or thumbs.get("high", {}).get("url")
                or youtube_thumbnail_url(vid)
            )
            out[vid] = {
                "duration_sec": _parse_iso_duration(cd.get("duration", "")),
                "view_count": int(st.get("viewCount") or 0),
                "published_at": sn.get("publishedAt", ""),
                "thumbnail_url": thumb,
            }
        return out
    except Exception as exc:
        sync_log("WARN", f"YouTube meta fetch: {exc}")
        return {}


def search_match_videos(
    home: str,
    away: str,
    competition: str,
    match_date: str,
    *,
    mode: Literal["finished", "upcoming"] = "finished",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Return highlight + replay + analyse (finished) or preview + analyse + tactique (upcoming)."""
    key = api_key or get_settings().youtube_api_key
    if not key:
        return {"_error": "missing_api_key"}

    _set_youtube_error(None)

    date_s = str(match_date)[:10]
    out: dict[str, Any] = {}
    finished = mode == "finished"

    with httpx.Client(timeout=20.0) as client:
        if finished:
            hl_q = f"{home} vs {away} highlights goals {competition} {date_s}"
            hl_cands = _search_candidates(client, key, hl_q, video_duration="medium")
            meta_map = _fetch_video_meta(client, key, [c["video_id"] for c in hl_cands])

            highlight = _pick_best(
                hl_cands, meta_map, _score_highlight_title, home, away,
                min_sec=HIGHLIGHT_MIN_SEC, max_sec=HIGHLIGHT_MAX_SEC,
                match_date=date_s, finished=True,
            )
            if highlight:
                out["highlight"] = highlight

            rp_q = f"{home} vs {away} full match replay rediffusion {competition} {date_s}"
            rp_cands = _search_candidates(client, key, rp_q, video_duration="long")
            meta_map.update(_fetch_video_meta(client, key, [c["video_id"] for c in rp_cands]))

            replay = _pick_best(
                rp_cands, meta_map, _score_replay_title, home, away,
                min_sec=REPLAY_MIN_SEC, max_sec=REPLAY_MAX_SEC,
                match_date=date_s, finished=True,
                exclude_ids={highlight["video_id"]} if highlight else set(),
            )
            if replay:
                out["replay"] = replay

            an_q = f"{home} vs {away} analyse tactique post match {competition} {date_s}"
            an_cands = _search_candidates(client, key, an_q, video_duration=None)
            meta_map.update(_fetch_video_meta(client, key, [c["video_id"] for c in an_cands]))
            used = {v["video_id"] for v in (highlight, replay) if v}
            analyse = _pick_best(
                an_cands, meta_map, _score_analyse_title, home, away,
                min_sec=120, max_sec=3600,
                match_date=date_s, finished=True,
                exclude_ids=used,
            )
            if analyse:
                out["analyse"] = analyse
        else:
            searches = [
                ("preview", f"{home} vs {away} preview prediction {competition} 2026", _score_preview_title, 60, 1800),
                ("analyse", f"{home} vs {away} analyse tactique pronostic {competition}", _score_analyse_title, 120, 2400),
                ("tactique", f"{home} vs {away} tactical preview lineup {competition}", _score_analyse_title, 90, 2000),
            ]
            meta_map: dict[str, dict[str, Any]] = {}
            used_ids: set[str] = set()
            for slot, query, scorer, min_s, max_s in searches:
                cands = _search_candidates(client, key, query, video_duration=None)
                meta_map.update(_fetch_video_meta(client, key, [c["video_id"] for c in cands]))
                pick = _pick_best(
                    cands, meta_map, scorer, home, away,
                    min_sec=min_s, max_sec=max_s,
                    match_date=date_s, finished=False,
                    exclude_ids=used_ids,
                )
                if pick:
                    out[slot] = pick
                    used_ids.add(pick["video_id"])

    if not out and youtube_api_status():
        out["_error"] = youtube_api_status() or "empty"
    elif not out:
        sync_log("INFO", f"YouTube: aucun résultat pour {home} vs {away} ({mode})")
        out["_error"] = "empty"

    return out


def load_cached_match_videos(match_id: str) -> dict[str, Any] | None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            """
            SELECT match_id, video_id, title, channel, duration_sec,
                   replay_video_id, replay_title, replay_channel, replay_duration_sec,
                   preview_video_id, preview_title, preview_channel, fetched_at,
                   highlight_views, highlight_published,
                   replay_views, replay_published,
                   preview_views, preview_published,
                   analyse_video_id, analyse_title, analyse_channel, analyse_duration_sec,
                   analyse_views, analyse_published
            FROM match_highlights WHERE match_id = ?
            """,
            [match_id],
        ).fetchone()
    if not row:
        return None

    def _pack(vid, title, channel, dur, views, pub) -> dict[str, Any] | None:
        if not vid:
            return None
        vid_s = str(vid)
        return {
            "video_id": vid_s,
            "title": title or "",
            "channel": channel or "",
            "duration_sec": int(dur or 0),
            "view_count": int(views or 0),
            "published_at": str(pub or ""),
            "thumbnail_url": youtube_thumbnail_url(vid_s),
            "watch_url": youtube_watch_url(vid_s),
        }

    result: dict[str, Any] = {"match_id": row[0], "fetched_at": row[12]}
    hl = _pack(row[1], row[2], row[3], row[4], row[13], row[14])
    if hl:
        result["highlight"] = hl
    rp = _pack(row[5], row[6], row[7], row[8], row[15], row[16])
    if rp:
        result["replay"] = rp
    pv = _pack(row[9], row[10], row[11], 0, row[17], row[18])
    if pv:
        result["preview"] = pv
    if len(row) > 19:
        an = _pack(row[19], row[20], row[21], row[22], row[23], row[24])
        if an:
            result["analyse"] = an
    # Avant-match : tactique stockée dans colonnes replay si pas de rediff
    if pv and rp and not hl:
        result["tactique"] = rp
    if not any(k in result for k in ("highlight", "replay", "preview", "analyse", "tactique")):
        return None
    return result


def load_cached_highlight(match_id: str) -> dict[str, Any] | None:
    """Backward compat — returns highlight fields at top level if present."""
    cached = load_cached_match_videos(match_id)
    if not cached:
        return None
    hl = cached.get("highlight")
    if hl:
        return {
            "match_id": match_id,
            "video_id": hl["video_id"],
            "title": hl.get("title", ""),
            "channel": hl.get("channel", ""),
            "duration_sec": hl.get("duration_sec", 0),
            "fetched_at": cached.get("fetched_at"),
            **cached,
        }
    return cached


def _slot_db_fields(slot: dict[str, Any] | None) -> tuple:
    if not slot:
        return ("", "", "", 0, 0, "")
    return (
        slot.get("video_id") or "",
        slot.get("title", ""),
        slot.get("channel", ""),
        int(slot.get("duration_sec") or 0),
        int(slot.get("view_count") or 0),
        slot.get("published_at", "") or "",
    )


def save_match_videos_cache(match_id: str, videos: dict[str, Any]) -> None:
    hl = videos.get("highlight") or {}
    rp = videos.get("replay") or videos.get("tactique") or {}
    pv = videos.get("preview") or {}
    an = videos.get("analyse") or {}
    if videos.get("tactique") and not videos.get("replay") and not videos.get("highlight"):
        rp = videos["tactique"]
    h_vid, h_title, h_ch, h_dur, h_views, h_pub = _slot_db_fields(hl)
    r_vid, r_title, r_ch, r_dur, r_views, r_pub = _slot_db_fields(rp)
    p_vid, p_title, p_ch, _, p_views, p_pub = _slot_db_fields(pv)
    a_vid, a_title, a_ch, a_dur, a_views, a_pub = _slot_db_fields(an)
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO match_highlights (
                match_id, video_id, title, channel, duration_sec,
                replay_video_id, replay_title, replay_channel, replay_duration_sec,
                preview_video_id, preview_title, preview_channel, fetched_at,
                highlight_views, highlight_published,
                replay_views, replay_published,
                preview_views, preview_published,
                analyse_video_id, analyse_title, analyse_channel, analyse_duration_sec,
                analyse_views, analyse_published
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                match_id,
                h_vid, h_title, h_ch, h_dur,
                r_vid or None, r_title, r_ch, r_dur,
                p_vid or None, p_title, p_ch,
                datetime.now(timezone.utc),
                h_views, h_pub,
                r_views, r_pub,
                p_views, p_pub,
                a_vid or None, a_title, a_ch, a_dur,
                a_views, a_pub,
            ],
        )


def videos_cache_needs_refresh(
    videos: dict[str, Any] | None,
    *,
    finished: bool,
    home: str = "",
    away: str = "",
) -> bool:
    """True si cache vide, slots manquants ou titres hors sujet (ex. group preview)."""
    if not videos:
        return True

    def _slot_ok(key: str) -> bool:
        v = videos.get(key)
        if not v or not v.get("video_id"):
            return False
        if not (v.get("watch_url") or v.get("thumbnail_url")):
            return False
        title = str(v.get("title") or "").lower()
        if home and away and title:
            if ("group " in title or "groupe " in title or "pool " in title) and not _title_has_both_teams(title, home, away):
                return False
            if not finished and key in ("preview", "analyse", "tactique") and not _title_has_both_teams(title, home, away):
                return False
        return True

    if finished:
        return not (_slot_ok("highlight") and _slot_ok("replay"))
    return not (_slot_ok("preview") and _slot_ok("analyse") and _slot_ok("tactique"))


def fetch_match_videos(
    match_id: str,
    home: str,
    away: str,
    competition: str,
    match_date: str,
    *,
    finished: bool = True,
    force: bool = False,
) -> dict[str, Any] | None:
    cache_key = f"{match_id}|{int(finished)}"
    now = time.time()
    if not force:
        hit = _video_fetch_cache.get(cache_key)
        if hit and (now - hit[0]) < VIDEO_FETCH_CACHE_TTL_SEC:
            return hit[1]
        cached = load_cached_match_videos(match_id)
        if cached and not videos_cache_needs_refresh(cached, finished=finished, home=home, away=away):
            _video_fetch_cache[cache_key] = (now, cached)
            return cached
        if cached and videos_cache_needs_refresh(cached, finished=finished, home=home, away=away):
            force = True

    mode = "finished" if finished else "upcoming"
    found = search_match_videos(home, away, competition, match_date, mode=mode)
    if found.get("_error") in ("quota", "auth", "missing_api_key"):
        stale = load_cached_match_videos(match_id)
        _video_fetch_cache[cache_key] = (now, stale)
        return stale
    found = {k: v for k, v in found.items() if not str(k).startswith("_")}
    if not found:
        return load_cached_match_videos(match_id)

    existing = load_cached_match_videos(match_id) or {}
    merged = {
        "highlight": found.get("highlight") or existing.get("highlight"),
        "replay": found.get("replay") or existing.get("replay"),
        "preview": found.get("preview") or existing.get("preview"),
        "analyse": found.get("analyse") or existing.get("analyse"),
        "tactique": found.get("tactique") or existing.get("tactique"),
    }
    if any(merged.values()):
        save_match_videos_cache(match_id, merged)
    result = load_cached_match_videos(match_id)
    _video_fetch_cache[cache_key] = (now, result)
    return result


def fetch_highlight_for_match(
    match_id: str,
    home: str,
    away: str,
    competition: str,
    match_date: str,
    *,
    force: bool = False,
) -> dict[str, Any] | None:
    return fetch_match_videos(
        match_id, home, away, competition, match_date, finished=True, force=force,
    )
