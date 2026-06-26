"""CDM newsfeed — Google News RSS + DuckDB cache."""

from __future__ import annotations

import hashlib
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import httpx
import pandas as pd

from pollux_config import NEWS_CONFIG, get_settings
from pollux_data import DataStore, sync_log

_NS = {"atom": "http://www.w3.org/2005/Atom", "media": "http://search.yahoo.com/mrss/"}


def _article_id(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:20]


def _parse_rss_xml(text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(text)
    items: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = item.findtext("pubDate") or ""
        source = (item.findtext("source") or "").strip()
        thumb = ""
        for tag in ("media:thumbnail", "media:content", "enclosure"):
            el = item.find(tag)
            if el is not None and el.get("url"):
                thumb = el.get("url", "")
                break
        try:
            published = parsedate_to_datetime(pub) if pub else datetime.now(timezone.utc)
        except Exception:
            published = datetime.now(timezone.utc)
        if title and link:
            items.append({
                "article_id": _article_id(link),
                "title": title,
                "url": link,
                "source": source or "Google News",
                "published_at": published,
                "thumbnail_url": thumb,
            })
    return items


def fetch_google_news_rss(query: str, *, max_items: int = 20) -> list[dict[str, Any]]:
    cfg = NEWS_CONFIG
    url = cfg["google_rss_template"].format(q=quote_plus(query))
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            r = client.get(url, headers={"User-Agent": "PolluxBotCDM/2.1"})
            r.raise_for_status()
            items = _parse_rss_xml(r.text)
    except Exception as exc:
        sync_log("WARN", f"News RSS fetch failed: {exc}")
        return []
    return items[:max_items]


def fetch_newsapi_articles(query: str, *, max_items: int = 15) -> list[dict[str, Any]]:
    key = get_settings().newsapi_key
    if not key:
        return []
    try:
        with httpx.Client(timeout=15.0) as client:
            r = client.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": query,
                    "language": "fr",
                    "sortBy": "publishedAt",
                    "pageSize": max_items,
                    "apiKey": key,
                },
            )
            r.raise_for_status()
            data = r.json()
    except Exception as exc:
        sync_log("WARN", f"NewsAPI fetch failed: {exc}")
        return []
    out: list[dict[str, Any]] = []
    for art in data.get("articles", []):
        link = art.get("url", "")
        if not link:
            continue
        out.append({
            "article_id": _article_id(link),
            "title": art.get("title", ""),
            "url": link,
            "source": (art.get("source") or {}).get("name", "NewsAPI"),
            "published_at": art.get("publishedAt", ""),
            "thumbnail_url": art.get("urlToImage") or "",
        })
    return out


def filter_news_for_teams(
    articles: list[dict[str, Any]],
    teams: list[str],
    keywords: list[str] | None = None,
) -> list[dict[str, Any]]:
    kws = [k.lower() for k in (keywords or NEWS_CONFIG.get("default_keywords", []))]
    team_tokens = []
    for t in teams:
        team_tokens.extend(t.lower().split())
    filtered = []
    for a in articles:
        blob = f"{a.get('title', '')} {a.get('source', '')}".lower()
        if kws and not any(k in blob for k in kws):
            if not any(tok in blob for tok in team_tokens if len(tok) > 3):
                continue
        filtered.append(a)
    return filtered


def load_cached_news(scope_key: str, *, limit: int = 25) -> list[dict[str, Any]]:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        df = con.execute(
            """
            SELECT article_id, title, source, published_at, url, thumbnail_url
            FROM news_articles
            WHERE scope_key = ?
            ORDER BY published_at DESC
            LIMIT ?
            """,
            [scope_key, limit],
        ).df()
    if df.empty:
        return []
    return df.to_dict("records")


def save_news_cache(scope_key: str, articles: list[dict[str, Any]]) -> int:
    if not articles:
        return 0
    store = DataStore()
    store.init_schema()
    now = datetime.now(timezone.utc)
    rows = []
    for a in articles:
        rows.append({
            "article_id": a.get("article_id") or _article_id(a["url"]),
            "scope_key": scope_key,
            "title": a["title"],
            "source": a.get("source", ""),
            "published_at": a.get("published_at", now),
            "url": a["url"],
            "thumbnail_url": a.get("thumbnail_url", ""),
            "fetched_at": now,
        })
    with store.connection() as con:
        con.register("_news", __import__("pandas").DataFrame(rows))
        con.execute(
            """
            INSERT OR REPLACE INTO news_articles
            SELECT article_id, scope_key, title, source, published_at, url, thumbnail_url, fetched_at
            FROM _news
            """
        )
    return len(rows)


def get_last_news_sync(scope_key: str) -> datetime | None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        row = con.execute(
            "SELECT last_run FROM sync_cooldowns WHERE job_key = ?",
            [f"news_{scope_key}"],
        ).fetchone()
    if row and row[0]:
        return pd.Timestamp(row[0]).to_pydatetime()
    return None


def mark_news_sync(scope_key: str) -> None:
    store = DataStore()
    store.init_schema()
    with store.connection() as con:
        con.execute(
            """
            INSERT OR REPLACE INTO sync_cooldowns (job_key, last_run)
            VALUES (?, ?)
            """,
            [f"news_{scope_key}", datetime.now(timezone.utc)],
        )


def refresh_newsfeed(
    scope_key: str,
    teams: list[str],
    *,
    force: bool = False,
    cooldown_minutes: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch + cache news; respects cooldown unless force=True."""
    cooldown = cooldown_minutes or NEWS_CONFIG.get("cooldown_minutes", 45)
    last = get_last_news_sync(scope_key)
    if not force and last:
        import pandas as pd
        age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(last, tz="UTC")).total_seconds() / 60
        if age < cooldown:
            return load_cached_news(scope_key)

    keywords = NEWS_CONFIG.get("default_keywords", [])
    team_q = " OR ".join(f'"{t}"' for t in teams[:6]) if teams else ""
    query = f'({" OR ".join(keywords)}) {team_q}'.strip()
    articles = fetch_google_news_rss(query)
    if get_settings().newsapi_key:
        articles.extend(fetch_newsapi_articles(query))
    seen: set[str] = set()
    unique = []
    for a in articles:
        aid = a.get("article_id") or _article_id(a["url"])
        if aid in seen:
            continue
        seen.add(aid)
        unique.append(a)
    filtered = filter_news_for_teams(unique, teams, keywords)
    if filtered:
        save_news_cache(scope_key, filtered)
        mark_news_sync(scope_key)
    return load_cached_news(scope_key) or filtered
