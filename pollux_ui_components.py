"""Bloomberg-style HTML render helpers for Streamlit."""

from __future__ import annotations

import html as html_module
from datetime import datetime
from typing import Any

import pandas as pd

from pollux_config import UI_THEME, default_formation_for_team, team_iso_code
from pollux_data import WC2026_KO_OUTLOOK, WC2026_OFFICIAL_GROUPS
from pollux_media import format_duration, format_view_count, youtube_search_url, youtube_thumbnail_url, youtube_watch_url

T = UI_THEME


def render_ticker_html(items: list[str]) -> str:
    if not items:
        return ""
    text = "  ·  ".join(items) + "  ·  " + "  ·  ".join(items)
    return (
        f'<div class="bb-ticker-wrap"><div class="bb-ticker">'
        f'<span class="bb-ticker-label">LIVE</span>{text}</div></div>'
    )


def render_news_card_html(article: dict[str, Any]) -> str:
    pub = article.get("published_at", "")
    if pub:
        try:
            pub = pd.Timestamp(pub).strftime("%d %b %H:%M")
        except Exception:
            pub = str(pub)[:16]
    thumb = article.get("thumbnail_url") or ""
    thumb_html = (
        f'<img src="{thumb}" style="width:72px;height:48px;object-fit:cover;border-radius:2px;margin-right:10px" />'
        if thumb else ""
    )
    return (
        f'<a class="news-card" href="{article["url"]}" target="_blank" rel="noopener">'
        f'<div style="display:flex;align-items:flex-start">'
        f"{thumb_html}"
        f'<div><div class="news-title">{article.get("title", "")}</div>'
        f'<div class="news-meta"><span class="news-source">{article.get("source", "")}</span>'
        f' · <span class="news-time">{pub}</span></div>'
        f'<div class="news-link">Lire l\'article ↗</div></div></div></a>'
    )


def render_newsfeed_html(articles: list[dict[str, Any]]) -> str:
    if not articles:
        return '<div class="news-empty">Aucune actu en cache — sync arrière-plan sous 45 min.</div>'
    return "".join(render_news_card_html(a) for a in articles[:20])


def filter_articles(
    articles: list[dict[str, Any]],
    *,
    team: str = "",
    player: str = "",
) -> list[dict[str, Any]]:
    """Filtre léger titre + résumé."""
    out = list(articles)
    if team and team.strip().lower() not in ("toutes", "all", ""):
        t = team.strip().lower()
        out = [
            a for a in out
            if t in str(a.get("title", "")).lower()
            or t in str(a.get("summary", "")).lower()
            or t in str(a.get("source", "")).lower()
        ]
    if player and player.strip():
        p = player.strip().lower()
        out = [
            a for a in out
            if p in str(a.get("title", "")).lower()
            or p in str(a.get("summary", "")).lower()
        ]
    return out


def render_newsfeed_filtered_html(
    articles: list[dict[str, Any]],
    *,
    team: str = "",
    player: str = "",
) -> str:
    filtered = filter_articles(articles, team=team, player=player)
    if not filtered:
        return (
            '<div class="news-empty">Aucun article pour ce filtre — '
            "élargis la recherche ou attends la prochaine sync.</div>"
        )
    header = ""
    if team or player:
        bits = []
        if team and team.lower() not in ("toutes", "all"):
            bits.append(f"équipe <b>{team}</b>")
        if player:
            bits.append(f"joueur <b>{player}</b>")
        header = (
            f'<div class="news-filter-hint">Filtre actif : {" · ".join(bits)} '
            f"— {len(filtered)} article(s)</div>"
        )
    return header + render_newsfeed_html(filtered)


def _short_team(name: str, max_len: int = 11) -> str:
    n = str(name).strip()
    return n if len(n) <= max_len else n[: max_len - 1] + "…"


def _flag_img_html(team: str, size: int = 16) -> str:
    iso = team_iso_code(team)
    if not iso:
        return '<span class="cdm-flag-fallback">🏳</span>'
    h = max(10, int(size * 0.72))
    return (
        f'<img class="cdm-flag" src="https://flagcdn.com/w20/{iso.lower()}.png" '
        f'width="{size}" height="{h}" alt="" loading="lazy" '
        f'onerror="this.outerHTML=\'🏳\'"/>'
    )


def _team_cell(team: str, *, formation: str = "") -> str:
    fmt = f'<span class="cdm-fmt">{formation}</span>' if formation else ""
    return (
        f'<span class="cdm-team-cell">{_flag_img_html(team)}'
        f'<span class="cdm-team-nm">{html_module.escape(_short_team(team, 14))}</span>{fmt}</span>'
    )


def render_cdm_competition_html(
    pool_tree: list[dict[str, Any]],
    probs: dict[str, tuple[float, float, float]],
    *,
    selected_mid: str | None = None,
) -> str:
    """Grille 12 groupes — drapeaux, compositions, scores & probas."""
    if not pool_tree:
        return '<div class="cdm-comp-empty">Aucun groupe CDM en base.</div>'
    cards: list[str] = []
    for pool_data in sorted(pool_tree, key=lambda p: str(p.get("pool", ""))):
        pool = pool_data["pool"]
        team_lines = "".join(
            f'<div class="cdm-team-row rank-{i + 1}">'
            f'{_team_cell(tr["team"], formation=default_formation_for_team(tr["team"]))}'
            f'<span class="meta">{tr["points"]} pts · Q {tr["p_qualify"]:.0%} · '
            f'1er {tr["p_win_group"]:.0%}</span></div>'
            for i, tr in enumerate(pool_data.get("teams", []))
        )
        fx_lines: list[str] = []
        for fx in pool_data.get("fixtures", []):
            mid = str(fx.get("match_id", ""))
            sel = " sel" if selected_mid and mid == selected_mid else ""
            done = bool(fx.get("finished"))
            if done:
                mid_cell = f'<span class="sc">{html_module.escape(str(fx.get("score", "—")))}</span>'
            else:
                pr = probs.get(mid)
                if pr:
                    mid_cell = (
                        f'<span class="pr" title="H·N·A">'
                        f'{pr[0]:.0%}·{pr[1]:.0%}·{pr[2]:.0%}</span>'
                    )
                else:
                    mid_cell = '<span class="pr">—</span>'
            fx_lines.append(
                f'<div class="cdm-fx{sel}" data-mid="{html_module.escape(mid)}">'
                f'<span class="t">{_flag_img_html(fx["home"], size=12)}'
                f'{html_module.escape(_short_team(fx["home"], 10))}</span>'
                f'{mid_cell}'
                f'<span class="t r">{html_module.escape(_short_team(fx["away"], 10))}'
                f'{_flag_img_html(fx["away"], size=12)}</span>'
                f'<span class="dt">{html_module.escape(str(fx.get("date", ""))[5:])}</span></div>'
            )
        official = WC2026_OFFICIAL_GROUPS.get(str(pool), ())
        off_txt = " · ".join(_short_team(t, 8) for t in official[:4]) if official else ""
        cards.append(
            f'<div class="cdm-group-card">'
            f'<div class="cdm-group-head">GROUPE {pool} · '
            f'{pool_data.get("n_played", 0)}/{pool_data.get("n_total", 0)}</div>'
            f'{team_lines}'
            f'<div class="cdm-fx-list">{"".join(fx_lines)}</div>'
            f'<div class="cdm-group-foot">{html_module.escape(off_txt)}</div></div>'
        )
    return (
        '<div class="cdm-comp-wrap">'
        '<div class="cdm-comp-hint">Clique <b>Analyser</b> sous un match pour la fiche complète · '
        'probas H·N·A sur les matchs à venir</div>'
        f'<div class="cdm-groups-grid">{"".join(cards)}</div></div>'
    )


def render_cdm_pools_path_html(
    pool_tree: list[dict[str, Any]],
    *,
    highlight_teams: tuple[str, ...] = (),
) -> str:
    """Arbre poules → R32 : classement actuel + adversaire probable selon le tirage FIFA."""
    if not pool_tree:
        return ""
    hl = {t.lower() for t in highlight_teams if t}
    rows: list[str] = []
    for pd_ in sorted(pool_tree, key=lambda p: str(p.get("pool", ""))):
        pool = str(pd_.get("pool", "?"))
        teams = pd_.get("teams") or []
        if not teams:
            continue
        leader = str(teams[0].get("team", ""))
        runner = str(teams[1].get("team", "")) if len(teams) > 1 else ""
        ko = WC2026_KO_OUTLOOK.get(pool, {})
        r32_1 = ko.get("1st", "—")
        r32_2 = ko.get("2nd", "—")
        hl_css = " cdm-path-hl" if leader.lower() in hl or runner.lower() in hl else ""
        rows.append(
            f'<div class="cdm-path-card{hl_css}">'
            f'<div class="cdm-path-head">GROUPE {pool}</div>'
            f'<div class="cdm-path-row">'
            f'{_team_cell(leader)}<span class="cdm-path-pct">Q {teams[0].get("p_qualify", 0):.0%}</span></div>'
            f'<div class="cdm-path-ko">1er → {html_module.escape(r32_1)}</div>'
            f'<div class="cdm-path-row sub">'
            f'{_team_cell(runner)}<span class="cdm-path-pct">Q {teams[1].get("p_qualify", 0):.0%}</span></div>'
            f'<div class="cdm-path-ko">2e → {html_module.escape(r32_2)}</div>'
            f"</div>"
        )
    return (
        '<div class="cdm-pools-path">'
        '<div class="cdm-pools-path-title">POULES → HUITIÈMES DE FINALE (tirage FIFA 2026)</div>'
        f'<div class="cdm-pools-path-grid">{"".join(rows)}</div></div>'
    )


def render_track_record_trophy_html(row: pd.Series, rank: int) -> str:
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, "🏅")
    edge = row.get("edge_pct")
    edge_txt = f" · edge {edge:+.1%}" if edge is not None and pd.notna(edge) else ""
    return (
        f'<div class="trophy-card">'
        f'<div class="trophy-rank">{medal} #{rank}</div>'
        f'<div class="trophy-match">{row.get("match_label", "")}</div>'
        f'<div class="trophy-score">Score <b>{row.get("score_label", "")}</b> · '
        f'Pick <b>{row.get("predicted_pick", row.get("predicted_outcome", ""))}</b> '
        f'{"✅" if row.get("hit") else "❌"}</div>'
        f'<div class="trophy-meta">Brier {row.get("brier_score", 0):.3f}{edge_txt}</div>'
        f"</div>"
    )


def render_mvp_card_html(mvp: dict[str, Any], team: str) -> str:
    if not mvp:
        return ""
    return (
        f'<div class="mvp-card">'
        f'<div class="mvp-team">{team}</div>'
        f'<div class="mvp-player">{mvp["player"]}</div>'
        f'<div class="mvp-stats">'
        f'xG/90 <b>{mvp["xg_per90"]:.2f}</b> · '
        f'xA/90 <b>{mvp.get("xa_per90", 0):.2f}</b> · '
        f'P(jouer) <b>{mvp["p_play"]:.0%}</b>'
        f"</div></div>"
    )


def render_bar_chart_html(
    series: pd.Series,
    *,
    value_fmt: str = "{:.3f}",
    highlight: str | None = None,
) -> str:
    """Horizontal bar chart — no pyarrow."""
    if series.empty:
        return ""
    max_v = float(series.max()) or 1.0
    rows = []
    for name, val in series.items():
        pct = float(val) / max_v * 100
        is_hi = highlight and str(name) == highlight
        color = T["gold"] if is_hi else T["accent"]
        rows.append(
            f'<div style="margin:6px 0">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#94a3b8;margin-bottom:2px">'
            f'<span style="color:{"#fbbf24" if is_hi else "#e2e8f0"};font-weight:{"700" if is_hi else "500"}">{name}</span>'
            f'<span style="font-family:IBM Plex Mono,monospace">{value_fmt.format(float(val))}</span></div>'
            f'<div style="background:#1e293b;border-radius:2px;height:10px;overflow:hidden">'
            f'<div style="width:{pct:.1f}%;background:{color};height:100%;border-radius:2px"></div></div></div>'
        )
    return f'<div class="bar-chart-html">{"".join(rows)}</div>'


def render_line_chart_html(
    df: pd.DataFrame,
    columns: list[str],
    *,
    height: int = 200,
) -> str:
    """Minimal multi-series SVG line chart — no pyarrow."""
    if df.empty or not columns:
        return ""
    w, h = 480, height
    pad = 28
    n = len(df)
    if n < 2:
        return ""
    colors = [T["gold"], T["accent"], T["green"]]
    lines_svg = []
    for ci, col in enumerate(columns[:3]):
        if col not in df.columns:
            continue
        vals = df[col].astype(float).tolist()
        vmin, vmax = min(vals), max(vals)
        span = max(vmax - vmin, 1e-6)
        pts = []
        for i, v in enumerate(vals):
            x = pad + (w - 2 * pad) * i / max(n - 1, 1)
            y = h - pad - (h - 2 * pad) * (v - vmin) / span
            pts.append(f"{x:.1f},{y:.1f}")
        color = colors[ci % len(colors)]
        lines_svg.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:{w}px;height:{height}px">'
        f'{"".join(lines_svg)}</svg>'
    )


def render_radar_table_html(
    home_label: str,
    away_label: str,
    home_metrics: dict[str, float],
    away_metrics: dict[str, float],
) -> str:
    labels = {
        "attack": "Attaque", "defense": "Défense", "form": "Forme",
        "discipline": "Discipline", "rest": "Repos", "possession": "Possession",
    }
    rows = ""
    for k, lbl in labels.items():
        hv = home_metrics.get(k, 0.5)
        av = away_metrics.get(k, 0.5)
        rows += (
            f"<tr><td>{lbl}</td>"
            f'<td style="color:{T["gold"]};font-weight:600">{hv:.0%}</td>'
            f'<td style="color:{T["accent"]};font-weight:600">{av:.0%}</td></tr>'
        )
    return (
        f'<table class="bloomberg-table" style="margin-top:0.5rem">'
        f"<thead><tr><th>Axe</th><th>{home_label[:14]}</th><th>{away_label[:14]}</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _format_pub_date(raw: str) -> str:
    if not raw:
        return ""
    try:
        return pd.Timestamp(raw).strftime("%d %b %Y")
    except Exception:
        return str(raw)[:10]


def render_youtube_thumbnail_card(vid: dict[str, Any], *, label: str = "") -> str:
    """Miniature cliquable + métadonnées (durée, vues, date)."""
    video_id = vid.get("video_id", "")
    if not video_id:
        return ""
    thumb = vid.get("thumbnail_url") or youtube_thumbnail_url(video_id)
    watch = vid.get("watch_url") or youtube_watch_url(video_id)
    title = str(vid.get("title", ""))[:72]
    ch = str(vid.get("channel", ""))[:32]
    dur = format_duration(int(vid.get("duration_sec") or 0))
    views = format_view_count(vid.get("view_count"))
    pub = _format_pub_date(str(vid.get("published_at", "")))
    meta_bits = [x for x in (dur, views, pub) if x and x != "—"]
    meta = " · ".join(meta_bits)
    lbl = f'<div style="color:#f59e0b;font-size:0.62rem;letter-spacing:0.08em;margin-bottom:0.2rem">{label.upper()}</div>' if label else ""
    return (
        f'<a class="yt-thumb-card" href="{watch}" target="_blank" rel="noopener" '
        f'style="display:block;text-decoration:none;color:inherit">'
        f"{lbl}"
        f'<div style="position:relative;border-radius:6px;overflow:hidden;background:#0f172a">'
        f'<img src="{thumb}" alt="" loading="lazy" '
        f'style="width:100%;aspect-ratio:16/9;object-fit:cover;display:block" />'
        f'<span style="position:absolute;bottom:4px;right:4px;background:rgba(0,0,0,.82);'
        f'color:#fff;font-size:0.58rem;padding:1px 5px;border-radius:3px">{dur}</span></div>'
        f'<div style="font-size:0.65rem;color:#e2e8f0;margin-top:0.25rem;line-height:1.25">{title}</div>'
        f'<div style="font-size:0.58rem;color:#64748b;margin-top:0.1rem">{ch}</div>'
        f'<div style="font-size:0.58rem;color:#94a3b8">{meta}</div>'
        f"</a>"
    )


def render_youtube_embed_html(video_id: str, title: str = "", *, height: int = 300) -> str:
    return (
        f'<div class="yt-embed-wrap">'
        f'<iframe width="100%" height="{height}" src="https://www.youtube.com/embed/{video_id}" '
        f'title="{title}" frameborder="0" allowfullscreen '
        f'style="border-radius:4px"></iframe></div>'
    )


def render_match_videos_block(
    videos: dict[str, Any] | None,
    *,
    home: str,
    away: str,
    competition: str,
    finished: bool,
    loading: bool = False,
    has_api_key: bool = True,
) -> str:
    """Grille compacte — miniatures + URLs précises YouTube."""
    vids = videos or {}
    if finished:
        slots: list[tuple[str, dict | None, str]] = [
            ("Highlights", vids.get("highlight"), "highlights"),
            ("Rediffusion", vids.get("replay"), "replay"),
            ("Analyse", vids.get("analyse") or vids.get("preview"), "preview"),
        ]
        title = "🎬 Après-match"
    else:
        slots = [
            ("Preview", vids.get("preview"), "preview"),
            ("Analyse", vids.get("analyse"), "preview"),
            ("Tactique", vids.get("tactique"), "replay"),
        ]
        title = "🎬 Avant-match"

    parts: list[str] = [
        '<div class="panel" style="margin-top:0">',
        f'<div class="panel-title">{title}</div>',
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px">',
    ]
    for label, vid, kind in slots:
        parts.append("<div>")
        if vid and vid.get("video_id"):
            parts.append(render_youtube_thumbnail_card(vid, label=label))
        else:
            url = youtube_search_url(home, away, competition, kind=kind)
            parts.append(
                render_youtube_placeholder_card(
                    home, away, competition, kind=kind, label=label,
                )
            )
        parts.append("</div>")
    parts.append("</div></div>")
    return "".join(parts)


def render_cdm_knockout_bracket_html(
    *,
    pool_tree: list[dict] | None = None,
    highlight_teams: tuple[str, ...] = (),
) -> str:
    """Schéma phase finale — croisements pools (CDM 2026, 12 groupes → 32)."""
    hl = {t.lower() for t in highlight_teams if t}

    def _slot(label: str, team: str = "", *, empty: bool = False) -> str:
        css = "brk-slot"
        if team and team.lower() in hl:
            css += " brk-hl"
        if empty and not team:
            css += " brk-empty"
        inner = html_module.escape(team) if team else label
        return f'<div class="{css}">{inner}</div>'

    # R32 templates (FIFA 2026 — 12 groupes)
    west_r32 = [
        ("2A", "2B"), ("1E", "3e"), ("1F", "2C"), ("1C", "2F"),
        ("1B", "3e"), ("2E", "2G"),
    ]
    east_r32 = [
        ("1D", "3e"), ("1G", "3e"), ("2H", "2J"), ("1I", "2K"),
        ("1J", "2I"), ("1K", "2L"),
    ]

    leaders: dict[str, str] = {}
    if pool_tree:
        for pd_ in pool_tree:
            pool = str(pd_.get("pool", ""))
            teams = pd_.get("teams") or []
            if teams:
                leaders[f"1{pool}"] = str(teams[0].get("team", ""))
                if len(teams) > 1:
                    leaders[f"2{pool}"] = str(teams[1].get("team", ""))

    def _resolve(code: str) -> str:
        return leaders.get(code, "")

    l_cells = "".join(
        _slot(f"{a} vs {b}", f"{_resolve(a)} vs {_resolve(b)}" if _resolve(a) or _resolve(b) else "", empty=True)
        for a, b in west_r32
    )
    r_cells = "".join(
        _slot(f"{a} vs {b}", f"{_resolve(a)} vs {_resolve(b)}" if _resolve(a) or _resolve(b) else "", empty=True)
        for a, b in east_r32
    )

    # Futurs adversaires probables (1ers / 2e groupes)
    outlook = ""
    if pool_tree and highlight_teams:
        lines = []
        for t in highlight_teams:
            for pd_ in pool_tree:
                for tr in pd_.get("teams", []):
                    if str(tr.get("team", "")).lower() != t.lower():
                        continue
                    pool = pd_.get("pool", "?")
                    rank = "1er" if tr == pd_["teams"][0] else "2e"
                    ko = WC2026_KO_OUTLOOK.get(str(pool), {})
                    r32 = ko.get("1st" if rank == "1er" else "2nd", "—")
                    lines.append(f"<b>{t}</b> ({rank} grp {pool}) → R32 : {r32}")
        if lines:
            outlook = (
                '<div class="cdm-ko-outlook">'
                + "".join(f'<div class="cdm-ko-outlook-row">{ln}</div>' for ln in lines[:6])
                + "</div>"
            )

    return (
        '<div class="cdm-ko-bracket">'
        '<div class="cdm-ko-title">PHASE FINALE — 32 équipes</div>'
        '<div class="cdm-ko-sub">12×1er + 12×2e + 8 meilleurs 3e → 1/16 · 1/8 · 1/4 · 1/2 · FINALE</div>'
        f'{outlook}'
        '<div class="cdm-ko-grid">'
        f'<div class="cdm-ko-col"><div class="cdm-ko-head">Bracket OUEST (A–F)</div>'
        f'{l_cells}'
        '<div class="brk-slot brk-empty">1/8 · · ·</div>'
        '<div class="brk-slot brk-empty">1/4 · · ·</div>'
        '<div class="brk-slot brk-empty">1/2 · · ·</div></div>'
        '<div class="cdm-ko-mid">🏆<br>FINALE<br><span style="font-size:0.65rem;color:#64748b">'
        'cases vides = à déterminer</span></div>'
        f'<div class="cdm-ko-col"><div class="cdm-ko-head">Bracket EST (G–L)</div>'
        f'{r_cells}'
        '<div class="brk-slot brk-empty">1/8 · · ·</div>'
        '<div class="brk-slot brk-empty">1/4 · · ·</div>'
        '<div class="brk-slot brk-empty">1/2 · · ·</div></div>'
        "</div>"
        '<div class="cdm-ko-note">France / Norvège (grp I) → bracket EST · '
        'mise à jour auto quand les scores sont synchronisés</div>'
        "</div>"
    )


def _prob_heat_color(prob: float) -> str:
    """Couleur heatmap — vert = favori, rouge = outsider."""
    if prob >= 0.70:
        return "#15803d"
    if prob >= 0.40:
        return "#2563eb"
    if prob >= 0.15:
        return "#d97706"
    return "#dc2626"


def _render_pro_matchup_html(m: dict[str, Any], *, highlight: set[str]) -> str:
    """Une confrontation R32 avec barre de progression et probas."""
    ta = m.get("team_a") or ""
    tb = m.get("team_b") or ""
    la = html_module.escape(str(m.get("label_a", "—")))
    lb = html_module.escape(str(m.get("label_b", "—")))
    pa = float(m.get("prob_a") or 0)
    pb = float(m.get("prob_b") or 0)
    p_win_a = m.get("prob_a_wins")
    p_win_b = m.get("prob_b_wins")
    pend_a = bool(m.get("pending_a"))
    pend_b = bool(m.get("pending_b"))
    hl_a = " pro-brk-hl" if ta and ta.lower() in highlight else ""
    hl_b = " pro-brk-hl" if tb and tb.lower() in highlight else ""
    dim_a = " pro-brk-pending" if pend_a or not ta else ""
    dim_b = " pro-brk-pending" if pend_b or not tb else ""

    bar_pct = 50.0
    if p_win_a is not None:
        bar_pct = float(p_win_a) * 100.0
    elif pa + pb > 0:
        bar_pct = pa / (pa + pb) * 100.0

    def _slot_prob_txt(team: str, slot_p: float, win_p: float | None) -> str:
        bits = []
        if team and slot_p > 0:
            bits.append(f"{slot_p:.0%}")
        if win_p is not None and team:
            bits.append(f"win {win_p:.0%}")
        return f'<span class="pro-brk-pct">{bits[0]}</span>' if bits else ""

    code_lbl = html_module.escape(f"{m.get('code_a', '')} vs {m.get('code_b', '')}")
    return (
        f'<div class="pro-brk-match">'
        f'<div class="pro-brk-codes">{code_lbl}</div>'
        f'<div class="pro-brk-row{dim_a}{hl_a}">'
        f'<span class="pro-brk-team" style="border-left-color:{_prob_heat_color(pa if ta else 0.1)}">{la}</span>'
        f'{_slot_prob_txt(ta, pa, p_win_a)}'
        f'</div>'
        f'<div class="pro-brk-bar-wrap">'
        f'<div class="pro-brk-bar-a" style="width:{bar_pct:.1f}%"></div>'
        f'<div class="pro-brk-bar-b" style="width:{100 - bar_pct:.1f}%"></div>'
        f'</div>'
        f'<div class="pro-brk-row{dim_b}{hl_b}">'
        f'<span class="pro-brk-team" style="border-left-color:{_prob_heat_color(pb if tb else 0.1)}">{lb}</span>'
        f'{_slot_prob_txt(tb, pb, p_win_b)}'
        f'</div>'
        f'</div>'
    )


def render_pro_bracket_diagnostics(diag: dict[str, Any]) -> str:
    """Console diagnostic bracket (Σ qualif, orphelins)."""
    s = float(diag.get("expected_qualifiers_sum", 0))
    orphans = int(diag.get("orphan_nodes", 0))
    ok = bool(diag.get("ok"))
    color = "#22c55e" if ok else "#f59e0b"
    return (
        f'<div class="pro-brk-diag">'
        f'<span style="color:{color}">●</span> '
        f'Somme prob. qualifiés = <b>{s:.1f}</b> (cible 32) · '
        f'Nœuds orphelins = <b>{orphans}</b> · '
        f'{diag.get("n_sims", "—")} sims MC'
        f'</div>'
    )


def render_pro_bracket(
    bracket_state: dict[str, Any],
    *,
    wc_groups: dict[str, str] | None = None,
    highlight_teams: tuple[str, ...] = (),
    round_key: str = "R32",
) -> str:
    """Bracket pro — grille hiérarchique OUEST | FINALE | EST avec heatmap probas."""
    hl = {t.lower() for t in highlight_teams if t}
    rounds = bracket_state.get("rounds") or {}
    r32 = rounds.get(round_key) or {}
    west = r32.get("west") or []
    east = r32.get("east") or []
    n_sims = bracket_state.get("n_sims", 800)
    threshold = bracket_state.get("qual_threshold", 0.05)

    west_html = "".join(_render_pro_matchup_html(m, highlight=hl) for m in west)
    east_html = "".join(_render_pro_matchup_html(m, highlight=hl) for m in east)

    outlook = ""
    if highlight_teams and bracket_state.get("slot_probs"):
        from pollux_tournament import get_potential_opponents

        lines = []
        for t in highlight_teams[:4]:
            opps = get_potential_opponents(
                t, bracket_state, wc_groups or {}, level="R32",
            )
            if opps:
                top = ", ".join(
                    f'{html_module.escape(o["opponent"])} ({o["probability"]:.0%})'
                    for o in opps[:3]
                )
                lines.append(
                    f'<div class="pro-brk-outlook-row">'
                    f'<b>{html_module.escape(t)}</b> → R32 probable : {top}</div>'
                )
        if lines:
            outlook = '<div class="pro-brk-outlook">' + "".join(lines) + "</div>"

    diag = bracket_state.get("diagnostics") or {}
    diag_html = render_pro_bracket_diagnostics(diag) if diag else ""

    return (
        '<div class="pro-brk-wrap">'
        '<div class="pro-brk-title">PHASE FINALE — 1/16 DE FINALE</div>'
        f'<div class="pro-brk-sub">{n_sims} simulations MC · seuil affichage {threshold:.0%}</div>'
        f'{diag_html}'
        f'{outlook}'
        '<div class="pro-brk-grid">'
        f'<div class="pro-brk-col"><div class="pro-brk-head">Bracket OUEST (A–F)</div>{west_html or "<div class=\'pro-brk-empty\'>Aucun slot significatif</div>"}</div>'
        '<div class="pro-brk-mid"><div class="pro-brk-trophy">🏆</div>'
        '<div class="pro-brk-mid-lbl">1/8 · 1/4 · 1/2</div>'
        '<div class="pro-brk-mid-hint">Drill-down par onglet</div></div>'
        f'<div class="pro-brk-col"><div class="pro-brk-head">Bracket EST (G–L)</div>{east_html or "<div class=\'pro-brk-empty\'>Aucun slot significatif</div>"}</div>'
        '</div>'
        '<div class="pro-brk-legend">'
        '<span style="color:#15803d">■</span> &gt;70% · '
        '<span style="color:#2563eb">■</span> 40–70% · '
        '<span style="color:#d97706">■</span> 15–40% · '
        '<span style="color:#dc2626">■</span> &lt;15%'
        '</div>'
        '</div>'
    )


def render_youtube_placeholder_card(
    home: str,
    away: str,
    competition: str,
    *,
    kind: str = "highlights",
    label: str = "",
) -> str:
    """Miniature générique cliquable — jamais de bloc vide."""
    url = youtube_search_url(home, away, competition, kind=kind)
    lbl = (
        f'<div style="color:#f59e0b;font-size:0.62rem;letter-spacing:0.08em;margin-bottom:0.2rem">'
        f"{label.upper()}</div>"
        if label
        else ""
    )
    title = html_module.escape(f"{home} vs {away}")
    return (
        f'<a class="yt-thumb-card yt-placeholder" href="{url}" target="_blank" rel="noopener" '
        f'style="display:block;text-decoration:none;color:inherit;opacity:0.92">'
        f"{lbl}"
        f'<div style="position:relative;border-radius:6px;overflow:hidden;background:linear-gradient(135deg,#0f172a,#1e293b);'
        f'aspect-ratio:16/9;display:flex;align-items:center;justify-content:center;border:1px dashed #334155">'
        f'<span style="font-size:2rem;opacity:0.45">▶</span></div>'
        f'<div style="font-size:0.65rem;color:#94a3b8;margin-top:0.25rem">{title}</div>'
        f'<div style="font-size:0.58rem;color:#3b82f6">Recherche YouTube ↗</div>'
        f"</a>"
    )


def render_wc_history_html(editions: list[dict]) -> str:
    rows = []
    for e in editions:
        rows.append(
            f'<div class="wc-hist-row">'
            f'<span class="wc-hist-year">{e["year"]}</span>'
            f'<span class="wc-hist-winner">🏆 {html_module.escape(str(e["winner"]))}</span>'
            f'<span class="wc-hist-meta">{html_module.escape(str(e["runner_up"]))} · '
            f'{html_module.escape(str(e["score"]))} · {e.get("host", "")} · '
            f'{e.get("goals", "—")} buts</span></div>'
        )
    return f'<div class="wc-hist-wrap">{"".join(rows)}</div>'


def render_fund_performance_html(stats: dict[str, Any]) -> str:
    roi = stats.get("roi", 0)
    color = T["green"] if roi >= 0 else T["red"]
    return (
        f'<div class="fund-widget">'
        f'<div class="fund-title">Performance simulée (Kelly ¼)</div>'
        f'<div class="fund-roi" style="color:{color}">{roi:+.1%}</div>'
        f'<div class="fund-meta">'
        f'{stats.get("n_bets", 0)} paris · win {stats.get("win_rate", 0):.0%} · '
        f'Sharpe ~{stats.get("sharpe", 0):.2f} · bankroll {stats.get("final_bankroll", 0):.0f}€'
        f'</div>'
        f'<div class="fund-disclaimer">Simulation rétroactive — pas un conseil de pari.</div>'
        f"</div>"
    )


def render_blind_replay_html(
    kickoff: dict[str, Any],
    today: dict[str, Any] | None,
    actual: str,
    score: str,
) -> str:
    k = kickoff
    lines = [
        f"<b>Prédiction au KO (strict)</b> — H {k['prob_home']:.0%} / D {k['prob_draw']:.0%} / A {k['prob_away']:.0%} "
        f"→ pick <b>{k['predicted_outcome']}</b>",
        f"<b>Résultat réel</b> — {score} ({actual})",
    ]
    if today:
        lines.append(
            f"<b>Modèle aujourd'hui (historique complet)</b> — "
            f"H {today['prob_home']:.0%} / D {today['prob_draw']:.0%} / A {today['prob_away']:.0%}"
        )
    return '<div class="blind-replay">' + "<br>".join(lines) + "</div>"
