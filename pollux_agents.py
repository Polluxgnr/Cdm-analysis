"""PolluxBot CDM — agents OpenRouter (explainer, post-mortem)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import BaseModel, Field

from pollux_config import get_settings
from pollux_data import DataStore, sync_log

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class GameScript(BaseModel):
    """Structured Game Script Explainer output."""

    tactical_summary: str
    weather_impact: str
    stakes_factor: str
    fatigue_factor: str = ""
    referee_factor: str = ""
    key_matchup: str = ""
    predicted_tempo: str = ""


class TacticalInsight(GameScript):
    """Alias for backward compatibility."""


class GoalscorerEdge(BaseModel):
    player_name: str
    model_prob: float
    market_prob: float
    edge_pct: float
    rationale: str


class PostMortemReview(BaseModel):
    match_id: str
    predicted_outcome: str
    actual_outcome: str
    brier_score: float
    diagnosis: str
    missed_signals: list[str] = Field(default_factory=list)
    lessons_learned: str = ""


def _openrouter_chat(
    messages: list[dict[str, str]],
    *,
    json_mode: bool = True,
    schema_hint: str | None = None,
) -> str:
    settings = get_settings()
    if not getattr(settings, "openrouter_api_key", ""):
        sync_log("WARN", "OPENROUTER_API_KEY manquant — réponse locale de secours")
        return "{}"

    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/polluxbot/cdm",
        "X-Title": "PolluxBot CDM",
    }
    sys_msg = "Réponds uniquement en JSON valide."
    if schema_hint:
        sys_msg += f" Schéma attendu: {schema_hint}"

    body: dict[str, Any] = {
        "model": settings.openrouter_model,
        "messages": [{"role": "system", "content": sys_msg}, *messages],
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(OPENROUTER_URL, headers=headers, json=body)
            if resp.status_code >= 400:
                sync_log(
                    "WARN",
                    f"OpenRouter failed: {resp.status_code} {resp.reason_phrase}",
                    {"status": resp.status_code, "body": (resp.text or "")[:400]},
                )
                return "{}"
            data = resp.json()
        return data["choices"][0]["message"]["content"]
    except Exception as exc:
        sync_log(
            "WARN",
            f"OpenRouter failed ({settings.openrouter_model}): {exc}",
            {"model": settings.openrouter_model},
        )
        return "{}"


def explain_match(context: dict[str, Any]) -> GameScript:
    """Game Script Explainer — SHAP, weather, stakes, fatigue, referee."""
    fallback = GameScript(
        tactical_summary=(
            f"PolluxBot projette {context.get('home_team')} favori léger "
            f"({context.get('prob_home', 0):.0%} W) avec Elo Δ {context.get('elo_diff', 0):+.0f}."
        ),
        weather_impact=str(context.get("weather", "Conditions neutres attendues.")),
        stakes_factor=str(context.get("stakes_summary", "Enjeux modérés.")),
        fatigue_factor=str(context.get("rest_differential", "Repos équilibré.")),
        referee_factor=str(context.get("referee_factor", "Arbitrage standard.")),
        key_matchup=f"{context.get('home_team')} attaque vs bloc {context.get('away_team')}.",
        predicted_tempo="Moyen-élevé si enjeux qualification.",
    )

    schema = GameScript.model_json_schema()
    prompt = {
        "role": "user",
        "content": (
            "Tu es analyste tactique Coupe du Monde. Produis un Game Script JSON.\n"
            f"Contexte match: {json.dumps(context, default=str)}"
        ),
    }
    raw = _openrouter_chat([prompt], schema_hint=json.dumps(schema.get("properties", {})))
    try:
        return GameScript.model_validate_json(raw)
    except Exception:
        return fallback


def reconcile_goalscorer(
    player_name: str,
    model_prob: float,
    market_prob: float,
) -> GoalscorerEdge:
    edge = model_prob - market_prob
    rationale = "Écart modèle/marché calculé localement."
    if edge > 0.05:
        rationale = f"EDGE VERT — modèle > marché de {edge:.1%} sur {player_name}."
    elif edge < -0.05:
        rationale = f"Marché plus agressif que le modèle ({edge:.1%})."
    return GoalscorerEdge(
        player_name=player_name,
        model_prob=model_prob,
        market_prob=market_prob,
        edge_pct=edge,
        rationale=rationale,
    )


def post_mortem_review(
    match_id: str,
    predicted: dict[str, Any],
    actual: dict[str, Any],
    metrics: dict[str, float],
    *,
    extra_context: dict[str, Any] | None = None,
) -> PostMortemReview:
    """Post-Mortem with optional LLM diagnosis for big misses."""
    brier = float(metrics.get("brier", 0))
    fallback = PostMortemReview(
        match_id=match_id,
        predicted_outcome=str(predicted.get("outcome", "?")),
        actual_outcome=str(actual.get("outcome", "?")),
        brier_score=brier,
        diagnosis="Résultat dans la bande de probabilité du modèle.",
        missed_signals=[],
        lessons_learned="Continuer à monitorer la calibration.",
    )
    if brier > 0.25:
        fallback.diagnosis = "Outlier — le modèle a sous-estimé la variance tactique."
        fallback.missed_signals = ["sharp_money", "fatigue", "stakes", "referee"]

    if brier > 0.2 and getattr(get_settings(), "openrouter_api_key", ""):
        schema = PostMortemReview.model_json_schema()
        ctx = {
            "match_id": match_id,
            "predicted": predicted,
            "actual": actual,
            "metrics": metrics,
            "extra": extra_context or {},
        }
        raw = _openrouter_chat(
            [{"role": "user", "content": f"Post-mortem diagnostic JSON:\n{json.dumps(ctx, default=str)}"}],
            schema_hint=json.dumps(schema.get("properties", {})),
        )
        try:
            parsed = PostMortemReview.model_validate_json(raw)
            fallback = parsed
        except Exception:
            pass

    store = DataStore()
    store.init_schema()
    entry = {
        "entry_id": str(uuid.uuid4())[:12],
        "created_at": datetime.now(timezone.utc),
        "agent_name": "post_mortem",
        "proposal_text": fallback.diagnosis,
        "context_json": json.dumps({
            "predicted": predicted,
            "actual": actual,
            "metrics": metrics,
            "missed_signals": fallback.missed_signals,
        }),
        "status": "logged",
    }
    import pandas as pd

    with store.connection() as con:
        con.register("_am", pd.DataFrame([entry]))
        con.execute("INSERT INTO agent_memory SELECT * FROM _am")
    return fallback


def fetch_agent_diagnosis(match_id: str) -> str | None:
    store = DataStore()
    with store.connection() as con:
        row = con.execute(
            """
            SELECT proposal_text FROM agent_memory
            WHERE agent_name = 'post_mortem' AND context_json LIKE ?
            ORDER BY created_at DESC LIMIT 1
            """,
            [f"%{match_id}%"],
        ).fetchone()
    return row[0] if row else None
