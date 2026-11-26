"""Optional local Ollama explanation assistant grounded strictly in structured outputs.

The assistant never alters ambulance assignments, routes, or hospital rankings,
and never uses paid/external LLM APIs. When Ollama is disabled or unavailable,
it returns a deterministic structured summary directly from the engine results.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import requests

from configs.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def generate_grounded_explanation(
    topic: str,
    structured_context: Dict[str, Any],
) -> Dict[str, str]:
    """Return an explanation grounded strictly in structured_context."""
    settings = get_settings()
    deterministic_summary = _deterministic_explanation(topic, structured_context)

    if not settings.ollama_enabled:
        return {
            "source": "deterministic_engine",
            "explanation": deterministic_summary,
        }

    prompt = (
        "You are an emergency mobility decision-support explainer. "
        "Explain ONLY the facts inside the JSON context below in 3 concise bullet points. "
        "Do NOT invent numbers, do NOT override decisions, and explicitly note simulated data.\n\n"
        f"Topic: {topic}\n"
        f"Context JSON:\n{json.dumps(structured_context, indent=2, default=str)}"
    )

    try:
        resp = requests.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=settings.ollama_timeout_seconds,
        )
        resp.raise_for_status()
        text = str(resp.json().get("response", "")).strip()
        if text:
            return {"source": f"ollama:{settings.ollama_model}", "explanation": text}
    except Exception as exc:
        logger.info("Ollama unavailable (%s); falling back to deterministic explanation.", exc)

    return {
        "source": "deterministic_engine_fallback",
        "explanation": deterministic_summary,
    }


def _deterministic_explanation(topic: str, ctx: Dict[str, Any]) -> str:
    if topic == "dispatch":
        return (
            f"Recommended unit **{ctx.get('ambulance_id')}** ({ctx.get('unit_type')}) with composite score "
            f"**{ctx.get('composite_score_100')}/100**. Estimated road ETA is **{ctx.get('estimated_travel_min')} min** "
            f"across **{ctx.get('road_distance_km')} km** (avg simulated congestion {ctx.get('route_avg_congestion')}). "
            f"Rationale: {ctx.get('explanation')}"
        )
    if topic == "hospital":
        return (
            f"Top hospital recommendation: **{ctx.get('name')}** (Trauma Level {ctx.get('trauma_level')}, "
            f"score **{ctx.get('composite_score_100')}/100**). Estimated transport time **{ctx.get('estimated_travel_min')} min**. "
            f"Simulated availability: {ctx.get('simulated_available_er_beds')} ER / "
            f"{ctx.get('simulated_available_icu_beds')} ICU beds. {ctx.get('disclaimer', '')}"
        )
    if topic == "route":
        return (
            f"Recommended **{ctx.get('strategy_name')}** (`{ctx.get('algorithm')}`): "
            f"**{ctx.get('distance_km')} km**, estimated **{ctx.get('estimated_travel_time_min')} min** "
            f"under **{ctx.get('congestion_label')}** simulated traffic ({ctx.get('traffic_congestion_pct')}%). "
            f"{ctx.get('comparison_note', 'Selected for lowest estimated traffic-adjusted travel time.')}"
        )
    if topic == "simulation":
        return (
            f"Simulated scenario **{ctx.get('scenario_name')}** across {ctx.get('num_incidents')} incidents: "
            f"optimized dispatch achieved **{ctx.get('optimized_avg_response_min')} min** avg response vs "
            f"**{ctx.get('baseline_avg_response_min')} min** baseline ({ctx.get('avg_time_saved_min')} min saved, "
            f"{ctx.get('pct_time_reduction')}% change). Results are simulated."
        )
    return json.dumps(ctx, default=str)
