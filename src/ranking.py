"""
Ranking strategies for itineraries.

S1: constraint-based baseline (assumes generator already enforces hard constraints)
    - sort by total_cost asc, then total_travel_time_hr asc

S2: structured multi-factor weighted scoring over cost, travel time, preference_match
    - uses normalized inverted cost/time (higher is better)
    - stores per-itinerary S2 components for transparency

S3: implemented in src.system3 as an Ollama-grounded itinerary generator
    that selects from feasible local dataset candidates
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple


def rank_s1(itineraries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranked = sorted(itineraries, key=lambda x: (x["total_cost"], x["total_travel_time_hr"]))
    for i, it in enumerate(ranked, start=1):
        it["rank_s1"] = i
    return ranked


def _norm_inverted(values: List[float]) -> List[float]:
    """Normalize so that higher is better; maps min->1 when inverted? Actually (max-x)/(max-min)."""
    if not values:
        return []
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        return [1.0 for _ in values]
    return [(vmax - v) / (vmax - vmin) for v in values]


def rank_s2(
    itineraries: List[Dict[str, Any]],
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> List[Dict[str, Any]]:
    w_cost, w_time, w_pref = weights

    costs = [float(it["total_cost"]) for it in itineraries]
    times = [float(it["total_travel_time_hr"]) for it in itineraries]
    prefs = [float(it.get("preference_match", 0.0)) for it in itineraries]

    norm_cost = _norm_inverted(costs)
    norm_time = _norm_inverted(times)

    scored: List[Dict[str, Any]] = []
    for it, nc, nt, pm in zip(itineraries, norm_cost, norm_time, prefs):
        score = (w_cost * nc) + (w_time * nt) + (w_pref * pm)
        it["s2_components"] = {
            "norm_cost": round(nc, 4),
            "norm_time": round(nt, 4),
            "preference_match": round(pm, 4),
            "weights": {"cost": w_cost, "time": w_time, "preference": w_pref},
        }
        it["s2_score"] = round(score, 6)
        scored.append(it)

    ranked = sorted(scored, key=lambda x: x["s2_score"], reverse=True)
    for i, it in enumerate(ranked, start=1):
        it["rank_s2"] = i
    return ranked
