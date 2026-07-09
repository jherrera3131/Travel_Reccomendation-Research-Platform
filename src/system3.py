from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Tuple

from src.llm_client import OllamaClient
from src.ranking import _norm_inverted


ACTIVITY_CATEGORIES = ["beach", "food", "culture", "nature", "shopping", "nightlife", "relax"]


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalize_weights(weights: Dict[str, Any] | None) -> Dict[str, float]:
    defaults = {"cost": 0.3, "time": 0.2, "preference": 0.5}
    if not weights:
        return defaults

    parsed = {}
    for key in defaults:
        try:
            parsed[key] = _clip(float(weights.get(key, defaults[key])))
        except (TypeError, ValueError):
            parsed[key] = defaults[key]

    total = sum(parsed.values())
    if total <= 0:
        return defaults
    return {key: round(val / total, 4) for key, val in parsed.items()}


def fallback_interpret_request(trip_request: str) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Local deterministic interpreter used when Ollama is unavailable or returns
    invalid JSON. It keeps S3 runnable for benchmarks and class demos.
    """
    text = trip_request.lower()

    activities: List[str] = []
    keyword_map = {
        "beach": ["beach", "ocean", "swim", "sand", "coast", "coastal"],
        "food": ["food", "restaurant", "eat", "dining", "seafood", "coffee"],
        "culture": ["culture", "museum", "history", "historic", "art", "heritage"],
        "nature": ["nature", "hike", "outdoor", "outdoors", "adventure", "trail", "park"],
        "shopping": ["shopping", "shop", "market", "mall"],
        "nightlife": ["nightlife", "bar", "club", "music", "night"],
        "relax": ["relax", "spa", "quiet", "slow", "rest", "calm"],
    }
    for activity, words in keyword_map.items():
        if any(word in text for word in words):
            activities.append(activity)

    if "warm" in text or "hot" in text or "tropical" in text:
        climate = "warm"
    elif "mild" in text or "cool" in text:
        climate = "mild"
    else:
        climate = ""

    if "not too crowded" in text or "less crowded" in text or "quiet" in text or "low crowd" in text:
        crowding = "low"
    elif "medium crowd" in text or "some people" in text:
        crowding = "medium"
    elif "busy" in text or "popular" in text or "crowded" in text:
        crowding = "high"
    else:
        crowding = ""

    cost_weight = 0.25
    time_weight = 0.2
    preference_weight = 0.55

    if "cheap" in text or "affordable" in text or "budget" in text or "save money" in text:
        cost_weight += 0.2
        preference_weight -= 0.1
    if "fast" in text or "short flight" in text or "less travel" in text or "quick" in text:
        time_weight += 0.2
        preference_weight -= 0.1

    preferences = {"climate": climate, "activities": activities, "crowding": crowding}
    weights = _normalize_weights({"cost": cost_weight, "time": time_weight, "preference": preference_weight})
    return preferences, weights


def _activity_counts(itinerary: Dict[str, Any]) -> Dict[str, int]:
    counts = {cat: 0 for cat in ACTIVITY_CATEGORIES}
    for day in itinerary.get("days", []):
        for poi in day.get("pois", []):
            cat = str(poi.get("category", "")).lower()
            if cat in counts:
                counts[cat] += 1
    return counts


def _candidate_summary(itinerary: Dict[str, Any]) -> Dict[str, Any]:
    highlights = []
    for day in itinerary.get("days", []):
        for poi in day.get("pois", [])[:2]:
            highlights.append(f"{poi.get('name')} ({poi.get('category')})")
    return {
        "id": itinerary["id"],
        "destination": itinerary["destination"],
        "total_cost": itinerary["total_cost"],
        "total_travel_time_hr": itinerary["total_travel_time_hr"],
        "hotel": itinerary["hotel"]["name"],
        "hotel_stars": itinerary["hotel"]["star_rating"],
        "preference_match": itinerary.get("preference_match", 0.0),
        "activity_counts": _activity_counts(itinerary),
        "highlights": highlights[:8],
    }


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in LLM response")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON was not an object")
    return parsed


def _score_candidates(
    itineraries: List[Dict[str, Any]],
    weights: Dict[str, float],
) -> List[Dict[str, Any]]:
    costs = [float(it["total_cost"]) for it in itineraries]
    times = [float(it["total_travel_time_hr"]) for it in itineraries]
    prefs = [float(it.get("preference_match", 0.0)) for it in itineraries]
    norm_cost = _norm_inverted(costs)
    norm_time = _norm_inverted(times)

    scored = []
    for it, nc, nt, pm in zip(itineraries, norm_cost, norm_time, prefs):
        score = (
            weights["cost"] * nc
            + weights["time"] * nt
            + weights["preference"] * pm
        )
        clone = dict(it)
        clone["s3_score"] = round(score, 6)
        clone["s3_components"] = {
            "norm_cost": round(nc, 4),
            "norm_time": round(nt, 4),
            "preference_match": round(pm, 4),
            "weights": weights,
        }
        scored.append(clone)
    return sorted(scored, key=lambda x: x["s3_score"], reverse=True)


def _build_prompt(
    trip_request: str,
    interpreted_preferences: Dict[str, Any],
    interpreted_weights: Dict[str, float],
    candidates: List[Dict[str, Any]],
    k: int,
) -> List[Dict[str, str]]:
    compact_candidates = [_candidate_summary(it) for it in candidates]
    user_payload = {
        "traveler_request": trip_request,
        "local_interpretation_hint": interpreted_preferences,
        "weight_hint": interpreted_weights,
        "available_itineraries_from_local_dataset": compact_candidates,
        "top_k": k,
    }
    system = (
        "You are System 3 in a travel recommender research project. "
        "Generate recommendations only from the provided local dataset candidates. "
        "Do not invent itinerary IDs, prices, flights, hotels, dates, destinations, or POIs. "
        "Return strict JSON only."
    )
    user = (
        "Select and order the best itinerary IDs for the traveler. "
        "You may refine the preference interpretation and weights if useful, but weights must sum to 1. "
        "Return JSON with keys: preferences, weights, ranked_itinerary_ids, explanations, summary. "
        "explanations must be an object keyed by itinerary id with one concise reason each.\n\n"
        + json.dumps(user_payload, ensure_ascii=True)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def rank_s3_with_ollama(
    itineraries: List[Dict[str, Any]],
    trip_request: str,
    k: int = 10,
    client: OllamaClient | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Ask Ollama to generate/select top itineraries from local feasible candidates.

    Returns (ranked_itineraries, metadata). If Ollama is unavailable, a local
    deterministic fallback keeps the system comparable and testable.
    """
    start = time.perf_counter()
    local_preferences, local_weights = fallback_interpret_request(trip_request)
    metadata: Dict[str, Any] = {
        "provider": "local_fallback",
        "model": "",
        "used_fallback": True,
        "error": "",
        "preferences": local_preferences,
        "weights": local_weights,
        "summary": "Ranked with the local deterministic fallback.",
        "explanations": {},
    }

    if not itineraries:
        metadata["seconds"] = round(time.perf_counter() - start, 6)
        return [], metadata

    scored_fallback = _score_candidates(itineraries, local_weights)

    try:
        llm = client or OllamaClient()
        response = llm.chat(_build_prompt(trip_request, local_preferences, local_weights, scored_fallback, k))
        parsed = _extract_json_object(response.content)

        preferences = parsed.get("preferences") if isinstance(parsed.get("preferences"), dict) else local_preferences
        weights = _normalize_weights(parsed.get("weights") if isinstance(parsed.get("weights"), dict) else local_weights)
        explanations = parsed.get("explanations") if isinstance(parsed.get("explanations"), dict) else {}
        ranked_ids_raw = parsed.get("ranked_itinerary_ids", [])
        ranked_ids = [str(item) for item in ranked_ids_raw if isinstance(item, str)]

        candidate_by_id = {it["id"]: it for it in _score_candidates(itineraries, weights)}
        selected = []
        seen = set()
        for itinerary_id in ranked_ids:
            if itinerary_id in candidate_by_id and itinerary_id not in seen:
                selected.append(candidate_by_id[itinerary_id])
                seen.add(itinerary_id)

        remaining = [it for it in candidate_by_id.values() if it["id"] not in seen]
        remaining.sort(key=lambda x: x.get("s3_score", 0.0), reverse=True)
        ranked = selected + remaining

        for idx, it in enumerate(ranked, start=1):
            it["rank_s3"] = idx
            it["s3_explanation"] = str(explanations.get(it["id"], "")).strip()

        metadata.update(
            {
                "provider": response.provider,
                "model": response.model,
                "used_fallback": False,
                "preferences": preferences,
                "weights": weights,
                "summary": str(parsed.get("summary", "")).strip(),
                "explanations": explanations,
            }
        )
        metadata["seconds"] = round(time.perf_counter() - start, 6)
        return ranked, metadata

    except Exception as exc:
        for idx, it in enumerate(scored_fallback, start=1):
            it["rank_s3"] = idx
            it["s3_explanation"] = "Selected by local fallback because Ollama was unavailable or returned invalid JSON."
        metadata["error"] = str(exc)
        metadata["seconds"] = round(time.perf_counter() - start, 6)
        return scored_fallback, metadata
