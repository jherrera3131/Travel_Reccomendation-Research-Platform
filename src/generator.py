"""
Itinerary generation with hard-constraint filtering.

Design goals:
- Deterministic (reproducible) given the same inputs + snapshot JSON data.
- Small, readable functions.
- No external APIs / DB (Month 2).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json
import random


DATA_DIR_DEFAULT = Path(__file__).resolve().parents[1] / "data"


def _parse_date(d: str) -> date:
    return date.fromisoformat(d)


def _daterange(start: date, days: int) -> List[date]:
    return [start + timedelta(days=i) for i in range(days)]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_snapshot_data(data_dir: Path = DATA_DIR_DEFAULT) -> Tuple[List[dict], List[dict], List[dict]]:
    flights = load_json(data_dir / "flights.json")
    hotels = load_json(data_dir / "hotels.json")
    pois = load_json(data_dir / "pois.json")
    return flights, hotels, pois


def _stable_int_seed(*parts: str) -> int:
    h = hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _filter_flights(
    flights: List[dict],
    origin: str,
    destination: str,
    window_start: date,
    window_end: date,
) -> Tuple[List[dict], List[dict]]:
    """Return (outbounds, returns) within window."""
    outbounds: List[dict] = []
    returns: List[dict] = []
    for f in flights:
        dep = _parse_date(f["depart_date"])
        if dep < window_start or dep > window_end:
            continue
        # outbound: origin -> destination
        if f["origin"] == origin and f["destination"] == destination:
            outbounds.append(f)
        # return: destination -> origin
        if f["origin"] == destination and f["destination"] == origin:
            returns.append(f)
    return outbounds, returns


def _feasible_pairs(outbounds: List[dict], returns: List[dict]) -> List[Tuple[dict, dict]]:
    pairs: List[Tuple[dict, dict]] = []
    for o in outbounds:
        o_dep = _parse_date(o["depart_date"])
        for r in returns:
            r_dep = _parse_date(r["depart_date"])
            if r_dep >= o_dep:  # return after outbound (same-day allowed but unlikely)
                pairs.append((o, r))
    return pairs


def _hotels_for_destination(hotels: List[dict], destination: str) -> List[dict]:
    return [h for h in hotels if h["destination"] == destination]


def _pois_for_destination(pois: List[dict], destination: str) -> List[dict]:
    return [p for p in pois if p["destination"] == destination]


def _build_day_plan(pois: List[dict], rng: random.Random, target_min: float = 6.0, target_max: float = 8.0) -> List[dict]:
    """
    Choose 2-4 POIs whose durations sum to ~6-8 hours.
    Greedy + small shuffle for variety.
    """
    candidates = pois[:]
    rng.shuffle(candidates)

    day: List[dict] = []
    total = 0.0
    for p in candidates:
        if len(day) >= 4:
            break
        if total + p["duration_hr"] > target_max + 0.25:
            continue
        day.append(p)
        total += p["duration_hr"]
        if len(day) >= 2 and target_min <= total <= target_max:
            break

    # If still too short, try topping up with one more (if room)
    if total < target_min and len(day) < 4:
        for p in candidates:
            if p in day:
                continue
            if total + p["duration_hr"] <= target_max + 0.25:
                day.append(p)
                total += p["duration_hr"]
                if total >= target_min or len(day) == 4:
                    break
    return day


def _climate_tag(destination: str) -> str:
    # Simple, deterministic destination climate tags for snapshot stage.
    return {
        "MIA": "warm",
        "CUN": "warm",
        "SAN": "mild",
    }.get(destination, "unknown")


def _crowd_tag(destination: str) -> str:
    # Snapshot heuristic: used only for preference_match.
    return {
        "MIA": "high",
        "CUN": "high",
        "SAN": "medium",
    }.get(destination, "medium")


def _preference_match(
    destination: str,
    day_plans: List[List[dict]],
    preferences: Dict[str, Any],
) -> float:
    """
    Return a 0..1 preference match score.
    preferences = {climate: str, activities: [str], crowding: str}
    """
    climate_pref = (preferences.get("climate") or "").lower().strip()
    act_pref = [a.lower().strip() for a in (preferences.get("activities") or [])]
    crowd_pref = (preferences.get("crowding") or "").lower().strip()

    # Climate match
    climate_score = 1.0 if climate_pref and climate_pref == _climate_tag(destination) else (0.5 if not climate_pref else 0.0)

    # Activities: compute share of scheduled POIs whose category is in requested activities
    all_pois = [p for day in day_plans for p in day]
    if not act_pref:
        activity_score = 0.5
    else:
        hits = sum(1 for p in all_pois if str(p.get("category", "")).lower() in act_pref)
        activity_score = hits / max(1, len(all_pois))

    # Crowding: compare coarse crowd tags
    if not crowd_pref:
        crowd_score = 0.5
    else:
        crowd_score = 1.0 if crowd_pref == _crowd_tag(destination) else 0.25

    # Simple average
    return round((climate_score + activity_score + crowd_score) / 3.0, 4)


def generate_itineraries(
    origin: str,
    destinations: List[str],
    window_start: str,
    window_end: str,
    budget: float,
    preferences: Optional[Dict[str, Any]] = None,
    data_dir: Path = DATA_DIR_DEFAULT,
    max_per_destination: int = 12,
) -> List[Dict[str, Any]]:
    """
    Generate feasible itineraries (hard constraints enforced: window + total cost <= budget).

    Returns a list of dict itineraries with unique id, computed totals, and day plans.
    """
    preferences = preferences or {}
    w_start = _parse_date(window_start)
    w_end = _parse_date(window_end)

    flights, hotels, pois = load_snapshot_data(data_dir)

    itineraries: List[Dict[str, Any]] = []

    for dest in destinations:
        outbounds, returns = _filter_flights(flights, origin, dest, w_start, w_end)
        pairs = _feasible_pairs(outbounds, returns)
        dest_hotels = _hotels_for_destination(hotels, dest)
        dest_pois = _pois_for_destination(pois, dest)

        # Deterministic shuffle for fair variety across reruns
        base_seed = _stable_int_seed(origin, dest, window_start, window_end)
        rng = random.Random(base_seed)
        rng.shuffle(pairs)
        rng.shuffle(dest_hotels)

        count = 0
        for pair_idx, (o, r) in enumerate(pairs):
            if not dest_hotels:
                continue

            # Try hotels cheapest-first to ensure we don't miss feasible combos under strict budgets
            hotel = None
            total_cost = None
            for h in sorted(dest_hotels, key=lambda x: float(x["price_per_night"])):
                hotel_cost = float(h["price_per_night"]) * 3.0
                tc = float(o["price"]) + float(r["price"]) + hotel_cost
                if tc <= float(budget):
                    hotel = h
                    total_cost = tc
                    break
            if hotel is None:
                continue

            # Build 3 day plans (Fri/Sat/Sun) of activities; keep deterministic per itinerary seed
            it_seed = _stable_int_seed(o["id"], r["id"], hotel["name"])
            it_rng = random.Random(it_seed)
            day_plans = [_build_day_plan(dest_pois, it_rng) for _ in range(3)]

            total_travel_time = float(o["duration_hr"]) + float(r["duration_hr"])
            pref = _preference_match(dest, day_plans, preferences)

            itin_id = f"I_{dest}_{o['id']}_{r['id']}_{abs(hash(hotel['name'])) % 10000:04d}"
            itinerary = {
                "id": itin_id,
                "origin": origin,
                "destination": dest,
                "window_start": window_start,
                "window_end": window_end,
                "valid_window": True,
                "outbound_flight": o,
                "return_flight": r,
                "hotel": hotel,
                "days": [
                    {"day_index": i + 1, "pois": day_plans[i], "hours": round(sum(p["duration_hr"] for p in day_plans[i]), 2)}
                    for i in range(len(day_plans))
                ],
                "total_cost": round(total_cost, 2),
                "total_travel_time_hr": round(total_travel_time, 2),
                "preference_match": pref,
            }

            itineraries.append(itinerary)
            count += 1
            if count >= max_per_destination:
                break

    return itineraries
