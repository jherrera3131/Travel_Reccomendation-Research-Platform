"""
Evaluation utilities for ranking strategies.

Required metrics (per prompt):
- Constraint Satisfaction Accuracy
- Preference Alignment
- Ranking Stability
- Sensitivity to Constraint Strictness (helper included)
- Computational Efficiency (timers)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Tuple
import time


def _parse_date(d: str) -> date:
    return date.fromisoformat(d)


def constraint_satisfaction_accuracy(
    ranked: List[Dict[str, Any]],
    budget: float,
    window_start: str,
    window_end: str,
    k: int,
) -> float:
    """Proportion of top-k itineraries meeting all hard constraints."""
    ws = _parse_date(window_start)
    we = _parse_date(window_end)

    top = ranked[: max(0, k)]
    if not top:
        return 0.0

    ok = 0
    for it in top:
        cost_ok = float(it["total_cost"]) <= float(budget)
        o_date = _parse_date(it["outbound_flight"]["depart_date"])
        r_date = _parse_date(it["return_flight"]["depart_date"])
        window_ok = (ws <= o_date <= we) and (ws <= r_date <= we) and (r_date >= o_date)
        ok += 1 if (cost_ok and window_ok) else 0
    return round(ok / len(top), 4)


def ranking_stability(
    base_ranked: List[Dict[str, Any]],
    modified_ranked: List[Dict[str, Any]],
    k: int,
) -> Dict[str, float]:
    """
    Compare base vs modified rankings.
    - topk_overlap: |intersection|/k
    - avg_rank_shift: average absolute difference in rank for shared items in top-k base
    """
    k = max(0, k)
    base_top = base_ranked[:k]
    mod_top = modified_ranked[:k]
    if k == 0:
        return {"topk_overlap": 0.0, "avg_rank_shift": 0.0}

    base_ids = [it["id"] for it in base_top]
    mod_ids = [it["id"] for it in mod_top]
    inter = set(base_ids) & set(mod_ids)
    overlap = len(inter) / k if k else 0.0

    # rank maps in full lists
    base_rank = {it["id"]: i for i, it in enumerate(base_ranked, start=1)}
    mod_rank = {it["id"]: i for i, it in enumerate(modified_ranked, start=1)}

    shifts = []
    for _id in base_ids:
        if _id in mod_rank:
            shifts.append(abs(base_rank[_id] - mod_rank[_id]))
    avg_shift = sum(shifts) / len(shifts) if shifts else 0.0

    return {"topk_overlap": round(overlap, 4), "avg_rank_shift": round(avg_shift, 4)}


def preference_alignment(ranked: List[Dict[str, Any]], k: int) -> Dict[str, float]:
    """Return avg/min/max preference_match among top-k."""
    top = ranked[: max(0, k)]
    if not top:
        return {"avg": 0.0, "min": 0.0, "max": 0.0}
    vals = [float(it.get("preference_match", 0.0)) for it in top]
    return {"avg": round(sum(vals) / len(vals), 4), "min": round(min(vals), 4), "max": round(max(vals), 4)}


@dataclass
class TimerResult:
    seconds: float


class Timer:
    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.seconds = time.perf_counter() - self._t0
