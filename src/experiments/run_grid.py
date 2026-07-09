import csv
import os
import time
import argparse
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import your existing pipeline
from src.generator import generate_itineraries
from src.ranking import rank_s1, rank_s2
from src.system3 import rank_s3_with_ollama
from src.evaluate import (
    constraint_satisfaction_accuracy,
    ranking_stability,
    preference_alignment
)

TOP_K = 10


def load_grid(csv_path):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def run_scenario(row):
    origin = row["origin"]
    destinations = row["destinations"].split(",")
    window_start = row["window_start"]
    window_end = row["window_end"]
    budget = float(row["budget"])

    preferences = {
        "climate": row["pref_climate"],
        "activities": row["pref_activities"].split(","),
        "crowding": row["pref_crowding"]
    }
    trip_request = (
        f"I want a {preferences['climate']} trip with "
        f"{', '.join(preferences['activities'])} activities and "
        f"{preferences['crowding']} crowding. "
        f"Keep the trip within a ${budget:.0f} budget."
    )

    start_time = time.time()

    # Generate candidates
    itineraries = generate_itineraries(
        origin=origin,
        destinations=destinations,
        window_start=window_start,
        window_end=window_end,
        budget=budget,
        preferences=preferences
    )

    candidate_count = len(itineraries)

    # Rank with S1 and S2 — time each independently
    t0 = time.time()
    ranked_s1 = rank_s1(itineraries.copy())
    s1_rank_time = time.time() - t0

    t0 = time.time()
    ranked_s2 = rank_s2(itineraries.copy())
    s2_rank_time = time.time() - t0

    t0 = time.time()
    ranked_s3, s3_metadata = rank_s3_with_ollama([dict(it) for it in itineraries], trip_request, TOP_K)
    s3_rank_time = time.time() - t0

    # Constraint satisfaction
    cs_s1 = constraint_satisfaction_accuracy(
        ranked_s1, budget, window_start, window_end, TOP_K
    )
    cs_s2 = constraint_satisfaction_accuracy(
        ranked_s2, budget, window_start, window_end, TOP_K
    )
    cs_s3 = constraint_satisfaction_accuracy(
        ranked_s3, budget, window_start, window_end, TOP_K
    )

    # Preference alignment
    pa_s1 = preference_alignment(ranked_s1, TOP_K)
    pa_s2 = preference_alignment(ranked_s2, TOP_K)
    pa_s3 = preference_alignment(ranked_s3, TOP_K)

    # Stability (budget ± 100)
    minus_budget = budget - 100
    plus_budget = budget + 100

    base_s1 = ranked_s1
    base_s2 = ranked_s2

    minus_itins = generate_itineraries(
        origin, destinations, window_start, window_end,
        minus_budget, preferences
    )
    plus_itins = generate_itineraries(
        origin, destinations, window_start, window_end,
        plus_budget, preferences
    )

    minus_s1 = rank_s1(minus_itins.copy())
    plus_s1 = rank_s1(plus_itins.copy())

    minus_s2 = rank_s2(minus_itins.copy())
    plus_s2 = rank_s2(plus_itins.copy())

    minus_s3, _ = rank_s3_with_ollama([dict(it) for it in minus_itins], trip_request, TOP_K)
    plus_s3, _ = rank_s3_with_ollama([dict(it) for it in plus_itins], trip_request, TOP_K)

    stability_s1_minus = ranking_stability(base_s1, minus_s1, TOP_K)
    stability_s1_plus = ranking_stability(base_s1, plus_s1, TOP_K)

    stability_s2_minus = ranking_stability(base_s2, minus_s2, TOP_K)
    stability_s2_plus = ranking_stability(base_s2, plus_s2, TOP_K)

    stability_s3_minus = ranking_stability(ranked_s3, minus_s3, TOP_K)
    stability_s3_plus = ranking_stability(ranked_s3, plus_s3, TOP_K)

    total_time = time.time() - start_time

    return {
        "scenario_id": row["scenario_id"],
        "candidate_count": candidate_count,

        "s1_constraint_acc": cs_s1,
        "s2_constraint_acc": cs_s2,
        "s3_constraint_acc": cs_s3,

        "s1_pref_avg": pa_s1["avg"],
        "s2_pref_avg": pa_s2["avg"],
        "s3_pref_avg": pa_s3["avg"],

        "s1_stability_minus_overlap": stability_s1_minus["topk_overlap"],
        "s1_stability_plus_overlap": stability_s1_plus["topk_overlap"],

        "s2_stability_minus_overlap": stability_s2_minus["topk_overlap"],
        "s2_stability_plus_overlap": stability_s2_plus["topk_overlap"],

        "s3_stability_minus_overlap": stability_s3_minus["topk_overlap"],
        "s3_stability_plus_overlap": stability_s3_plus["topk_overlap"],

        "s1_rank_time": round(s1_rank_time, 6),
        "s2_rank_time": round(s2_rank_time, 6),
        "s3_rank_time": round(s3_rank_time, 6),
        "s3_provider": s3_metadata.get("provider", ""),
        "s3_used_fallback": s3_metadata.get("used_fallback", True),
        "runtime_sec": round(total_time, 4),
    }


def main(grid_path, output_path):
    scenarios = load_grid(grid_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results = []

    for row in scenarios:
        print(f"Running {row['scenario_id']}...")
        result = run_scenario(row)
        results.append(result)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nFinished. Results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    main(args.grid, args.out)
