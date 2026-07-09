from __future__ import annotations
from flask import Flask, jsonify, render_template, request, session, redirect, url_for
from pathlib import Path
from typing import Any, Dict, List
import json
import random
import string
from datetime import datetime


from src.generator import generate_itineraries
from src.ranking import rank_s1, rank_s2
from src.system3 import fallback_interpret_request, rank_s3_with_ollama
from src.evaluate import (
    Timer,
    constraint_satisfaction_accuracy,
    preference_alignment,
    ranking_stability,
)

app = Flask(__name__)
app.secret_key = "jherrera1"
DATA_LOG_PATH = Path("research_sessions.jsonl")




def _append_research_record(record: dict) -> None:
    with DATA_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _get_participant_id() -> str:
    if "participant_id" not in session:
        session["participant_id"] = f"P{random.randint(100, 999)}"
    return session["participant_id"]

def _parse_destinations(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip().upper() for x in raw if str(x).strip()]
    # comma-separated
    return [x.strip().upper() for x in str(raw).split(",") if x.strip()]


def _parse_activities(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip().lower() for x in raw if str(x).strip()]
    return [x.strip().lower() for x in str(raw).split(",") if x.strip()]


def _run_pipeline(params: Dict[str, Any]) -> Dict[str, Any]:
    origin = str(params.get("origin", "AUS")).upper()
    destinations = _parse_destinations(params.get("destinations", ["MIA", "SAN", "CUN"]))
    window_start = str(params.get("window_start", "2026-03-13"))
    window_end = str(params.get("window_end", "2026-03-16"))
    budget = float(params.get("budget", 900))
    k = 10
    system = str(params.get("system", "")).lower().strip()
    trip_request = str(params.get("trip_request", "")).strip()

    preferences = {
        "climate": str(params.get("climate", "")).lower().strip(),
        "activities": _parse_activities(params.get("activities", [])),
        "crowding": str(params.get("crowding", "")).lower().strip(),
    }
    if system == "s3" and trip_request:
        interpreted_preferences, _ = fallback_interpret_request(trip_request)
        if not preferences["climate"]:
            preferences["climate"] = interpreted_preferences["climate"]
        if not preferences["activities"]:
            preferences["activities"] = interpreted_preferences["activities"]
        if not preferences["crowding"]:
            preferences["crowding"] = interpreted_preferences["crowding"]

    w_cost = float(params.get("w_cost", 0.5))
    w_time = float(params.get("w_time", 0.3))
    w_pref = float(params.get("w_pref", 0.2))
    s2_weights = (w_cost, w_time, w_pref)

    with Timer() as t_gen:
        itineraries = generate_itineraries(
            origin=origin,
            destinations=destinations,
            window_start=window_start,
            window_end=window_end,
            budget=budget,
            preferences=preferences,
        )

    # Rankings
    with Timer() as t_rank_s1:
        ranked_s1 = rank_s1([dict(it) for it in itineraries])
    with Timer() as t_rank_s2:
        ranked_s2 = rank_s2([dict(it) for it in itineraries], weights=s2_weights)
    ranked_s3 = []
    s3_metadata: Dict[str, Any] = {}
    t_rank_s3_seconds = 0.0
    if system == "s3":
        with Timer() as t_rank_s3:
            ranked_s3, s3_metadata = rank_s3_with_ollama([dict(it) for it in itineraries], trip_request, k=k)
        t_rank_s3_seconds = t_rank_s3.seconds

    # Metrics
    metrics = {
        "candidate_count": len(itineraries),
        "timing_seconds": {
            "generate": round(t_gen.seconds, 6),
            "rank_s1": round(t_rank_s1.seconds, 6),
            "rank_s2": round(t_rank_s2.seconds, 6),
            "rank_s3": round(t_rank_s3_seconds, 6),
        },
        "S3_metadata": s3_metadata,
        "S1": {
            "constraint_satisfaction_topk": constraint_satisfaction_accuracy(ranked_s1, budget, window_start, window_end, k),
            "preference_alignment_topk": preference_alignment(ranked_s1, k),
        },
        "S2": {
            "constraint_satisfaction_topk": constraint_satisfaction_accuracy(ranked_s2, budget, window_start, window_end, k),
            "preference_alignment_topk": preference_alignment(ranked_s2, k),
        },
    }
    if system == "s3":
        metrics["S3"] = {
            "constraint_satisfaction_topk": constraint_satisfaction_accuracy(ranked_s3, budget, window_start, window_end, k),
            "preference_alignment_topk": preference_alignment(ranked_s3, k),
        }

    # Stability: budget perturbation ±100 (re-generate because hard constraint changes)
    for delta in (-100, 100):
        b2 = budget + delta
        it2 = generate_itineraries(origin, destinations, window_start, window_end, b2, preferences)
        s1_mod = rank_s1([dict(it) for it in it2])
        s2_mod = rank_s2([dict(it) for it in it2], weights=s2_weights)
        stability_payload = {
            "S1": ranking_stability(ranked_s1, s1_mod, k),
            "S2": ranking_stability(ranked_s2, s2_mod, k),
            "modified_candidate_count": len(it2),
        }
        if system == "s3":
            s3_mod, _ = rank_s3_with_ollama([dict(it) for it in it2], trip_request, k=k)
            stability_payload["S3"] = ranking_stability(ranked_s3, s3_mod, k)
        metrics[f"stability_budget_{delta:+}"] = stability_payload

 # Prepare top-k summaries (avoid huge payload)
    def brief(it: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": it["id"],
            "destination": it["destination"],
            "total_cost": it["total_cost"],
            "total_travel_time_hr": it["total_travel_time_hr"],
            "preference_match": it["preference_match"],
            "hotel": {
                "name": it["hotel"]["name"],
                "price_per_night": it["hotel"]["price_per_night"],
                "star_rating": it["hotel"]["star_rating"],
            },
            "days": [
                {
                    "day_index": day["day_index"],
                    "hours": day["hours"],
                    "pois": [
                        {
                            "name": poi["name"],
                            "category": poi["category"],
                            "duration_hr": poi["duration_hr"],
                        }
                        for poi in day["pois"]
                    ],
                }
                for day in it["days"]
            ],
            "s2_score": it.get("s2_score"),
            "s2_components": it.get("s2_components"),
            "s3_score": it.get("s3_score"),
            "s3_components": it.get("s3_components"),
            "s3_explanation": it.get("s3_explanation", ""),
        }

    return {
        "params": {
            "origin": origin,
            "destinations": destinations,
            "window_start": window_start,
            "window_end": window_end,
            "budget": budget,
            "k": k,
            "trip_request": trip_request,
            "preferences": preferences,
        },
        "metrics": metrics,
        "topk": {
            "S1": [brief(it) for it in ranked_s1[:k]],
            "S2": [brief(it) for it in ranked_s2[:k]],
            "S3": [brief(it) for it in ranked_s3[:k]] if system == "s3" else [],
        },
    }


def _selected_rank_summary(top_itins, selected_ids):
    rank_map = {it["id"]: idx + 1 for idx, it in enumerate(top_itins)}
    ranks = [rank_map[it_id] for it_id in selected_ids if it_id in rank_map]

    if not ranks:
        return {
            "selected_count": 0,
            "avg_selected_rank": None,
            "best_selected_rank": None,
        }

    return {
        "selected_count": len(ranks),
        "avg_selected_rank": round(sum(ranks) / len(ranks), 2),
        "best_selected_rank": min(ranks),
    }

def _build_research_record() -> dict:
    participant_id = session.get("participant_id", "")

    scenario_base = session.get("scenario_base", {})
    scenario_structured = session.get("scenario_structured", {})

    system1_top_itins = session.get("system1_top_itins", [])
    system2_top_itins = session.get("system2_top_itins", [])
    system3_top_itins = session.get("system3_top_itins", [])

    system1_selected_ids = session.get("system1_selected_ids", [])
    system2_selected_ids = session.get("system2_selected_ids", [])
    system3_selected_ids = session.get("system3_selected_ids", [])

    system1_selected_cards = session.get("system1_selected_cards", [])
    system2_selected_cards = session.get("system2_selected_cards", [])
    system3_selected_cards = session.get("system3_selected_cards", [])

    system1_metrics = session.get("system1_metrics_obj", {})
    system2_metrics = session.get("system2_metrics_obj", {})
    system3_metrics = session.get("system3_metrics_obj", {})

    system1_choice_metrics = _selected_rank_summary(system1_top_itins, system1_selected_ids)
    system2_choice_metrics = _selected_rank_summary(system2_top_itins, system2_selected_ids)
    system3_choice_metrics = _selected_rank_summary(system3_top_itins, system3_selected_ids)

    return {
        "participant_id": participant_id,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "scenario": {
            "base": scenario_base,
            "structured": scenario_structured,
        },
        "system1": {
            "top_itineraries": system1_top_itins,
            "selected_ids": system1_selected_ids,
            "selected_cards": system1_selected_cards,
            "metrics": system1_metrics,
            "choice_metrics": system1_choice_metrics,
        },
        "system2": {
            "top_itineraries": system2_top_itins,
            "selected_ids": system2_selected_ids,
            "selected_cards": system2_selected_cards,
            "metrics": system2_metrics,
            "choice_metrics": system2_choice_metrics,
        },
        "system3": {
            "top_itineraries": system3_top_itins,
            "selected_ids": system3_selected_ids,
            "selected_cards": system3_selected_cards,
            "metrics": system3_metrics,
            "choice_metrics": system3_choice_metrics,
        },
    }


@app.get("/")
def index():
    return render_template("home.html")


@app.get("/system/<system_name>")
def system_page(system_name: str):
    system_name = system_name.lower()

    if system_name == "s1":
        return render_template("system1.html", active_system="s1")
    elif system_name == "s2":
        scenario_base = session.get("scenario_base", {})
        return render_template("system2.html", active_system="s2", scenario_base=scenario_base)
    elif system_name == "s3":
        scenario_base = session.get("scenario_base", {})
        return render_template("system3.html", active_system="s3", scenario_base=scenario_base)
    else:
        return render_template("system1.html", active_system="s1")


@app.post("/run")
def run_html():
    _get_participant_id()
    session["record_saved"] = False

    params = dict(request.form)

    destinations_text = request.form.get("destinations_text", "").strip()
    if destinations_text:
        params["destinations"] = [
            d.strip().upper()
            for d in destinations_text.split(",")
            if d.strip()
        ]
    else:
        params["destinations"] = ["MIA", "SAN", "CUN"]

    params["activities"] = request.form.getlist("activities")

    results = _run_pipeline(params)
    system = str(request.form.get("system", "s1")).lower()

    if system == "s1":
        results["top_itins"] = results["topk"]["S1"]
        session["system1_top_itins"] = results["top_itins"]
        session["system1_metrics_obj"] = results["metrics"]
        session["scenario_base"] = results["params"]
        return render_template("system1.html", active_system="s1", results=results)

    elif system == "s2":
        results["top_itins"] = results["topk"]["S2"]
        session["system2_top_itins"] = results["top_itins"]
        session["system2_metrics_obj"] = results["metrics"]
        session["scenario_structured"] = results["params"]
        return render_template("system2.html", active_system="s2", results=results)

    elif system == "s3":
        results["top_itins"] = results["topk"]["S3"]
        session["system3_top_itins"] = results["top_itins"]
        session["system3_metrics_obj"] = results["metrics"]
        session["scenario_llm"] = results["params"]
        return render_template("system3.html", active_system="s3", results=results)

    else:
        results["top_itins"] = results["topk"]["S1"]
        session["system1_top_itins"] = results["top_itins"]
        session["system1_metrics_obj"] = results["metrics"]
        session["scenario_base"] = results["params"]
        return render_template("system1.html", active_system="s1", results=results)


@app.post("/save-system1")
def save_system1():
    selected_ids = request.form.getlist("selected_itineraries")

    top_itins = session.get("system1_top_itins", [])
    selected_cards = [it for it in top_itins if it["id"] in selected_ids]

    session["system1_selected_ids"] = selected_ids
    session["system1_selected_cards"] = selected_cards
    session["system1_candidate_count"] = request.form.get("candidate_count", "")
    session["system1_metrics"] = request.form.get("system1_metrics_json", "")

    return redirect(url_for("system_page", system_name="s2"))

@app.post("/save-system2")
def save_system2():
    print("SAVE_SYSTEM2 HIT")
    print("SELECTED IDS:", request.form.getlist("selected_itineraries"))

    selected_ids = request.form.getlist("selected_itineraries")

    top_itins = session.get("system2_top_itins", [])
    selected_cards = [it for it in top_itins if it["id"] in selected_ids]

    session["system2_selected_ids"] = selected_ids
    session["system2_selected_cards"] = selected_cards
    session["system2_candidate_count"] = request.form.get("candidate_count", "")
    session["system2_metrics"] = request.form.get("system2_metrics_json", "")

    return redirect(url_for("system_page", system_name="s3"))


@app.post("/save-system3")
def save_system3():
    selected_ids = request.form.getlist("selected_itineraries")

    top_itins = session.get("system3_top_itins", [])
    selected_cards = [it for it in top_itins if it["id"] in selected_ids]

    session["system3_selected_ids"] = selected_ids
    session["system3_selected_cards"] = selected_cards
    session["system3_candidate_count"] = request.form.get("candidate_count", "")
    session["system3_metrics"] = request.form.get("system3_metrics_json", "")

    if not session.get("record_saved", False):
        record = _build_research_record()
        _append_research_record(record)
        session["record_saved"] = True

    return redirect(url_for("survey_prompt"))

@app.get("/compare")
def compare_page():
    system1_selected_ids = session.get("system1_selected_ids", [])
    system2_selected_ids = session.get("system2_selected_ids", [])
    system3_selected_ids = session.get("system3_selected_ids", [])

    system1_selected_cards = session.get("system1_selected_cards", [])
    system2_selected_cards = session.get("system2_selected_cards", [])
    system3_selected_cards = session.get("system3_selected_cards", [])

    system1_top_itins = session.get("system1_top_itins", [])
    system2_top_itins = session.get("system2_top_itins", [])
    system3_top_itins = session.get("system3_top_itins", [])

    system1_metrics = session.get("system1_metrics_obj", {})
    system2_metrics = session.get("system2_metrics_obj", {})
    system3_metrics = session.get("system3_metrics_obj", {})

    system1_candidate_count = session.get("system1_candidate_count", "")
    system2_candidate_count = session.get("system2_candidate_count", "")
    system3_candidate_count = session.get("system3_candidate_count", "")

    system1_choice_metrics = _selected_rank_summary(system1_top_itins, system1_selected_ids)
    system2_choice_metrics = _selected_rank_summary(system2_top_itins, system2_selected_ids)
    system3_choice_metrics = _selected_rank_summary(system3_top_itins, system3_selected_ids)

    return render_template(
        "compare.html",
        system1_selected_cards=system1_selected_cards,
        system2_selected_cards=system2_selected_cards,
        system3_selected_cards=system3_selected_cards,
        system1_metrics=system1_metrics,
        system2_metrics=system2_metrics,
        system3_metrics=system3_metrics,
        system1_candidate_count=system1_candidate_count,
        system2_candidate_count=system2_candidate_count,
        system3_candidate_count=system3_candidate_count,
        system1_choice_metrics=system1_choice_metrics,
        system2_choice_metrics=system2_choice_metrics,
        system3_choice_metrics=system3_choice_metrics,
    )

@app.get("/survey")
def survey_prompt():
    participant_id = _get_participant_id()
    return render_template("survey_prompt.html", participant_id=participant_id)

@app.get("/start")
def start_study():
    for key in [
        "participant_id",
        "record_saved",
        "system1_top_itins",
        "system2_top_itins",
        "system3_top_itins",
        "system1_selected_ids",
        "system2_selected_ids",
        "system3_selected_ids",
        "system1_selected_cards",
        "system2_selected_cards",
        "system3_selected_cards",
        "system1_metrics",
        "system2_metrics",
        "system3_metrics",
        "system1_metrics_obj",
        "system2_metrics_obj",
        "system3_metrics_obj",
        "scenario_base",
        "scenario_structured",
        "scenario_llm",
        "system1_candidate_count",
        "system2_candidate_count",
        "system3_candidate_count",
    ]:
        session.pop(key, None)

    session["participant_id"] = f"P{random.randint(1000, 9999)}"
    session["record_saved"] = False

    return redirect(url_for("system_page", system_name="s1"))
    

if __name__ == "__main__":
    app.run(debug=True, port=8000)
