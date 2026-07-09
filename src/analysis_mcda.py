from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd

MetricDirection = Literal["max", "min"]


def build_system_decision_matrix_from_results_grid(csv_path: str | Path) -> pd.DataFrame:
    """
    Build a system-level decision matrix from results_grid.csv.

    Output rows:
        S1, S2, and S3 when S3 columns are present

    Output columns:
        constraint_satisfaction
        preference_alignment
        stability
        runtime
    """
    df = pd.read_csv(csv_path)

    def row_for(prefix: str) -> dict:
        return {
            "constraint_satisfaction": float(df[f"{prefix}_constraint_acc"].mean()),
            "preference_alignment": float(df[f"{prefix}_pref_avg"].mean()),
            "stability": float(
                pd.concat(
                    [df[f"{prefix}_stability_minus_overlap"], df[f"{prefix}_stability_plus_overlap"]],
                    ignore_index=True,
                ).mean()
            ),
            "runtime": float(df[f"{prefix}_rank_time"].mean()),
        }

    rows = [row_for("s1"), row_for("s2")]
    labels = ["S1", "S2"]
    if "s3_constraint_acc" in df.columns:
        rows.append(row_for("s3"))
        labels.append("S3")

    matrix = pd.DataFrame(rows, index=labels)
    return matrix


def normalize_decision_matrix(
    matrix: pd.DataFrame,
    metric_directions: Dict[str, MetricDirection],
) -> pd.DataFrame:
    """
    Min-max normalize each column.

    For benefit criteria ("max"):
        (x - min) / (max - min)

    For cost criteria ("min"):
        (max - x) / (max - min)

    If a column has no variation, set the whole normalized column to 0.0.
    """
    norm = pd.DataFrame(index=matrix.index)

    for col in matrix.columns:
        values = matrix[col].astype(float)
        vmin = values.min()
        vmax = values.max()

        if np.isclose(vmax, vmin):
            norm[col] = 0.0
            continue

        direction = metric_directions[col]
        if direction == "max":
            norm[col] = (values - vmin) / (vmax - vmin)
        elif direction == "min":
            norm[col] = (vmax - values) / (vmax - vmin)
        else:
            raise ValueError(f"Unknown direction for {col}: {direction}")

    return norm


def compute_shannon_entropy_weights(normalized_matrix: pd.DataFrame) -> dict:
    """
    Compute standard Shannon entropy weights.

    Returns:
        {
            "entropies": pd.Series,
            "diversifications": pd.Series,
            "weights": pd.Series,
        }
    """
    m = normalized_matrix.shape[0]
    if m < 2:
        raise ValueError("Need at least 2 alternatives to compute entropy weights.")

    k = 1.0 / np.log(m)

    entropies = {}
    diversifications = {}

    for col in normalized_matrix.columns:
        z = normalized_matrix[col].astype(float).to_numpy()
        col_sum = z.sum()

        if np.isclose(col_sum, 0.0):
            entropies[col] = 1.0
            diversifications[col] = 0.0
            continue

        p = z / col_sum

        terms = np.zeros_like(p, dtype=float)
        positive_mask = p > 0
        terms[positive_mask] = p[positive_mask] * np.log(p[positive_mask])

        e_j = -k * terms.sum()
        d_j = 1.0 - e_j

        entropies[col] = float(e_j)
        diversifications[col] = float(d_j)

    entropies_s = pd.Series(entropies)
    diversifications_s = pd.Series(diversifications)

    if np.isclose(diversifications_s.sum(), 0.0):
        weights = pd.Series(
            np.full(len(diversifications_s), 1.0 / len(diversifications_s)),
            index=diversifications_s.index,
        )
    else:
        weights = diversifications_s / diversifications_s.sum()

    return {
        "entropies": entropies_s,
        "diversifications": diversifications_s,
        "weights": weights,
    }

def gaussian_preference(diff: float, sigma: float) -> float:
    """
    Gaussian preference function for PROMETHEE II.

    If diff <= 0, there is no preference.
    If diff > 0, preference increases smoothly toward 1.

    Parameters
    ----------
    diff : float
        Directed difference between two alternatives on one criterion.
    sigma : float
        Sensitivity parameter. Larger sigma means differences need to be bigger
        before preference becomes strong.
    """
    if diff <= 0:
        return 0.0

    if sigma <= 0:
        # fallback: if sigma is zero or invalid, treat any positive diff as full preference
        return 1.0

    return float(1.0 - np.exp(-(diff ** 2) / (2.0 * sigma ** 2)))


def compute_metric_sigmas(matrix: pd.DataFrame) -> pd.Series:
    """
    Compute a sigma value for each metric column for the Gaussian preference function.

    MVP choice:
    - use the population standard deviation of each criterion across alternatives
    - if sigma is zero (no variation), keep it as 0.0

    Returns
    -------
    pd.Series
        sigma per metric
    """
    sigmas = {}
    for col in matrix.columns:
        values = matrix[col].astype(float).to_numpy()
        sigma = float(np.std(values, ddof=0))
        sigmas[col] = sigma
    return pd.Series(sigmas)


def compute_preference_index_matrix(
    matrix: pd.DataFrame,
    weights: pd.Series,
    metric_directions: Dict[str, MetricDirection],
    sigmas: pd.Series,
) -> pd.DataFrame:
    """
    Compute the PROMETHEE aggregated preference index matrix pi(a,b).

    For each ordered pair of alternatives (a, b):
    - compute criterion-wise directed differences
    - convert them using the Gaussian preference function
    - weight and sum them

    Returns
    -------
    pd.DataFrame
        Square matrix where entry (a, b) is the aggregated preference of a over b.
    """
    alternatives = list(matrix.index)
    pi = pd.DataFrame(
        np.zeros((len(alternatives), len(alternatives)), dtype=float),
        index=alternatives,
        columns=alternatives,
    )

    for a in alternatives:
        for b in alternatives:
            if a == b:
                continue

            pref_sum = 0.0

            for col in matrix.columns:
                a_val = float(matrix.loc[a, col])
                b_val = float(matrix.loc[b, col])

                if metric_directions[col] == "max":
                    diff = a_val - b_val
                elif metric_directions[col] == "min":
                    diff = b_val - a_val
                else:
                    raise ValueError(f"Unknown direction for {col}: {metric_directions[col]}")

                pref = gaussian_preference(diff, float(sigmas[col]))
                pref_sum += float(weights[col]) * pref

            pi.loc[a, b] = pref_sum

    return pi


def compute_promethee_flows(preference_index_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Compute positive, negative, and net flows from a PROMETHEE preference index matrix.

    Returns
    -------
    pd.DataFrame
        index = alternatives
        columns = positive_flow, negative_flow, net_flow
    """
    alternatives = list(preference_index_matrix.index)
    m = len(alternatives)

    if m < 2:
        raise ValueError("Need at least 2 alternatives to compute PROMETHEE flows.")

    positive = preference_index_matrix.sum(axis=1) / (m - 1)
    negative = preference_index_matrix.sum(axis=0) / (m - 1)
    net = positive - negative

    flows = pd.DataFrame(
        {
            "positive_flow": positive,
            "negative_flow": negative,
            "net_flow": net,
        }
    )

    return flows


def run_promethee_ii(
    decision_matrix: pd.DataFrame,
    weights: pd.Series,
    metric_directions: Dict[str, MetricDirection],
) -> dict:
    """
    Full PROMETHEE II pipeline.

    Parameters
    ----------
    decision_matrix : pd.DataFrame
        Rows are alternatives (systems), columns are criteria.
    weights : pd.Series
        Criterion weights, indexed by criterion name.
    metric_directions : dict
        Mapping criterion -> "max" or "min"

    Returns
    -------
    dict
        {
            "sigmas": pd.Series,
            "preference_index_matrix": pd.DataFrame,
            "flows": pd.DataFrame,
            "ranking": pd.DataFrame,
        }
    """
    # Basic alignment checks
    assert list(decision_matrix.columns) == list(weights.index), \
        "Decision matrix columns and weight index must match in the same order."

    sigmas = compute_metric_sigmas(decision_matrix)

    pi = compute_preference_index_matrix(
        matrix=decision_matrix,
        weights=weights,
        metric_directions=metric_directions,
        sigmas=sigmas,
    )

    flows = compute_promethee_flows(pi)

    ranking = flows.sort_values("net_flow", ascending=False).copy()
    ranking["rank"] = range(1, len(ranking) + 1)

    return {
        "sigmas": sigmas,
        "preference_index_matrix": pi,
        "flows": flows,
        "ranking": ranking,
    }


def mcda_pipeline_from_results_grid(csv_path: str | Path) -> dict:
    metric_directions: Dict[str, MetricDirection] = {
        "constraint_satisfaction": "max",
        "preference_alignment": "max",
        "stability": "max",
        "runtime": "min",
    }

    decision_matrix = build_system_decision_matrix_from_results_grid(csv_path)
    assert not decision_matrix.isnull().any().any(), "Decision matrix contains NaN values"

    normalized_matrix = normalize_decision_matrix(decision_matrix, metric_directions)
    entropy_out = compute_shannon_entropy_weights(normalized_matrix)

    promethee_out = run_promethee_ii(
        decision_matrix=decision_matrix,
        weights=entropy_out["weights"],
        metric_directions=metric_directions,
    )

    return {
        "decision_matrix": decision_matrix,
        "normalized_matrix": normalized_matrix,
        "entropies": entropy_out["entropies"],
        "diversifications": entropy_out["diversifications"],
        "weights": entropy_out["weights"],
        "sigmas": promethee_out["sigmas"],
        "preference_index_matrix": promethee_out["preference_index_matrix"],
        "flows": promethee_out["flows"],
        "ranking": promethee_out["ranking"],
    }

def build_system_decision_matrix_from_sessions(
    jsonl_path: str | Path,
) -> Tuple[pd.DataFrame, dict]:
    """
    Build a system-level decision matrix from research_sessions.jsonl.

    Reads every session record and extracts per-system metrics:

      S1 row — sourced from session["system1"]["metrics"]:
        constraint_satisfaction  = S1.constraint_satisfaction_topk
        preference_alignment     = S1.preference_alignment_topk["avg"]
        stability                = mean(stability_budget_+100.S1.topk_overlap,
                                        stability_budget_-100.S1.topk_overlap)
        runtime                  = timing_seconds["generate"]

      S2 row — sourced from session["system2"]["metrics"]:
        same structure, using S2 keys throughout

    All four values are averaged across valid sessions.

    NOTE on constraint_satisfaction: in practice this metric equals 1.0 for
    every session because the generator already enforces hard constraints.
    Shannon entropy will assign it weight=0 (no discriminatory power).
    The MCDA effectively runs on the remaining three criteria.

    NOTE on runtime: Uses ranking-only time (rank_s1 / rank_s2) rather than
    generation time. Generation time varies with scenario inputs (number of
    destinations, budget tightness, candidate count) and is not a clean
    system-speed signal. Ranking time is algorithmic and input-independent
    for a fixed candidate pool size, making it the defensible choice here.

    Parameters
    ----------
    jsonl_path : str | Path

    Returns
    -------
    tuple[pd.DataFrame, dict]
        (decision_matrix, metadata)
        metadata keys: records_used, records_skipped
    """
    jsonl_path = Path(jsonl_path)

    s1_cs:   List[float] = []
    s1_pa:   List[float] = []
    s1_stab: List[float] = []
    s1_rt:   List[float] = []

    s2_cs:   List[float] = []
    s2_pa:   List[float] = []
    s2_stab: List[float] = []
    s2_rt:   List[float] = []

    s3_cs:   List[float] = []
    s3_pa:   List[float] = []
    s3_stab: List[float] = []
    s3_rt:   List[float] = []

    records_used    = 0
    records_skipped = 0

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue

            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                records_skipped += 1
                continue

            try:
                s1m = rec["system1"]["metrics"]
                s2m = rec["system2"]["metrics"]

                cs1   = float(s1m["S1"]["constraint_satisfaction_topk"])
                pa1   = float(s1m["S1"]["preference_alignment_topk"]["avg"])
                stab1 = (
                    float(s1m["stability_budget_+100"]["S1"]["topk_overlap"])
                    + float(s1m["stability_budget_-100"]["S1"]["topk_overlap"])
                ) / 2.0
                rt1   = float(s1m["timing_seconds"]["rank_s1"])

                cs2   = float(s2m["S2"]["constraint_satisfaction_topk"])
                pa2   = float(s2m["S2"]["preference_alignment_topk"]["avg"])
                stab2 = (
                    float(s2m["stability_budget_+100"]["S2"]["topk_overlap"])
                    + float(s2m["stability_budget_-100"]["S2"]["topk_overlap"])
                ) / 2.0
                rt2   = float(s2m["timing_seconds"]["rank_s2"])

            except (KeyError, TypeError, ValueError):
                records_skipped += 1
                continue

            s1_cs.append(cs1);   s1_pa.append(pa1)
            s1_stab.append(stab1); s1_rt.append(rt1)

            s2_cs.append(cs2);   s2_pa.append(pa2)
            s2_stab.append(stab2); s2_rt.append(rt2)

            records_used += 1

            try:
                s3m = rec["system3"]["metrics"]
                cs3   = float(s3m["S3"]["constraint_satisfaction_topk"])
                pa3   = float(s3m["S3"]["preference_alignment_topk"]["avg"])
                stab3 = (
                    float(s3m["stability_budget_+100"]["S3"]["topk_overlap"])
                    + float(s3m["stability_budget_-100"]["S3"]["topk_overlap"])
                ) / 2.0
                rt3   = float(s3m["timing_seconds"]["rank_s3"])
            except (KeyError, TypeError, ValueError):
                continue

            s3_cs.append(cs3);   s3_pa.append(pa3)
            s3_stab.append(stab3); s3_rt.append(rt3)

    if records_used == 0:
        raise ValueError(
            f"No valid records found in {jsonl_path}. "
            f"{records_skipped} record(s) were skipped due to missing or malformed data."
        )

    s1 = {
        "constraint_satisfaction": float(np.mean(s1_cs)),
        "preference_alignment":    float(np.mean(s1_pa)),
        "stability":               float(np.mean(s1_stab)),
        "runtime":                 float(np.mean(s1_rt)),
    }
    s2 = {
        "constraint_satisfaction": float(np.mean(s2_cs)),
        "preference_alignment":    float(np.mean(s2_pa)),
        "stability":               float(np.mean(s2_stab)),
        "runtime":                 float(np.mean(s2_rt)),
    }

    rows = [s1, s2]
    labels = ["S1", "S2"]
    if s3_cs:
        s3 = {
            "constraint_satisfaction": float(np.mean(s3_cs)),
            "preference_alignment":    float(np.mean(s3_pa)),
            "stability":               float(np.mean(s3_stab)),
            "runtime":                 float(np.mean(s3_rt)),
        }
        rows.append(s3)
        labels.append("S3")

    matrix   = pd.DataFrame(rows, index=labels)
    metadata = {
        "records_used": records_used,
        "records_skipped": records_skipped,
        "s3_records_used": len(s3_cs),
    }
    return matrix, metadata


def mcda_pipeline_from_sessions(jsonl_path: str | Path) -> dict:
    """
    Full MCDA pipeline sourced from research_sessions.jsonl.

    Reuses the same normalization, Shannon entropy weighting, and
    PROMETHEE II logic as mcda_pipeline_from_results_grid — only the
    decision matrix builder is different.

    Returns the same output structure as mcda_pipeline_from_results_grid,
    plus two extra keys: records_used, records_skipped.
    """
    metric_directions: Dict[str, MetricDirection] = {
        "constraint_satisfaction": "max",
        "preference_alignment":    "max",
        "stability":               "max",
        "runtime":                 "min",
    }

    decision_matrix, metadata = build_system_decision_matrix_from_sessions(jsonl_path)
    assert not decision_matrix.isnull().any().any(), "Decision matrix contains NaN values"

    normalized_matrix = normalize_decision_matrix(decision_matrix, metric_directions)
    entropy_out       = compute_shannon_entropy_weights(normalized_matrix)

    promethee_out = run_promethee_ii(
        decision_matrix=decision_matrix,
        weights=entropy_out["weights"],
        metric_directions=metric_directions,
    )

    return {
        "decision_matrix":          decision_matrix,
        "normalized_matrix":        normalized_matrix,
        "entropies":                entropy_out["entropies"],
        "diversifications":         entropy_out["diversifications"],
        "weights":                  entropy_out["weights"],
        "sigmas":                   promethee_out["sigmas"],
        "preference_index_matrix":  promethee_out["preference_index_matrix"],
        "flows":                    promethee_out["flows"],
        "ranking":                  promethee_out["ranking"],
        "records_used":             metadata["records_used"],
        "records_skipped":          metadata["records_skipped"],
        "s3_records_used":          metadata["s3_records_used"],
    }


def _print_mcda_output(out: dict, label: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")

    if "records_used" in out:
        print(f"\nRecords used:    {out['records_used']}")
        print(f"Records skipped: {out['records_skipped']}")
        if "s3_records_used" in out:
            print(f"S3 records used: {out['s3_records_used']}")

    print("\nDecision matrix:")
    print(out["decision_matrix"].round(6))

    print("\nNormalized matrix:")
    print(out["normalized_matrix"].round(6))

    print("\nEntropies:")
    print(out["entropies"].round(6))

    print("\nDiversifications:")
    print(out["diversifications"].round(6))

    print("\nEntropy weights:")
    print(out["weights"].round(6))

    print("\nSigmas:")
    print(out["sigmas"].round(6))

    print("\nPreference index matrix:")
    print(out["preference_index_matrix"].round(6))

    print("\nFlows:")
    print(out["flows"].round(6))

    print("\nFinal PROMETHEE II ranking:")
    print(out["ranking"].round(6))


if __name__ == "__main__":
    csv_out = mcda_pipeline_from_results_grid("results/results_grid.csv")
    _print_mcda_output(csv_out, "MCDA from results_grid.csv  [controlled benchmark]")

    session_out = mcda_pipeline_from_sessions("research_sessions.jsonl")
    _print_mcda_output(session_out, "MCDA from research_sessions.jsonl  [real user sessions]")
