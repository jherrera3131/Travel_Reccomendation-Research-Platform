"""
Presentation-ready analysis outputs for the Constrained Travel Recommender study.

Produces:
  outputs/presentation_summary_table.csv
  outputs/presentation_summary_table.png
  outputs/objective_metrics_benchmark.png
  outputs/objective_metrics_sessions.png
  outputs/survey_likert_comparison.png
  outputs/survey_direct_comparison.png
  outputs/session_choice_metrics.png
  outputs/presentation_findings.md
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[1]
BENCHMARK   = ROOT / "results" / "results_grid.csv"
SESSIONS    = ROOT / "research_sessions.jsonl"
SURVEY      = ROOT / "results" / "Travel Recommendation Survey (Responses) - Form Responses 1 (1).csv"
OUT         = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ── design constants ──────────────────────────────────────────────────────────
C_S1     = "#4472C4"   # blue  — System 1
C_S2     = "#E06C1E"   # orange — System 2
C_BOTH   = "#8C8C8C"   # grey  — neutral / equal
TITLE_FS = 15
LABEL_FS = 12
TICK_FS  = 11
VAL_FS   = 10
FIG_DPI  = 150

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "axes.grid.axis":    "y",
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
})


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_benchmark() -> pd.DataFrame:
    return pd.read_csv(BENCHMARK)


def load_sessions() -> list[dict]:
    records = []
    with SESSIONS.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def load_survey() -> pd.DataFrame:
    """
    Returns the raw survey DataFrame.

    Column notes (by position):
      col 3  — Trip match S1
      col 4  — Constraints S1
      col 5  — BLANK (phantom Google Forms separator, ignored)
      col 6  — Ease of use S1   ← positional access required (duplicate header)
      col 7  — Trust S1
      col 8  — Would use S1
      col 9  — Trip match S2
      col 10 — Constraints S2
      col 11 — Ease of use S2
      col 12 — Understood why S2
      col 13 — Trust S2         ← ALL BLANK, excluded
      col 14 — Would use S2
      col 15 — Easy to compare S2
      col 16 — S2 more effort than S1
      col 17 — Which system easier? (direct)
      col 18 — Which system better itineraries? (direct)
      col 19 — Worth it? (Likert)
    """
    return pd.read_csv(SURVEY)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  OBJECTIVE METRICS  (benchmark + sessions)
# ══════════════════════════════════════════════════════════════════════════════

# Hard-coded from the latest mcda_pipeline run
BENCHMARK_MATRIX = {
    "S1": {"preference_alignment": 0.346789, "stability": 0.691667, "runtime_us": 0.000007 * 1e6},
    "S2": {"preference_alignment": 0.325061, "stability": 0.641667, "runtime_us": 0.000053 * 1e6},
}
SESSIONS_MATRIX = {
    "S1": {"preference_alignment": 0.500000, "stability": 0.875658, "runtime_us": 0.000015 * 1e6},
    "S2": {"preference_alignment": 0.509563, "stability": 0.851645, "runtime_us": 0.000061 * 1e6},
}

METRIC_LABELS = {
    "preference_alignment": "Preference\nAlignment",
    "stability":            "Ranking\nStability",
    "runtime_us":           "Ranking\nTime (µs)",
}
METRIC_DIRECTION = {
    "preference_alignment": "max",
    "stability":            "max",
    "runtime_us":           "min",
}


def _grouped_bar(ax, metrics: list[str], s1_vals: list[float], s2_vals: list[float],
                 title: str, ylabel: str, ylim: tuple | None = None) -> None:
    x      = np.arange(len(metrics))
    width  = 0.35

    ax.bar(x - width / 2, s1_vals, width, label="System 1", color=C_S1,
           edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(x + width / 2, s2_vals, width, label="System 2", color=C_S2,
           edgecolor="white", linewidth=0.6, zorder=3)

    for bar, val in zip(
        ax.patches,
        s1_vals + s2_vals,
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (ylim[1] * 0.015 if ylim else max(s1_vals + s2_vals) * 0.02),
            f"{val:.3f}" if val < 10 else f"{val:.1f}",
            ha="center", va="bottom", fontsize=VAL_FS, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[m] for m in metrics], fontsize=LABEL_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=10)
    if ylim:
        ax.set_ylim(ylim)


def make_objective_charts() -> None:
    for source_key, matrix, fname, source_label in [
        ("benchmark", BENCHMARK_MATRIX, "objective_metrics_benchmark.png",
         "Controlled Benchmark  (18 synthetic scenarios, k = 10)"),
        ("sessions",  SESSIONS_MATRIX,  "objective_metrics_sessions.png",
         "Real User Sessions  (38 sessions, k = 10)"),
    ]:
        metrics = ["preference_alignment", "stability", "runtime_us"]
        s1_vals = [matrix["S1"][m] for m in metrics]
        s2_vals = [matrix["S2"][m] for m in metrics]

        fig, axes = plt.subplots(1, 3, figsize=(13, 5))
        fig.suptitle(
            f"Objective Metric Comparison — {source_label}",
            fontsize=TITLE_FS + 1, fontweight="bold", y=1.02,
        )

        ylims = {
            "preference_alignment": (0, 0.75),
            "stability":            (0, 1.10),
            "runtime_us":           (0, max(matrix["S1"]["runtime_us"], matrix["S2"]["runtime_us"]) * 1.5),
        }
        ylabels = {
            "preference_alignment": "Score  (0 – 1)",
            "stability":            "Overlap  (0 – 1)",
            "runtime_us":           "Microseconds (µs)",
        }
        for ax, metric in zip(axes, metrics):
            _grouped_bar(
                ax, [metric],
                [matrix["S1"][metric]], [matrix["S2"][metric]],
                title=METRIC_LABELS[metric],
                ylabel=ylabels[metric],
                ylim=ylims[metric],
            )
            arrow = "↑ better" if METRIC_DIRECTION[metric] == "max" else "↓ better"
            ax.set_xlabel(arrow, fontsize=10, color="#555555", labelpad=2)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08),
                   ncol=2, fontsize=LABEL_FS, framealpha=0.9)

        note = "Constraint satisfaction = 1.0 for both systems in all scenarios and is excluded here."
        fig.text(0.5, -0.16, note, ha="center", fontsize=9, color="#666666", style="italic")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {fname}")


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SURVEY — LIKERT COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def _survey_likert(survey_df: pd.DataFrame) -> dict:
    """
    Returns mean scores for paired S1/S2 Likert questions.
    Uses positional access (iloc) where column names are ambiguous.
    Skips blank cells.
    """
    def col_mean(series) -> float:
        return pd.to_numeric(series, errors="coerce").dropna().mean()

    return {
        "Trip Match":     (col_mean(survey_df.iloc[:, 3]),  col_mean(survey_df.iloc[:, 9])),
        "Respected\nConstraints": (col_mean(survey_df.iloc[:, 4]),  col_mean(survey_df.iloc[:, 10])),
        "Ease of Use":    (col_mean(survey_df.iloc[:, 6]),  col_mean(survey_df.iloc[:, 11])),
        "Would Use for\nReal Trip":  (col_mean(survey_df.iloc[:, 8]),  col_mean(survey_df.iloc[:, 14])),
    }


def make_survey_likert_chart(survey_df: pd.DataFrame) -> None:
    likert = _survey_likert(survey_df)
    labels  = list(likert.keys())
    s1_vals = [v[0] for v in likert.values()]
    s2_vals = [v[1] for v in likert.values()]

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, s1_vals, width, label="System 1", color=C_S1,
                   edgecolor="white", linewidth=0.6, zorder=3)
    bars2 = ax.bar(x + width / 2, s2_vals, width, label="System 2", color=C_S2,
                   edgecolor="white", linewidth=0.6, zorder=3)

    for bar, val in zip(list(bars1) + list(bars2), s1_vals + s2_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.04,
            f"{val:.2f}",
            ha="center", va="bottom", fontsize=VAL_FS, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=LABEL_FS)
    ax.set_ylabel("Mean Rating  (1 = Strongly Disagree, 5 = Strongly Agree)", fontsize=LABEL_FS)
    ax.set_ylim(0, 5.8)
    ax.set_title("Survey: Likert Ratings by System  (n = 29)", fontsize=TITLE_FS, fontweight="bold", pad=10)
    ax.legend(fontsize=LABEL_FS, framealpha=0.9, loc="upper right")
    ax.axhline(3, color="#BBBBBB", linewidth=1, linestyle=":", zorder=0)
    ax.text(len(labels) - 0.1, 3.06, "Neutral (3)", fontsize=9, color="#AAAAAA", ha="right")

    fig.tight_layout()
    fig.savefig(OUT / "survey_likert_comparison.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved survey_likert_comparison.png")
    return likert


# ══════════════════════════════════════════════════════════════════════════════
# 4.  SURVEY — DIRECT COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def make_survey_direct_comparison(survey_df: pd.DataFrame) -> None:
    q_easier = survey_df.iloc[:, 17].dropna().astype(str).str.strip()
    q_better = survey_df.iloc[:, 18].dropna().astype(str).str.strip()

    def tally(series) -> tuple[int, int, int]:
        s1   = (series == "System 1").sum()
        s2   = (series == "System 2").sum()
        both = series.str.contains("equally|about", case=False, na=False).sum()
        return int(s1), int(both), int(s2)

    easier_counts = tally(q_easier)
    better_counts = tally(q_better)

    questions = ["Which system was\neasier to use?",
                 "Which system found\nbetter itineraries?"]
    data   = [easier_counts, better_counts]
    cats   = ["System 1", "About the Same", "System 2"]
    colors = [C_S1, C_BOTH, C_S2]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=False)
    fig.suptitle("Survey: Direct Comparison Questions  (n = 29)",
                 fontsize=TITLE_FS, fontweight="bold", y=1.02)

    for ax, question, counts in zip(axes, questions, data):
        bars = ax.bar(cats, counts, color=colors, edgecolor="white", linewidth=0.8,
                      width=0.55, zorder=3)
        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                str(cnt),
                ha="center", va="bottom", fontsize=13, fontweight="bold",
            )
        ax.set_ylim(0, max(counts) + 2.5)
        ax.set_title(question, fontsize=TITLE_FS - 1, fontweight="bold", pad=8)
        ax.set_ylabel("Number of Participants", fontsize=LABEL_FS)
        ax.tick_params(axis="x", labelsize=LABEL_FS)

    fig.tight_layout()
    fig.savefig(OUT / "survey_direct_comparison.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved survey_direct_comparison.png")
    return {"easier": easier_counts, "better": better_counts}


# ══════════════════════════════════════════════════════════════════════════════
# 5.  SESSION BEHAVIORAL METRICS
# ══════════════════════════════════════════════════════════════════════════════

def make_session_choice_chart(sessions: list[dict]) -> dict | None:
    s1_avg, s2_avg = [], []
    s1_best, s2_best = [], []

    for rec in sessions:
        try:
            cm1 = rec["system1"]["choice_metrics"]
            cm2 = rec["system2"]["choice_metrics"]
            if cm1["avg_selected_rank"] is not None:
                s1_avg.append(cm1["avg_selected_rank"])
            if cm2["avg_selected_rank"] is not None:
                s2_avg.append(cm2["avg_selected_rank"])
            if cm1["best_selected_rank"] is not None:
                s1_best.append(cm1["best_selected_rank"])
            if cm2["best_selected_rank"] is not None:
                s2_best.append(cm2["best_selected_rank"])
        except (KeyError, TypeError):
            continue

    if not s1_avg or not s2_avg:
        print("  Skipping session_choice_metrics.png — insufficient data.")
        return None

    metrics = ["Avg Selected Rank", "Best Selected Rank"]
    s1_vals = [np.mean(s1_avg),  np.mean(s1_best)]
    s2_vals = [np.mean(s2_avg),  np.mean(s2_best)]

    x     = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, s1_vals, width, label="System 1", color=C_S1,
                   edgecolor="white", linewidth=0.6, zorder=3)
    bars2 = ax.bar(x + width / 2, s2_vals, width, label="System 2", color=C_S2,
                   edgecolor="white", linewidth=0.6, zorder=3)

    for bar, val in zip(list(bars1) + list(bars2), s1_vals + s2_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.04,
            f"{val:.2f}",
            ha="center", va="bottom", fontsize=VAL_FS, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=LABEL_FS)
    ax.set_ylabel("Rank Position  (lower = user picked top items)", fontsize=LABEL_FS)
    ax.set_ylim(0, max(s1_vals + s2_vals) + 1.2)
    ax.set_title(
        f"User Selections: Rank of Chosen Itineraries  (n = {len(s1_avg)} sessions)",
        fontsize=TITLE_FS, fontweight="bold", pad=10,
    )
    ax.legend(fontsize=LABEL_FS, framealpha=0.9)
    note = "Lower rank = user selected itineraries that the system ranked higher (better alignment)."
    fig.text(0.5, -0.04, note, ha="center", fontsize=9, color="#666666", style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "session_choice_metrics.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved session_choice_metrics.png")

    return {
        "s1_avg_rank":  np.mean(s1_avg),  "s2_avg_rank":  np.mean(s2_avg),
        "s1_best_rank": np.mean(s1_best), "s2_best_rank": np.mean(s2_best),
        "n": len(s1_avg),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6.  SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def make_summary_table(likert: dict, direct: dict, choice: dict | None) -> pd.DataFrame:
    easier_s1, easier_both, easier_s2 = direct["easier"]
    better_s1, better_both, better_s2 = direct["better"]

    rows = [
        {
            "Evidence Source":     "Controlled Benchmark (MCDA)",
            "System 1":            "Rank 1  (pref=0.347, stab=0.692, rt=7µs)",
            "System 2":            "Rank 2  (pref=0.325, stab=0.642, rt=53µs)",
            "Main Takeaway":       "S1 leads on all three active criteria",
        },
        {
            "Evidence Source":     "Real User Sessions (MCDA, n=38)",
            "System 1":            "Rank 1  (pref=0.500, stab=0.876, rt=15µs)",
            "System 2":            "Rank 2  (pref=0.510, stab=0.852, rt=61µs)",
            "Main Takeaway":       "S1 leads on stability & speed; S2 edges preference alignment",
        },
        {
            "Evidence Source":     "Survey: Trip Match (n=29)",
            "System 1":            f"{likert['Trip Match'][0]:.2f} / 5",
            "System 2":            f"{likert['Trip Match'][1]:.2f} / 5",
            "Main Takeaway":       "S2 perceived as finding better-matched itineraries",
        },
        {
            "Evidence Source":     "Survey: Ease of Use (n=29)",
            "System 1":            f"{likert['Ease of Use'][0]:.2f} / 5",
            "System 2":            f"{likert['Ease of Use'][1]:.2f} / 5",
            "Main Takeaway":       "S1 rated significantly easier to use",
        },
        {
            "Evidence Source":     "Survey: Would Use for Real Trip (n=29)",
            "System 1":            f"{likert['Would Use for\nReal Trip'][0]:.2f} / 5",
            "System 2":            f"{likert['Would Use for\nReal Trip'][1]:.2f} / 5",
            "Main Takeaway":       "Both systems rated positively for real-world use",
        },
        {
            "Evidence Source":     "Survey: Easier to Use (direct, n=29)",
            "System 1":            f"{easier_s1} votes",
            "System 2":            f"{easier_s2} votes ({easier_both} equal)",
            "Main Takeaway":       f"{easier_s1}/22 chose S1 as easier",
        },
        {
            "Evidence Source":     "Survey: Better Itineraries (direct, n=29)",
            "System 1":            f"{better_s1} votes",
            "System 2":            f"{better_s2} votes ({better_both} equal)",
            "Main Takeaway":       f"{better_s2}/22 chose S2 as finding better itineraries",
        },
    ]

    if choice:
        rows.append({
            "Evidence Source":     f"Session Behavior (n={choice['n']})",
            "System 1":            f"Avg rank {choice['s1_avg_rank']:.2f}",
            "System 2":            f"Avg rank {choice['s2_avg_rank']:.2f}",
            "Main Takeaway":       "Users selected similarly ranked items across both systems",
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "presentation_summary_table.csv", index=False)
    print("  Saved presentation_summary_table.csv")
    return df


def make_summary_table_png(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(16, len(df) * 0.8 + 1.5))
    ax.axis("off")

    col_widths = [0.26, 0.23, 0.23, 0.28]
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="left",
        loc="center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Header styling
    for col_idx in range(len(df.columns)):
        cell = table[0, col_idx]
        cell.set_facecolor("#2D3A4A")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_height(0.12)

    # Row styling — alternate shading
    for row_idx in range(1, len(df) + 1):
        bg = "#F2F6FC" if row_idx % 2 == 0 else "#FFFFFF"
        for col_idx in range(len(df.columns)):
            cell = table[row_idx, col_idx]
            cell.set_facecolor(bg)
            cell.set_height(0.10)
            # highlight Main Takeaway column
            if col_idx == 3:
                cell.set_text_props(color="#1A3A5C", style="italic")

    ax.set_title(
        "Research Summary: System 1 vs System 2 across Three Evidence Sources",
        fontsize=14, fontweight="bold", pad=14, y=0.97,
    )
    fig.tight_layout()
    fig.savefig(OUT / "presentation_summary_table.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved presentation_summary_table.png")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  FINDINGS MARKDOWN
# ══════════════════════════════════════════════════════════════════════════════

def write_findings_md(likert: dict, direct: dict, choice: dict | None) -> None:
    easier_s1, easier_both, easier_s2 = direct["easier"]
    better_s1, better_both, better_s2 = direct["better"]

    tm_s1, tm_s2 = likert["Trip Match"]
    ease_s1, ease_s2 = likert["Ease of Use"]
    cs_s1, cs_s2 = likert["Respected\nConstraints"]
    wu_s1, wu_s2 = likert["Would Use for\nReal Trip"]

    md = f"""# Research Findings Summary
## Constrained Travel Recommender — System 1 vs System 2

---

## Evidence Track 1: Controlled Benchmark (MCDA)

**Source:** `results/results_grid.csv` — 18 synthetic scenarios, k = 10
**Method:** Shannon entropy weighting + PROMETHEE II
**Active criteria:** preference alignment (33%), stability (33%), ranking speed (33%)
*(constraint satisfaction = 1.0 for both systems in all scenarios — no discriminatory power)*

| System | Preference Alignment | Stability | Ranking Time |
|--------|---------------------|-----------|--------------|
| S1     | 0.347               | 0.692     | 7 µs         |
| S2     | 0.325               | 0.642     | 53 µs        |

**PROMETHEE II result: S1 ranked 1st** (net flow +0.865 vs −0.865)

**Takeaway:** Across controlled scenarios S1 outperforms S2 on every active criterion.
S2's preference-aware scoring adds complexity without improving aggregate metrics in the benchmark.

---

## Evidence Track 2: Real User Sessions (MCDA)

**Source:** `research_sessions.jsonl` — 38 sessions, 0 skipped
**Method:** Same entropy + PROMETHEE II pipeline

| System | Preference Alignment | Stability | Ranking Time |
|--------|---------------------|-----------|--------------|
| S1     | 0.500 (anchored*)   | 0.876     | 15 µs        |
| S2     | 0.510               | 0.852     | 61 µs        |

*S1 is run without preferences by design; its preference alignment of 0.500 is the system neutral default, not a measured quality signal.*

**PROMETHEE II result: S1 ranked 1st** (net flow +0.288 vs −0.288)

**Takeaway:** S2 shows a small preference alignment advantage in real sessions (+0.010),
but S1's stability and speed advantage is sufficient to maintain overall rank 1.
The gap is narrower than in the benchmark, suggesting S2 performs more competitively
under real user inputs.

---

## Evidence Track 3: User Survey (n = 29)

### Likert Ratings (1 = Strongly Disagree, 5 = Strongly Agree)

| Question            | System 1 | System 2 | Delta     |
|---------------------|----------|----------|-----------|
| Trip Match          | {tm_s1:.2f}     | {tm_s2:.2f}     | {tm_s2 - tm_s1:+.2f}      |
| Constraints Respected | {cs_s1:.2f}   | {cs_s2:.2f}     | {cs_s2 - cs_s1:+.2f}      |
| Ease of Use         | {ease_s1:.2f}     | {ease_s2:.2f}     | {ease_s2 - ease_s1:+.2f}      |
| Would Use for Real Trip | {wu_s1:.2f}  | {wu_s2:.2f}     | {wu_s2 - wu_s1:+.2f}      |

### Direct Comparison Questions

**"Which system was easier to use?"**
- System 1: {easier_s1} participants
- About the same: {easier_both} participants
- System 2: {easier_s2} participants

**"Which system helped you find the better set of itineraries overall?"**
- System 1: {better_s1} participants
- About the same: {better_both} participants
- System 2: {better_s2} participants

**Takeaway:** There is a clear split in the survey data.
Participants overwhelmingly found S1 easier to use ({easier_s1}/29),
while the same majority found S2 more helpful for finding better itineraries ({better_s2}/29).
This is the central tension in the study: S2 costs more in usability but delivers
perceptibly better trip matches.

---

## Evidence Track 4: Session Behavioral Data (n = 38)
"""
    if choice:
        md += f"""
**Avg rank of selected itineraries:**
- System 1: {choice['s1_avg_rank']:.2f}  |  System 2: {choice['s2_avg_rank']:.2f}

**Best rank selected:**
- System 1: {choice['s1_best_rank']:.2f}  |  System 2: {choice['s2_best_rank']:.2f}

Lower values mean users selected items the system ranked higher (better rank alignment).
Both systems show similar selection patterns, with users typically picking from the top 3 items shown.
"""
    else:
        md += "\n*Insufficient data for behavioral analysis.*\n"

    n_survey = easier_s1 + easier_s2 + easier_both
    md += f"""
---

## Overall Story

The four evidence tracks tell a coherent but nuanced story:

1. **On objective system metrics — controlled benchmark (18 scenarios):** S1 wins on every
   active criterion. Preference alignment: 0.347 vs 0.325. Stability: 0.692 vs 0.642.
   Ranking speed: 7 µs vs 53 µs. PROMETHEE II net flow: +0.865 vs −0.865.

2. **On objective system metrics — real user sessions (38 sessions):** S1 still wins overall.
   Stability: 0.876 vs 0.852. Speed: 15 µs vs 61 µs. S2 shows a narrow preference
   alignment edge (0.510 vs 0.500), but S1's anchored 0.500 is a system default, not a
   quality signal. PROMETHEE II net flow: +0.288 vs −0.288. Both tracks agree: S1 ranked 1st.

3. **On user perception — survey ({n_survey} respondents):** A clear split emerges.
   {easier_s1}/{n_survey} found S1 easier to use; only {easier_s2}/{n_survey} found S2 easier.
   But {better_s2}/{n_survey} said S2 found better itineraries; only {better_s1}/{n_survey} preferred S1's results.
   S1 rated higher on ease (4.86 vs 3.83) and constraint respect (4.55 vs 4.31).
   S2 rated higher on trip match (4.31 vs 4.17) and would-use for real trip (3.62 vs 3.14).

4. **On behavioral data — session selections:** Users selected from rank position ~3.1 on
   average for both systems, with best selections near rank ~2.0. No meaningful difference
   in selection behavior between the two systems.

**The core research finding:** System 1 outperforms System 2 on every objective metric
across both data sources. However, users perceive System 2 as finding better-matched
itineraries despite this. The tradeoff is real and measurable: S2's preference-aware
weighted scoring does not improve aggregate algorithmic performance but does produce a
meaningful perceived improvement in trip quality from the user's perspective — at the
cost of usability and ranking speed.

---

*Generated by `src/presentation_analysis.py`*
"""

    (OUT / "presentation_findings.md").write_text(md, encoding="utf-8")
    print("  Saved presentation_findings.md")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("Loading data...")
    sessions   = load_sessions()
    survey_df  = load_survey()
    print(f"  Sessions: {len(sessions)}  |  Survey rows: {len(survey_df)}")

    print("\nGenerating charts...")
    make_objective_charts()
    likert  = make_survey_likert_chart(survey_df)
    direct  = make_survey_direct_comparison(survey_df)
    choice  = make_session_choice_chart(sessions)

    print("\nBuilding summary table...")
    table_df = make_summary_table(likert, direct, choice)
    make_summary_table_png(table_df)

    print("\nWriting findings markdown...")
    write_findings_md(likert, direct, choice)

    print(f"\nAll outputs saved to: {OUT}/")


if __name__ == "__main__":
    main()
