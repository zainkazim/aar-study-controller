"""Reproducible participant-level inference for the active listening-study data.

The script reads only matched rows with all five answers, averages the four
replicates of each condition within a participant, and writes an analysis
bundle.  It is intentionally data-driven: rerun it unchanged after a merge.

The primary tables use Friedman omnibus tests and paired Wilcoxon signed-rank
tests because the response scales are ordinal.  The five planned comparisons
to measured C1 are Holm adjusted within outcome.  Headphone interaction tests
compare each participant's condition-minus-C1 contrast between randomized
headphone groups; these are exploratory and likewise Holm adjusted within
outcome.  The script does not make an equivalence claim from a nonsignificant
difference: an equivalence margin must be chosen separately before that test.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


QUESTIONS = {"q1": "externalization", "q2": "source_plausibility",
             "q3": "room_similarity", "q4": "room_plausibility", "q5": "liking"}
CONDITIONS = ["C6", "C2", "C3", "C1", "C4", "C5"]
LABELS = {"C1": "measured", "C2": "RT 0.4", "C3": "RT 0.6",
          "C4": "RT 1.4", "C5": "RT 1.8", "C6": "direct"}
PLANNED = ["C6", "C2", "C3", "C4", "C5"]


def fmt(value, digits=4):
    return "" if not math.isfinite(value) else f"{value:.{digits}f}"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holm(p_values):
    """Holm step-down adjusted p values, returned in original order."""
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [math.nan] * len(p_values)
    running = 0.0
    total = len(p_values)
    for rank, (original, p_value) in enumerate(indexed):
        running = max(running, (total - rank) * p_value)
        adjusted[original] = min(1.0, running)
    return adjusted


def load_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        source = list(csv.DictReader(handle))
    kept = []
    for row in source:
        if row.get("match_status") != "matched":
            continue
        try:
            for question in QUESTIONS:
                row[question] = float(row[question])
        except (KeyError, TypeError, ValueError):
            continue
        kept.append(row)
    participants = sorted({row["participant"] for row in kept})
    if len(kept) != len(participants) * 24:
        raise SystemExit("Refusing analysis: each included participant must have 24 valid trials.")
    return kept, participants


def cells(rows, question):
    grouped = defaultdict(list)
    devices = {}
    for row in rows:
        grouped[(row["participant"], row["condition_code"])].append(row[question])
        devices[row["participant"]] = row["device"]
    return {key: float(np.mean(value)) for key, value in grouped.items()}, devices


def ci_and_dz(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    half = float(stats.t.ppf(.975, n - 1) * sd / math.sqrt(n))
    return mean, mean - half, mean + half, (mean / sd if sd else math.nan)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", type=Path, default=root / ".." / "logs" / "study" / "production" / "merged" / "merged_trials.csv")
    parser.add_argument("--out", type=Path, default=root / ".." / "logs" / "study" / "production" / "analysis_current" / "statistical_tests")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, participants = load_rows(args.merged)
    omnibus, contrasts, interactions = [], [], []
    for question, outcome in QUESTIONS.items():
        values, devices = cells(rows, question)
        arrays = [[values[(participant, condition)] for participant in participants] for condition in CONDITIONS]
        chi2, p_value = stats.friedmanchisquare(*arrays)
        omnibus.append({"outcome": outcome, "n_participants": len(participants),
                         "friedman_chi2": fmt(float(chi2)), "df": 5,
                         "p_value": fmt(float(p_value), 6),
                         "kendall_w": fmt(float(chi2) / (len(participants) * 5))})

        outcome_rows = []
        for condition in PLANNED:
            difference = np.array([values[(participant, condition)] - values[(participant, "C1")]
                                   for participant in participants])
            mean, low, high, dz = ci_and_dz(difference)
            try:
                statistic, wilcoxon_p = stats.wilcoxon(difference, alternative="two-sided")
            except ValueError:
                statistic, wilcoxon_p = math.nan, math.nan
            outcome_rows.append({"outcome": outcome, "contrast": f"{condition}-C1",
                                 "alternative": LABELS[condition], "reference": "measured",
                                 "n_participants": len(participants), "mean_difference": fmt(mean),
                                 "ci95_low": fmt(low), "ci95_high": fmt(high), "paired_dz": fmt(dz),
                                 "wilcoxon_statistic": fmt(float(statistic)),
                                 "wilcoxon_p": float(wilcoxon_p)})
        adjusted = holm([row["wilcoxon_p"] for row in outcome_rows])
        for row, adjusted_p in zip(outcome_rows, adjusted):
            row["wilcoxon_holm_p"] = fmt(adjusted_p, 6)
            row["wilcoxon_p"] = fmt(row["wilcoxon_p"], 6)
            contrasts.append(row)

        interaction_rows = []
        device_levels = sorted(set(devices.values()))
        for condition in PLANNED:
            by_device = {device: np.array([values[(participant, condition)] - values[(participant, "C1")]
                                           for participant in participants if devices[participant] == device])
                         for device in device_levels}
            first, second = device_levels
            welch_t, welch_p = stats.ttest_ind(by_device[first], by_device[second], equal_var=False)
            _, mw_p = stats.mannwhitneyu(by_device[first], by_device[second], alternative="two-sided")
            interaction_rows.append({"outcome": outcome, "contrast": f"{condition}-C1",
                                     "device_a": first, "n_a": len(by_device[first]), "mean_a": fmt(float(np.mean(by_device[first]))),
                                     "device_b": second, "n_b": len(by_device[second]), "mean_b": fmt(float(np.mean(by_device[second]))),
                                     "difference_a_minus_b": fmt(float(np.mean(by_device[first]) - np.mean(by_device[second]))),
                                     "welch_t": fmt(float(welch_t)), "welch_p": fmt(float(welch_p), 6),
                                     "mann_whitney_p": float(mw_p)})
        adjusted = holm([row["mann_whitney_p"] for row in interaction_rows])
        for row, adjusted_p in zip(interaction_rows, adjusted):
            row["mann_whitney_holm_p"] = fmt(adjusted_p, 6)
            row["mann_whitney_p"] = fmt(row["mann_whitney_p"], 6)
            interactions.append(row)

    write_csv(args.out / "condition_friedman_tests.csv", omnibus)
    write_csv(args.out / "planned_contrasts_vs_measured_holm.csv", contrasts)
    write_csv(args.out / "exploratory_headphone_interactions_holm.csv", interactions)
    report = ["# Statistical analysis snapshot", "",
              f"- Complete participants: {len(participants)}; valid ratings: {len(rows)}.",
              "- Unit of inference: participant condition mean (four ratings per condition).",
              "- Condition omnibus: Friedman test across all six conditions, separately for each outcome.",
              "- Planned contrasts: each condition versus measured C1 with paired Wilcoxon tests and Holm correction across the five contrasts within outcome.",
              "- Headphone interactions: exploratory two-group tests of participant condition-minus-C1 contrasts; Mann-Whitney p values are Holm corrected across five contrasts within outcome.",
              "- Ratings are ordinal. Means/CIs are descriptive; nonparametric p values are the primary outputs here.",
              "- The script must be rerun unchanged after new participants are merged. A non-significant contrast is not evidence of equivalence without a pre-defined equivalence margin.", "",
              "## Files", "", "- `condition_friedman_tests.csv`", "- `planned_contrasts_vs_measured_holm.csv`", "- `exploratory_headphone_interactions_holm.csv`"]
    (args.out / "STATISTICAL_ANALYSIS_METHODS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote statistical tests for {len(participants)} participants to {args.out}")


if __name__ == "__main__":
    main()
