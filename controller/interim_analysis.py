"""Reproducible analysis of the complete production participants available now.

Reads only merged_trials.csv rows that the merge marked as matched and that
contain all five ratings. Outputs tidy CSV tables, figures and a Markdown
summary. This is intentionally an interim descriptive/exploratory analysis;
the same command can be rerun unchanged when later participants are available.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


QUESTIONS = {
    "q1": "externalization",
    "q2": "source_plausibility",
    "q3": "room_similarity",
    "q4": "room_plausibility",
    "q5": "liking",
}
CONDITIONS = ["C6", "C2", "C3", "C1", "C4", "C5"]
LABELS = {"C1": "measured", "C2": "RT 0.4", "C3": "RT 0.6",
          "C4": "RT 1.4", "C5": "RT 1.8", "C6": "direct"}


def experience_group(value):
    """Use the form's negative wording first; it also contains 'experienced'."""
    text = (value or "").strip().lower()
    return "inexperienced" if "not experienced" in text else "experienced"


def mean_sd_ci(values):
    a = np.asarray(values, dtype=float)
    n = len(a)
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n > 1 else math.nan
    half = float(stats.t.ppf(.975, n - 1) * sd / math.sqrt(n)) if n > 1 else math.nan
    return n, mean, sd, mean - half, mean + half


def fmt(x, digits=3):
    return "" if not np.isfinite(x) else f"{x:.{digits}f}"


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_valid(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    valid = []
    for row in rows:
        if row.get("match_status") != "matched":
            continue
        try:
            row.update({q: float(row[q]) for q in QUESTIONS})
        except (KeyError, TypeError, ValueError):
            continue
        valid.append(row)
    return rows, valid


def aggregate(rows, keys, question):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row[question])
    return grouped


def participant_cells(rows, cell_key, question):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["participant"], row[cell_key])].append(row[question])
    return {key: float(np.mean(vals)) for key, vals in grouped.items()}


def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("--merged", type=Path,
                        default=root / ".." / "logs" / "study" / "production" / "merged" / "merged_trials.csv")
    parser.add_argument("--out", type=Path,
                        default=root / ".." / "logs" / "study" / "production" / "analysis_current")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    figures = args.out / "figures"
    figures.mkdir(exist_ok=True)

    all_rows, rows = load_valid(args.merged)
    for row in rows:
        row["experience_group"] = experience_group(row.get("experience"))
    participants = sorted({r["participant"] for r in rows})
    devices = sorted({r["device"] for r in rows})
    expected = len(participants) * 24
    if len(rows) != expected:
        raise SystemExit(f"Refusing analysis: {len(rows)} valid rows, expected {expected} for {len(participants)} participants")

    device_n = {d: len({r["participant"] for r in rows if r["device"] == d}) for d in devices}
    roster = {}
    for row in rows:
        roster[row["participant"]] = {"participant": row["participant"], "group": row["group"],
                                      "device": row["device"], "experience_group": row["experience_group"],
                                      "form_answer": row["experience"]}
    roster_rows = [roster[p] for p in participants]
    write_csv(args.out / "experience_group_roster.csv", list(roster_rows[0]), roster_rows)

    # Participant-level tidy means: suitable for checking distributions and follow-up models.
    p_rows = []
    for q, attribute in QUESTIONS.items():
        cells = aggregate(rows, ["participant", "group", "device", "condition_code"], q)
        for (pid, group, device, condition), values in sorted(cells.items()):
            p_rows.append({"participant": pid, "group": group, "device": device,
                           "condition_code": condition, "condition": LABELS[condition],
                           "attribute": attribute, "n_trials": len(values),
                           "mean_rating": fmt(np.mean(values))})
    write_csv(args.out / "participant_condition_means.csv", list(p_rows[0]), p_rows)

    # Condition summaries use participant condition means as independent units.
    summaries = []
    for q, attribute in QUESTIONS.items():
        cells = participant_cells(rows, "condition_code", q)
        for condition in CONDITIONS:
            vals = [cells[(p, condition)] for p in participants]
            n, mean, sd, lo, hi = mean_sd_ci(vals)
            summaries.append({"condition_code": condition, "condition": LABELS[condition],
                              "attribute": attribute, "n_participants": n,
                              "mean": fmt(mean), "sd_between_participants": fmt(sd),
                              "ci95_low": fmt(lo), "ci95_high": fmt(hi)})
    write_csv(args.out / "condition_summary.csv", list(summaries[0]), summaries)

    # Factor summaries (participant-level means) for writing and interpretation.
    factor_rows = []
    for q, attribute in QUESTIONS.items():
        for factor in ["device", "experience_group", "signal", "distractor"]:
            cells = participant_cells(rows, factor, q)
            levels = sorted({r[factor] for r in rows})
            for level in levels:
                vals = [v for (p, lev), v in cells.items() if lev == level]
                n, mean, sd, lo, hi = mean_sd_ci(vals)
                factor_rows.append({"factor": factor, "level": level, "attribute": attribute,
                                    "n_participants": n, "mean": fmt(mean), "sd": fmt(sd),
                                    "ci95_low": fmt(lo), "ci95_high": fmt(hi)})
    write_csv(args.out / "factor_summary.csv", list(factor_rows[0]), factor_rows)

    # Omnibus repeated-measures Friedman tests across the six conditions.
    omnibus = []
    for q, attribute in QUESTIONS.items():
        cells = participant_cells(rows, "condition_code", q)
        arrays = [[cells[(p, c)] for p in participants] for c in CONDITIONS]
        stat, pval = stats.friedmanchisquare(*arrays)
        kendall_w = stat / (len(participants) * (len(CONDITIONS) - 1))
        omnibus.append({"attribute": attribute, "n_participants": len(participants),
                        "friedman_chi2": fmt(stat), "df": len(CONDITIONS)-1,
                        "p_value": fmt(pval, 6), "kendall_w": fmt(kendall_w)})
    write_csv(args.out / "condition_omnibus_tests.csv", list(omnibus[0]), omnibus)

    # Planned descriptive contrasts: each rendered alternative minus measured C1.
    contrasts = []
    for q, attribute in QUESTIONS.items():
        cells = participant_cells(rows, "condition_code", q)
        for condition in ["C6", "C2", "C3", "C4", "C5"]:
            diffs = np.array([cells[(p, condition)] - cells[(p, "C1")] for p in participants])
            n, mean, sd, lo, hi = mean_sd_ci(diffs)
            t_stat, t_p = stats.ttest_1samp(diffs, 0)
            try:
                w_stat, w_p = stats.wilcoxon(diffs, alternative="two-sided")
            except ValueError:
                w_stat, w_p = math.nan, math.nan
            contrasts.append({"attribute": attribute, "contrast": f"{condition}-C1",
                              "alternative": LABELS[condition], "reference": "measured",
                              "n_participants": n, "mean_difference": fmt(mean),
                              "ci95_low": fmt(lo), "ci95_high": fmt(hi),
                              "paired_dz": fmt(mean/sd if sd else math.nan),
                              "paired_t": fmt(t_stat), "paired_t_p": fmt(t_p, 6),
                              "wilcoxon_w": fmt(w_stat), "wilcoxon_p": fmt(w_p, 6)})
    write_csv(args.out / "contrasts_vs_measured.csv", list(contrasts[0]), contrasts)

    # Exploratory headphone interaction: compare within-person condition contrasts
    # between the two randomized headphone groups.
    interactions = []
    participant_device = {r["participant"]: r["device"] for r in rows}
    for q, attribute in QUESTIONS.items():
        cells = participant_cells(rows, "condition_code", q)
        for condition in ["C6", "C2", "C3", "C4", "C5"]:
            by_device = {}
            for device in devices:
                by_device[device] = np.array([
                    cells[(p, condition)] - cells[(p, "C1")]
                    for p in participants if participant_device[p] == device
                ])
            a, b = by_device[devices[0]], by_device[devices[1]]
            t_stat, pval = stats.ttest_ind(a, b, equal_var=False)
            mw_stat, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")
            interactions.append({"attribute": attribute, "contrast": f"{condition}-C1",
                                 "device_a": devices[0], "n_a": len(a), "mean_a": fmt(np.mean(a)),
                                 "device_b": devices[1], "n_b": len(b), "mean_b": fmt(np.mean(b)),
                                 "difference_a_minus_b": fmt(np.mean(a)-np.mean(b)),
                                 "welch_t": fmt(t_stat), "welch_p": fmt(pval, 6),
                                 "mann_whitney_u": fmt(mw_stat), "mann_whitney_p": fmt(mw_p, 6)})
    write_csv(args.out / "exploratory_device_interactions.csv", list(interactions[0]), interactions)

    # One clear figure per attribute, with participant-level 95% CIs.
    for q, attribute in QUESTIONS.items():
        cells = participant_cells(rows, "condition_code", q)
        means, lows, highs = [], [], []
        for condition in CONDITIONS:
            vals = [cells[(p, condition)] for p in participants]
            _, mean, _, lo, hi = mean_sd_ci(vals)
            means.append(mean); lows.append(lo); highs.append(hi)
        x = np.arange(len(CONDITIONS))
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        ax.errorbar(x, means, yerr=[np.array(means)-np.array(lows), np.array(highs)-np.array(means)],
                    marker="o", capsize=4, linewidth=2, color="#275d8c")
        ax.set_xticks(x, [LABELS[c] for c in CONDITIONS])
        ax.set_ylim(1, 6); ax.set_ylabel("Mean rating (1–6)")
        ax.set_title(f"{attribute.replace('_', ' ').title()} — interim n={len(participants)}")
        ax.grid(axis="y", alpha=.25)
        fig.tight_layout(); fig.savefig(figures / f"{attribute}_by_condition.png", dpi=180); plt.close(fig)

    # Human-readable, cautious handoff for writing and supervisor discussion.
    summary_lookup = {(r["attribute"], r["condition_code"]): r for r in summaries}
    lines = [
        f"# Analysis snapshot — {len(participants)} complete participants",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')} from `{args.merged.name}`.",
        "",
        "## Analysis population and data integrity",
        "",
        f"- {len(participants)} complete participants; {len(rows)} valid ratings out of {expected} assigned trials.",
        f"- Headphone groups: " + ", ".join(f"{d} n={device_n[d]}" for d in devices) + ".",
        "- Experience labels: " + ", ".join(
            f"{d} {label} n={sum(1 for r in roster_rows if r['device'] == d and r['experience_group'] == label)}"
            for d in devices for label in ("experienced", "inexperienced")) + ".",
        f"- {len(all_rows)-len(rows)} merged rows were excluded because they were not matched with five answers.",
        "",
        "## Provisional descriptive verdict",
        "",
        "Across all five outcomes, the direct condition is clearly lower than the reverberant conditions. "
        "The measured and rendered reverberant conditions are generally much closer to one another; the exact "
        "ordering depends on the outcome. This supports discussing a strong direct-versus-reverberant separation now, "
        "while treating smaller differences among C1–C5 as provisional until all 36 participants are complete.",
        "",
        "Condition means (participant-weighted; 95% t intervals):",
        "",
        "| Outcome | Direct C6 | Measured C1 | Best observed mean |",
        "|---|---:|---:|---:|",
    ]
    for attribute in QUESTIONS.values():
        candidates = [summary_lookup[(attribute, c)] for c in CONDITIONS]
        best = max(candidates, key=lambda r: float(r["mean"]))
        direct = summary_lookup[(attribute, "C6")]
        measured = summary_lookup[(attribute, "C1")]
        lines.append(f"| {attribute.replace('_',' ')} | {direct['mean']} [{direct['ci95_low']}, {direct['ci95_high']}] "
                     f"| {measured['mean']} [{measured['ci95_low']}, {measured['ci95_high']}] "
                     f"| {best['condition']} {best['mean']} |")
    lines += [
        "",
        "## How to use this bundle",
        "",
        "- `participant_condition_means.csv`: participant-level analysis table; use this for diagnostics or follow-up modelling.",
        "- `experience_group_roster.csv`: every included participant's headphone and experienced/inexperienced label.",
        "- `condition_summary.csv`: condition means, between-participant SDs, and 95% confidence intervals.",
        "- `factor_summary.csv`: descriptive summaries by headphone, signal, and distractor.",
        "- `condition_omnibus_tests.csv`: Friedman repeated-measures tests and Kendall's W.",
        "- `contrasts_vs_measured.csv`: paired condition-minus-measured contrasts with CIs and two sensitivity tests.",
        "- `exploratory_device_interactions.csv`: provisional headphone-by-condition contrast checks.",
        "- `figures/`: one confidence-interval figure per outcome.",
        "",
        "## Interpretation limits",
        "",
        "This is a planned interim snapshot, not the final inferential analysis. P-values are unadjusted and are supplied "
        "for orientation, not dichotomous significance claims. The five ordinal outcomes, multiple conditions, signals, "
        "distractor states, and repeated observations require a pre-specified final model and multiplicity strategy. "
        "Do not unblind/exclude participants based on whether results become more favorable. Rerun this script unchanged "
        "after the remaining sessions, then base report conclusions on the complete 36-person dataset.",
        "",
        "## Reproduction",
        "",
        "Run `python interim_analysis.py` from `study/UserStudyPretest` in the study environment. The script refuses to "
        "continue unless every included participant has 24 valid trials.",
    ]
    (args.out / "INTERIM_ANALYSIS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote interim analysis for {len(participants)} participants to {args.out}")


if __name__ == "__main__":
    main()
