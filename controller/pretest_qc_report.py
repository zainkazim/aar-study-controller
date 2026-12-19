"""QUALITY CONTROL: cumulative plots and a per participant report.

Written 2026-09-16. It runs after every participant whose data have been merged,
and it always recomputes over the WHOLE dataset, not just the newest person.

What counts as a rating

  Only a trial the merge called `matched`, with all five answers present. That
  means a single answer belonging to the attempt the operator confirmed.
  Duplicates, answers belonging to another attempt, flagged trials, missing
  answers and trials never confirmed are NOT ratings. They are counted and
  listed in the report, and they never enter a plot, a mean or a standard
  deviation.

What it never does

  It never excludes a participant and never calls anyone's data invalid.
  Repeated or extreme ratings are reported with their context, because a genuine
  ceiling or floor effect looks exactly like careless answering in a summary
  table. A reviewed exclusion is a decision you make by hand in exclusions.csv,
  and the second set of plots is then written beside the first, with both kept.

Outputs, under logs/study/<session type>/qc/

  qc_report.md                    the whole dataset, then every participant
  participant_reports/<id>.md    quick per-participant submission/QC summary
  participant_flags.csv           one row per participant, all the counts
  unresolved_and_incomplete.csv   every trial that is not a rating, and why
  plots/overall/                  cumulative plots across both headphone groups
  plots/G1_Mushroom/              cumulative plots for the open-headphone group
  plots/G2_DT770/                 cumulative plots for the closed-headphone group
  plots/participants/G1_Mushroom/ one page per open-headphone participant
  plots/participants/G2_DT770/    one page per closed-headphone participant
  plots/*/experience/             full plot suites by experience group
  reviewed_exclusions/            the same plots with exclusions.csv applied,
                                  written only when that file exists

Usage

  python pretest_qc_report.py                       production, default folders
  python pretest_qc_report.py --participant P0007   same, and says who triggered it
  python pretest_qc_report.py --session-type mock --merged-dir DIR --out DIR
"""

import argparse
import csv
import os
import statistics
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pretest_master as master

QUESTIONS = ["q1", "q2", "q3", "q4", "q5"]
ATTRIBUTE = {
    "q1": "externalization",
    "q2": "source plausibility",
    "q3": "room similarity",
    "q4": "room plausibility",
    "q5": "liking",
}
CONDITION_ORDER = ["C6", "C2", "C3", "C1", "C4", "C5"]      # dry to reverberant
CONDITION_LABEL = {"C1": "measured", "C2": "RT 0.4", "C3": "RT 0.6",
                   "C4": "RT 1.4", "C5": "RT 1.8", "C6": "direct"}   # STUDY_v2 set
SCALE_MIN, SCALE_MAX = 1, 6
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860"]


# ------------------------------------------------------------------- reading

def read_csv(path):
    if not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_rating(row):
    """A valid analysis value: matched, and all five answers present."""
    return (row.get("match_status") == "matched"
            and all(str(row.get(q, "")).strip() != "" for q in QUESTIONS))


def ratings_of(row):
    return [int(row[q]) for q in QUESTIONS]


def load_exclusions(path):
    """Reviewed exclusions, written by hand. participant,reason per line."""
    rows = read_csv(path)
    return {r["participant"].strip().upper(): r.get("reason", "")
            for r in rows if r.get("participant")}


# -------------------------------------------------------------------- numbers

def cell_stats(rows, key):
    """mean, sd and n per group, for each of the five attributes."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r[key]].append(ratings_of(r))
    out = {}
    for group, values in grouped.items():
        columns = list(zip(*values))
        out[group] = {
            "n": len(values),
            "mean": [statistics.fmean(c) for c in columns],
            "sd": [statistics.stdev(c) if len(c) > 1 else 0.0 for c in columns],
        }
    return out


def straight_line_trials(rows):
    """Trials where all five attributes got the same rating."""
    return [r for r in rows if len(set(ratings_of(r))) == 1]


def repeated_runs(rows, minimum=3):
    """Runs of consecutive trials with an identical set of five answers."""
    runs, current = [], []
    for r in sorted(rows, key=lambda r: int(r["trial"])):
        if current and ratings_of(r) == ratings_of(current[-1]) and \
                int(r["trial"]) == int(current[-1]["trial"]) + 1:
            current.append(r)
        else:
            if len(current) >= minimum:
                runs.append(current)
            current = [r]
    if len(current) >= minimum:
        runs.append(current)
    return runs


def extreme_counts(rows):
    low = sum(1 for r in rows for v in ratings_of(r) if v == SCALE_MIN)
    high = sum(1 for r in rows for v in ratings_of(r) if v == SCALE_MAX)
    return low, high, len(rows) * len(QUESTIONS)


# ---------------------------------------------------------------------- plots

def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        # Render beside the destination, then replace it in one operation.  A
        # direct save can leave a partial PNG (or fail while another process
        # briefly has the existing report open), which would abort the whole
        # cumulative QC refresh.
        with tempfile.NamedTemporaryFile(
                prefix=f".{path.stem}.", suffix=path.suffix,
                dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        fig.savefig(tmp_path, dpi=120, bbox_inches="tight")
        try:
            os.replace(tmp_path, path)
            tmp_path = None
        except OSError as exc:
            # On Windows an open PNG may deny replacement.  Preserve the new
            # render under a distinct name so one locked stale image cannot
            # abort the complete cumulative report.
            fallback = path.with_name(
                f"{path.stem}_refresh_{os.getpid()}{path.suffix}")
            try:
                os.replace(tmp_path, fallback)
                print(f"[qc] could not replace locked {path.name} ({exc}); "
                      f"saved refreshed plot as {fallback.name}")
                path = fallback
                tmp_path = None
            except OSError:
                raise exc
    finally:
        plt.close(fig)
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def conditions_present(rows):
    present = {r["condition_code"] for r in rows}
    return [c for c in CONDITION_ORDER if c in present]


def condition_tick_labels(conditions):
    """Readable two-line labels for plots whose x-axis has condition cells."""
    return [f"{c}\n{CONDITION_LABEL[c]}" for c in conditions]


def plot_means(rows, out_dir, subtitle):
    conditions = conditions_present(rows)
    stats = cell_stats(rows, "condition_code")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.15
    x = np.arange(len(conditions))
    for i, q in enumerate(QUESTIONS):
        means = [stats[c]["mean"][i] for c in conditions]
        sds = [stats[c]["sd"][i] for c in conditions]
        ax.bar(x + (i - 2) * width, means, width, yerr=sds, capsize=3,
               label=f"{q.upper()} {ATTRIBUTE[q]}", color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{CONDITION_LABEL[c]}\nn={stats[c]['n']}"
                        for c in conditions])
    ax.set_ylim(SCALE_MIN - 0.4, SCALE_MAX + 0.4)
    ax.set_ylabel("rating, 1 clearly NO to 6 clearly YES")
    ax.set_title(f"Mean rating per condition, with standard deviation\n{subtitle}")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.3)
    return save(fig, out_dir / "means_by_condition.png")


def plot_radar(rows, out_dir, subtitle):
    conditions = conditions_present(rows)
    stats = cell_stats(rows, "condition_code")
    angles = np.linspace(0, 2 * np.pi, len(QUESTIONS), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw={"polar": True})
    for i, c in enumerate(conditions):
        values = list(stats[c]["mean"]) + [stats[c]["mean"][0]]
        ax.plot(angles, values, color=COLORS[i % len(COLORS)],
                label=f"{c} {CONDITION_LABEL[c]}")
        ax.fill(angles, values, color=COLORS[i % len(COLORS)], alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([ATTRIBUTE[q] for q in QUESTIONS])
    ax.set_ylim(SCALE_MIN, SCALE_MAX)
    ax.set_yticks(range(SCALE_MIN, SCALE_MAX + 1))
    ax.set_title(f"Mean rating per condition\n{subtitle}", pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)
    return save(fig, out_dir / "radar_conditions.png")


def experience_group(value):
    """Map the Form's experience answer to the planned comparison groups."""
    text = str(value or "").strip().lower()
    if not text:
        return "unknown"
    # Test the negative wording first: "not experienced" also contains
    # "experienced", so checking the positive case first misclassified it.
    if any(word in text for word in
           ("not experienced", "inexperienced", "no experience", "novice",
            "beginner", "none")):
        return "inexperienced"
    if any(word in text for word in
           ("experienced", "experience", "expert", "professional")):
        return "experienced"
    return "other"


def plot_experience_radar(rows, out_dir, group, subtitle):
    mine = [r for r in rows if experience_group(r.get("experience")) == group]
    if not mine:
        return None
    participant_count = len({r["participant"] for r in mine})
    conditions = conditions_present(mine)
    stats = cell_stats(mine, "condition_code")
    angles = np.linspace(0, 2 * np.pi, len(QUESTIONS), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw={"polar": True})
    for i, c in enumerate(conditions):
        values = list(stats[c]["mean"]) + [stats[c]["mean"][0]]
        ax.plot(angles, values, color=COLORS[i % len(COLORS)],
                label=f"{c} {CONDITION_LABEL[c]}")
        ax.fill(angles, values, color=COLORS[i % len(COLORS)], alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([ATTRIBUTE[q] for q in QUESTIONS])
    ax.set_ylim(SCALE_MIN, SCALE_MAX)
    ax.set_yticks(range(SCALE_MIN, SCALE_MAX + 1))
    ax.set_title(
        f"{group.capitalize()} participants (n={participant_count}): "
        f"mean rating per condition\n{subtitle}",
                 pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)
    return save(fig, out_dir / f"radar_{group}.png")


def _distribution_figure(rows, kind, out_dir, subtitle):
    conditions = conditions_present(rows)
    fig, axes = plt.subplots(1, len(QUESTIONS), figsize=(19, 4.6), sharey=True)
    for i, q in enumerate(QUESTIONS):
        ax = axes[i]
        data = []
        for c in conditions:
            values = [int(r[q]) for r in rows if r["condition_code"] == c]
            data.append(values if values else [float("nan")])
        if kind == "box":
            ax.boxplot(data, tick_labels=condition_tick_labels(conditions),
                       showmeans=True)
        else:
            parts = ax.violinplot(data, showmeans=True, showextrema=False)
            for j, body in enumerate(parts["bodies"]):
                body.set_facecolor(COLORS[j % len(COLORS)])
                body.set_alpha(0.55)
            ax.set_xticks(range(1, len(conditions) + 1))
            ax.set_xticklabels(condition_tick_labels(conditions), fontsize=7)
        for label in ax.get_xticklabels():
            label.set_fontsize(7)
        ax.set_title(f"{q.upper()} {ATTRIBUTE[q]}", fontsize=10)
        ax.set_ylim(SCALE_MIN - 0.5, SCALE_MAX + 0.5)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("rating")
    fig.suptitle(f"Rating distribution per condition, {kind} plot   |   {subtitle}")
    name = "box_by_condition.png" if kind == "box" else "violin_by_condition.png"
    return save(fig, out_dir / name)


def plot_box(rows, out_dir, subtitle):
    return _distribution_figure(rows, "box", out_dir, subtitle)


def plot_violin(rows, out_dir, subtitle):
    return _distribution_figure(rows, "violin", out_dir, subtitle)


def _heatmap(ax, matrix, row_labels, col_labels, title, fmt="{:.2f}",
             vmin=SCALE_MIN, vmax=SCALE_MAX, cmap="RdYlBu_r"):
    image = ax.imshow(matrix, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            value = matrix[i][j]
            if value == value:                     # not NaN
                ax.text(j, i, fmt.format(value), ha="center", va="center",
                        fontsize=7, color="black")
    ax.set_title(title, fontsize=10)
    return image


def plot_heatmaps(rows, out_dir, subtitle):
    conditions = conditions_present(rows)
    stats = cell_stats(rows, "condition_code")
    written = []

    # 1. condition by attribute, mean rating
    fig, ax = plt.subplots(figsize=(8, 4.5))
    matrix = [[stats[c]["mean"][i] for i in range(len(QUESTIONS))] for c in conditions]
    image = _heatmap(ax, matrix, [f"{c} {CONDITION_LABEL[c]}" for c in conditions],
                     [ATTRIBUTE[q] for q in QUESTIONS],
                     f"Mean rating, condition by attribute   |   {subtitle}")
    fig.colorbar(image, ax=ax, shrink=0.8, label="mean rating")
    written.append(save(fig, out_dir / "heatmap_condition_attribute.png"))

    # 2. signal and distractor by condition, mean over the five attributes
    cells = sorted({(r["signal"], r["distractor"]) for r in rows})
    matrix, labels = [], []
    for signal, distractor in cells:
        labels.append(f"{signal}, drums {distractor}")
        row_values = []
        for c in conditions:
            values = [v for r in rows
                      if r["condition_code"] == c and r["signal"] == signal
                      and r["distractor"] == distractor for v in ratings_of(r)]
            row_values.append(statistics.fmean(values) if values else float("nan"))
        matrix.append(row_values)
    if matrix:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        image = _heatmap(ax, matrix, labels,
                         [f"{c}\n{CONDITION_LABEL[c]}" for c in conditions],
                         f"Mean of all five attributes   |   {subtitle}")
        fig.colorbar(image, ax=ax, shrink=0.8, label="mean rating")
        written.append(save(fig, out_dir / "heatmap_signal_condition.png"))

    # 3. how often the ends of the scale were used, per condition and signal
    matrix, labels = [], []
    for signal, distractor in cells:
        labels.append(f"{signal}, drums {distractor}")
        row_values = []
        for c in conditions:
            values = [v for r in rows
                      if r["condition_code"] == c and r["signal"] == signal
                      and r["distractor"] == distractor for v in ratings_of(r)]
            extremes = sum(1 for v in values if v in (SCALE_MIN, SCALE_MAX))
            row_values.append(100.0 * extremes / len(values) if values else float("nan"))
        matrix.append(row_values)
    if matrix:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        image = _heatmap(ax, matrix, labels,
                         [f"{c}\n{CONDITION_LABEL[c]}" for c in conditions],
                         f"Share of 1s and 6s, %   |   {subtitle}",
                         fmt="{:.0f}", vmin=0, vmax=100, cmap="PuBu")
        fig.colorbar(image, ax=ax, shrink=0.8, label="% of answers at an end")
        written.append(save(fig, out_dir / "heatmap_extreme_ratings.png"))

    # 4. participant by attribute, so no individual hides inside the average
    participants = sorted({r["participant"] for r in rows})
    if len(participants) > 1:
        per = cell_stats(rows, "participant")
        matrix = [[per[p]["mean"][i] for i in range(len(QUESTIONS))] for p in participants]
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(participants) + 2.4))
        image = _heatmap(ax, matrix, [f"{p} (n={per[p]['n']})" for p in participants],
                         [ATTRIBUTE[q] for q in QUESTIONS],
                         f"Mean rating per participant   |   {subtitle}")
        fig.colorbar(image, ax=ax, shrink=0.8, label="mean rating")
        written.append(save(fig, out_dir / "heatmap_participant_attribute.png"))
    return written


def plot_participant(participant, rows, all_rows, out_dir):
    """One page per participant: trials, condition radar, and scale use."""
    mine = sorted([r for r in rows if r["participant"] == participant],
                  key=lambda r: int(r["trial"]))
    fig, axes = plt.subplots(1, 4, figsize=(23, 5.8),
                             gridspec_kw={"width_ratios": [2.1, 1.2, 1.5, 1.2]})

    ax = axes[0]
    for i, q in enumerate(QUESTIONS):
        ax.plot([int(r["trial"]) for r in mine], [int(r[q]) for r in mine],
                marker="o", markersize=3.5, color=COLORS[i], label=ATTRIBUTE[q])
    ax.set_xlabel("trial")
    ax.set_ylabel("rating")
    ax.set_ylim(SCALE_MIN - 0.4, SCALE_MAX + 0.4)
    ax.set_xlim(0.5, 24.5)
    for boundary in (6.5, 12.5, 18.5):
        ax.axvline(boundary, color="grey", lw=0.8, ls=":")
    ax.set_title("every rated trial, in the order it was presented", fontsize=10)
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)

    ax = axes[1]
    conditions = conditions_present(mine) or conditions_present(all_rows)
    mine_stats = cell_stats(mine, "condition_code")
    all_stats = cell_stats(all_rows, "condition_code")
    x = np.arange(len(conditions))
    mine_means = [statistics.fmean(mine_stats[c]["mean"]) if c in mine_stats else float("nan")
                  for c in conditions]
    all_means = [statistics.fmean(all_stats[c]["mean"]) if c in all_stats else float("nan")
                 for c in conditions]
    ax.bar(x - 0.2, mine_means, 0.4, label=participant, color=COLORS[0])
    ax.bar(x + 0.2, all_means, 0.4, label="everyone so far", color="#b0b0b0")
    ax.set_xticks(x)
    ax.set_xticklabels(condition_tick_labels(conditions), fontsize=7)
    ax.set_ylim(SCALE_MIN - 0.4, SCALE_MAX + 0.4)
    ax.set_title("mean of the five attributes, per condition", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Participant-level radar: one line per condition, using only this
    # participant's valid ratings.
    ax = axes[2]
    angles = np.linspace(0, 2 * np.pi, len(QUESTIONS), endpoint=False).tolist()
    angles += angles[:1]
    for i, condition in enumerate(conditions):
        values = list(mine_stats[condition]["mean"]) + [mine_stats[condition]["mean"][0]]
        ax.plot(angles, values, color=COLORS[i % len(COLORS)],
                label=f"{condition} {CONDITION_LABEL[condition]}")
        ax.fill(angles, values, color=COLORS[i % len(COLORS)], alpha=0.06)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([ATTRIBUTE[q] for q in QUESTIONS], fontsize=7)
    ax.set_ylim(SCALE_MIN, SCALE_MAX)
    ax.set_yticks(range(SCALE_MIN, SCALE_MAX + 1))
    ax.set_title("this participant: condition radar", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2, fontsize=6, frameon=False)

    ax = axes[3]
    counts = [sum(1 for r in mine for v in ratings_of(r) if v == value)
              for value in range(SCALE_MIN, SCALE_MAX + 1)]
    ax.bar(range(SCALE_MIN, SCALE_MAX + 1), counts, color=COLORS[1])
    ax.set_xlabel("rating used")
    ax.set_ylabel("how many answers")
    ax.set_title("how this participant used the scale", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    group = mine[0]["group"] if mine else ""
    device = mine[0]["device"] if mine else ""
    fig.suptitle(f"{participant}   |   group {group}, {device}   |   "
                 f"{len(mine)} rated trials of 24")
    return save(fig, out_dir / f"{participant}.png")


# --------------------------------------------------------------------- report

def write_participant_report(path, participant, merged_all, valid, unresolved,
                             attempts, flag):
    """Write a compact answer/completeness report for one participant."""
    rows = sorted((r for r in merged_all if r["participant"] == participant),
                  key=lambda r: int(r["trial"]))
    lines = [
        f"# Participant {participant} quick report",
        "",
        f"- Experience: {flag.get('experience') or 'not recorded'}",
        f"- Headphone group: {flag.get('group', '')} {flag.get('device', '')}",
        f"- Valid ratings: {flag.get('valid_ratings', 0)}/24",
        f"- Trials needing attention: {flag.get('not_ratings', 0)}",
        f"- Playback attempts: {flag.get('attempts', 0)}",
        f"- Interrupted attempts: {flag.get('aborted_attempts', 0)}",
        f"- Scale points used: {flag.get('scale_points_used', 0)}/6",
        f"- Complete: {flag.get('complete', 'no')}",
        "",
        "This is a quick review aid, not an automatic exclusion decision.",
        "",
        "| trial | status | condition | signal | drums | q1 | q2 | q3 | q4 | q5 | note |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        values = [row.get(f"q{i}", "") or "-" for i in range(1, 6)]
        lines.append(
            f"| {row['trial']} | {row['match_status']} | {row['condition_code']} "
            f"{row['condition']} | {row['signal']} | {row['distractor']} | "
            + " | ".join(values) + f" | {row.get('note', '')} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

def participant_flags(participant, mine, merged_all, attempts, unresolved):
    straight = straight_line_trials(mine)
    runs = repeated_runs(mine)
    low, high, total = extreme_counts(mine)
    mine_attempts = [a for a in attempts if a["participant"] == participant]
    mine_unresolved = [u for u in unresolved if u["participant"] == participant]
    assigned = [m for m in merged_all if m["participant"] == participant]
    used = sorted({v for r in mine for v in ratings_of(r)})
    return {
        "participant": participant,
        "group": mine[0]["group"] if mine else "",
        "device": mine[0]["device"] if mine else "",
        "experience": mine[0]["experience"] if mine else "",
        "trials_assigned": len(assigned),
        "valid_ratings": len(mine),
        "not_ratings": len(mine_unresolved),
        "missing_response": sum(1 for u in mine_unresolved
                                if u["match_status"] == "missing_response"),
        "duplicate_unresolved": sum(1 for u in mine_unresolved
                                    if u["match_status"] == "duplicate"),
        "answer_other_attempt": sum(1 for u in mine_unresolved
                                    if u["match_status"] == "answer_other_attempt"),
        "flagged_for_review": sum(1 for u in mine_unresolved
                                  if u["match_status"] == "flagged_for_review"),
        "not_confirmed": sum(1 for u in mine_unresolved
                             if u["match_status"] == "not_confirmed"),
        "not_reached": sum(1 for u in mine_unresolved
                           if u["match_status"] == "not_reached"),
        "attempts": len(mine_attempts),
        "aborted_attempts": sum(1 for a in mine_attempts
                                if a["final_status"] == "aborted"),
        "repeated_trials": len({a["trial"] for a in mine_attempts
                                if str(a["attempt"]).isdigit() and int(a["attempt"]) > 1}),
        "straight_line_trials": len(straight),
        "longest_identical_run": max((len(r) for r in runs), default=0),
        "answers_at_1": low,
        "answers_at_6": high,
        "answers_total": total,
        "extremes_percent": round(100.0 * (low + high) / total, 1) if total else "",
        "scale_points_used": len(used),
        "complete": "yes" if len(mine) == 24 else "no",
    }


def write_report(path, session_type, merged_all, valid, unresolved, flags,
                 attempts, exclusions, triggered_by, plot_paths):
    lines = []
    add = lines.append
    add(f"# Quality control, {session_type} data")
    add("")
    add(f"Refreshed {datetime.now().isoformat(timespec='seconds')}"
        + (f", after merging {triggered_by}." if triggered_by else "."))
    add("")
    add("Plots and every mean in this report use **valid ratings only**: a trial "
        "the merge matched to the confirmed playback attempt, with all five "
        "answers present. Duplicates, answers belonging to another attempt, "
        "flagged trials, missing answers and unconfirmed trials are counted "
        "below and are never treated as ratings.")
    add("")
    add("No participant is excluded here. Repetitive or extreme ratings are "
        "listed so they can be looked at in context, because a real ceiling or "
        "floor effect looks the same as careless answering in a summary.")
    add("")
    add("## The dataset so far")
    add("")
    participants = sorted({m["participant"] for m in merged_all})
    complete = [f["participant"] for f in flags if f["complete"] == "yes"]
    add(f"* participants with data: **{len(participants)}**  "
        f"({', '.join(participants) if participants else 'none'})")
    add(f"* complete, 24 valid ratings: **{len(complete)}**  "
        f"({', '.join(complete) if complete else 'none'})")
    add(f"* valid ratings in total: **{len(valid)}** of {len(merged_all)} assigned trials")
    add(f"* trials that are not ratings: **{len(unresolved)}**")
    add(f"* playback attempts recorded: **{len(attempts)}**, of which "
        f"**{sum(1 for a in attempts if a['final_status'] == 'aborted')}** were interrupted")
    add("")
    if unresolved:
        add("### What is unresolved or incomplete")
        add("")
        by_status = defaultdict(list)
        for u in unresolved:
            by_status[u["match_status"]].append(u)
        add("| status | trials | what it means |")
        add("|---|---|---|")
        meaning = {
            "missing_response": "confirmed playback, no answer arrived",
            "duplicate": "more than one answer for the confirmed attempt, needs your decision",
            "answer_other_attempt": "an answer exists, but for an attempt that was not confirmed",
            "flagged_for_review": "the operator flagged it during the session",
            "not_confirmed": "played but never confirmed as rated",
            "not_reached": "the participant has not got this far",
            "condition_mismatch": "what was rendered differed from what was assigned",
        }
        for status, rows in sorted(by_status.items(), key=lambda kv: -len(kv[1])):
            add(f"| {status} | {len(rows)} | {meaning.get(status, '')} |")
        add("")
        add("Every one of them is listed in `unresolved_and_incomplete.csv`, "
            "with the participant, the trial and the reason.")
        add("")
    add("## Ratings per condition")
    add("")
    if valid:
        stats = cell_stats(valid, "condition_code")
        add("| condition | n | " + " | ".join(ATTRIBUTE[q] for q in QUESTIONS) + " |")
        add("|---|---|" + "---|" * len(QUESTIONS))
        for c in conditions_present(valid):
            cells = " | ".join(f"{stats[c]['mean'][i]:.2f} ({stats[c]['sd'][i]:.2f})"
                               for i in range(len(QUESTIONS)))
            add(f"| {c} {CONDITION_LABEL[c]} | {stats[c]['n']} | {cells} |")
        add("")
        add("Mean with standard deviation in brackets.")
    else:
        add("No valid ratings yet, so there is nothing to average.")
    add("")
    add("## Every participant")
    add("")
    add("| participant | group | valid | not ratings | attempts | interrupted | "
        "repeats | straight line | longest run | 1s | 6s | scale points | complete |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f in flags:
        add(f"| {f['participant']} | {f['group']} {f['device']} | "
            f"{f['valid_ratings']} | {f['not_ratings']} | {f['attempts']} | "
            f"{f['aborted_attempts']} | {f['repeated_trials']} | "
            f"{f['straight_line_trials']} | {f['longest_identical_run']} | "
            f"{f['answers_at_1']} | {f['answers_at_6']} | "
            f"{f['scale_points_used']} of 6 | {f['complete']} |")
    add("")
    add("### What to look at, and what it does not prove")
    add("")
    for f in flags:
        notes = []
        if f["valid_ratings"] and f["straight_line_trials"]:
            notes.append(f"{f['straight_line_trials']} trials where all five "
                         "attributes got the same rating")
        if f["longest_identical_run"] >= 3:
            notes.append(f"{f['longest_identical_run']} consecutive trials with "
                         "identical answers")
        if f["scale_points_used"] and f["scale_points_used"] <= 2:
            notes.append(f"only {f['scale_points_used']} of the six scale points used")
        if f["extremes_percent"] != "" and f["extremes_percent"] >= 50:
            notes.append(f"{f['extremes_percent']}% of answers at an end of the scale")
        if f["aborted_attempts"]:
            notes.append(f"{f['aborted_attempts']} interrupted playbacks")
        if f["not_ratings"]:
            notes.append(f"{f['not_ratings']} trials that are not ratings")
        if notes:
            add(f"* **{f['participant']}**: " + "; ".join(notes) + ".")
    add("")
    add("None of the above is a reason on its own. A participant who heard the "
        "direct sound condition and disliked all of it will produce exactly this "
        "pattern. Look at the participant's own page in `plots/participants/` "
        "before deciding anything.")
    add("")
    add("## Reviewed exclusions")
    add("")
    if exclusions:
        add("`exclusions.csv` currently names:")
        add("")
        for pid, reason in sorted(exclusions.items()):
            add(f"* **{pid}**: {reason or 'no reason written'}")
        add("")
        add("The full dataset above is unchanged. A second set of plots without "
            "these participants is in `reviewed_exclusions/`.")
    else:
        add("`exclusions.csv` does not exist, so every participant is in every "
            "plot. To exclude someone after reviewing them, create that file "
            "beside this report with the columns `participant,reason`. Nothing "
            "is ever excluded automatically.")
    add("")
    add("## Files")
    add("")
    for p in plot_paths:
        add(f"* `{p.relative_to(path.parent).as_posix()}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_core_plots(valid, out_dir, subtitle):
    """Write the same complete aggregate plot suite for any coherent subset."""
    if not valid:
        print("[qc] no valid ratings yet, so no plots were drawn.")
        return []
    written = [
        plot_means(valid, out_dir, subtitle),
        plot_radar(valid, out_dir, subtitle),
        plot_box(valid, out_dir, subtitle),
        plot_violin(valid, out_dir, subtitle),
    ]
    written += plot_heatmaps(valid, out_dir, subtitle)
    return written


def make_all_plots(valid, out_dir, subtitle, include_participants=True):
    """Write base plots plus equally complete experience-group suites."""
    written = make_core_plots(valid, out_dir, subtitle)
    for group in ("experienced", "inexperienced"):
        subset = [r for r in valid if experience_group(r.get("experience")) == group]
        if subset:
            participant_count = len({r["participant"] for r in subset})
            subset_subtitle = (
                f"{len(subset)} valid ratings from {participant_count} {group} participants"
                f" | {subtitle.split(' | ', 1)[-1]}"
            )
            written += make_core_plots(
                subset, out_dir / "experience" / group, subset_subtitle)
    if include_participants:
        for participant in sorted({r["participant"] for r in valid}):
            mine = [r for r in valid if r["participant"] == participant]
            participant_group = mine[0].get("group", "").strip().upper()
            device = "Mushroom" if participant_group == "G1" else "DT770"
            written.append(plot_participant(
                participant, valid, valid,
                out_dir / "participants" / f"{participant_group}_{device}"))
    return written


def make_headphone_plot_sets(rows, root, subtitle):
    """Write overall and separate cumulative plots without mixing folders."""
    overall_participants = len({r["participant"] for r in rows})
    overall_subtitle = (
        f"{len(rows)} valid ratings from {overall_participants} participants"
        f" | all headphone groups"
    )
    written = make_all_plots(
        rows, root / "overall", overall_subtitle,
        include_participants=False)
    for group, device in (("G1", "Mushroom"), ("G2", "DT770")):
        group_rows = [r for r in rows if r.get("group", "").strip().upper() == group]
        if not group_rows:
            continue
        group_participants = len({r["participant"] for r in group_rows})
        group_subtitle = (
            f"{len(group_rows)} valid ratings from {group_participants} participants"
            f" | {group} {device}"
        )
        written += make_all_plots(
            group_rows, root / f"{group}_{device}",
            group_subtitle, include_participants=False)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participant", default=None,
                        help="who was just merged. Reported, not filtered on")
    parser.add_argument("--session-type", default="production",
                        choices=list(master.SESSION_TYPES))
    parser.add_argument("--merged-dir", default=None,
                        help="where the merge wrote its files")
    parser.add_argument("--out", default=None, help="where to write the report")
    parser.add_argument("--open-plots", nargs="?", const="participant",
                        choices=("participant", "all"), default="participant",
                        help="open the current participant plus the overall "
                        "summary plots (default); use 'all' to open every "
                        "generated image")
    args = parser.parse_args(argv)

    master.load_config()
    merged_dir = Path(args.merged_dir) if args.merged_dir else (
        master.log_dir_for(args.session_type) / "merged")
    out_dir = Path(args.out) if args.out else (
        master.log_dir_for(args.session_type) / "qc")
    out_dir.mkdir(parents=True, exist_ok=True)

    merged_all = read_csv(merged_dir / "merged_trials.csv")
    attempts = read_csv(merged_dir / "attempts.csv")
    if not merged_all:
        print(f"[qc] nothing merged yet in {merged_dir}. Run pretest_merge.py first.")
        return 0

    valid = [r for r in merged_all if is_rating(r)]
    unresolved = [r for r in merged_all if not is_rating(r)]
    participants = sorted({m["participant"] for m in merged_all})
    flags = [participant_flags(p, [v for v in valid if v["participant"] == p],
                               merged_all, attempts, unresolved)
             for p in participants]

    write_csv_rows(out_dir / "participant_flags.csv", flags)
    write_csv_rows(out_dir / "unresolved_and_incomplete.csv", [
        {"participant": u["participant"], "trial": u["trial"],
         "condition_code": u["condition_code"], "signal": u["signal"],
         "distractor": u["distractor"], "match_status": u["match_status"],
         "rated_attempt_id": u["rated_attempt_id"],
         "responses_for_this_attempt": u.get("responses_for_this_attempt", ""),
         "note": u["note"]} for u in unresolved])

    participant_report_paths = []
    flags_by_participant = {f["participant"]: f for f in flags}
    for participant in participants:
        participant_report_paths.append(
            write_participant_report(
                out_dir / "participant_reports" / f"{participant}.md",
                participant, merged_all,
                [r for r in valid if r["participant"] == participant],
                [r for r in unresolved if r["participant"] == participant],
                attempts, flags_by_participant[participant]))

    subtitle = (f"{len(valid)} valid ratings from {len(participants)} participants, "
                f"{len(unresolved)} trials not rated")
    plot_paths = participant_report_paths
    plot_paths += make_headphone_plot_sets(valid, out_dir / "plots", subtitle)
    for participant in sorted({r["participant"] for r in valid}):
        mine = [r for r in valid if r["participant"] == participant]
        participant_group = mine[0].get("group", "").strip().upper()
        device = "Mushroom" if participant_group == "G1" else "DT770"
        plot_paths.append(plot_participant(
            participant, valid, valid,
            out_dir / "plots" / "participants" / f"{participant_group}_{device}"))

    exclusions = load_exclusions(out_dir / "exclusions.csv")
    if exclusions:
        kept = [r for r in valid if r["participant"] not in exclusions]
        sub = (f"reviewed exclusions applied, without "
               f"{', '.join(sorted(exclusions))}: {len(kept)} valid ratings")
        plot_paths += make_headphone_plot_sets(kept, out_dir / "reviewed_exclusions", sub)

    report = write_report(out_dir / "qc_report.md", args.session_type, merged_all,
                          valid, unresolved, flags, attempts, exclusions,
                          args.participant, plot_paths)

    print(f"\n[qc] {len(participants)} participants, {len(valid)} valid ratings, "
          f"{len(unresolved)} trials not rated, {len(plot_paths)} plots")
    print(f"[qc] report -> {report}")
    for f in flags:
        print(f"  {f['participant']}  valid {f['valid_ratings']:>2}/24  "
              f"not ratings {f['not_ratings']:>2}  interrupted {f['aborted_attempts']}  "
              f"straight line {f['straight_line_trials']}  complete {f['complete']}")
    if not exclusions:
        print("[qc] no exclusions.csv, so nothing was excluded from any plot.")
    image_paths = [p for p in plot_paths
                   if Path(p).suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if args.open_plots:
        import webbrowser
        if args.open_plots == "all":
            images_to_open = image_paths
        else:
            images_to_open = []
            if args.participant:
                participant_rows = [r for r in valid if r["participant"] == args.participant]
                if participant_rows:
                    participant_group = participant_rows[0].get("group", "").strip().upper()
                    device = "Mushroom" if participant_group == "G1" else "DT770"
                    images_to_open.append(
                        out_dir / "plots" / "participants" / f"{participant_group}_{device}" /
                        f"{args.participant}.png")
            overall_dir = out_dir / "plots" / "overall"
            images_to_open.extend(
                overall_dir / name for name in (
                    "means_by_condition.png",
                    "radar_conditions.png",
                    "box_by_condition.png",
                    "violin_by_condition.png",
                    "heatmap_participant_attribute.png",
                ))
            images_to_open = [p for p in images_to_open if p.exists()]
        opened = 0
        for image_path in images_to_open:
            try:
                webbrowser.open(Path(image_path).resolve().as_uri(), new=2)
                opened += 1
            except BaseException as exc:
                print(f"[qc] could not open plot {image_path.name}: {exc}")
        print(f"[qc] opened {opened} selected plot image(s); saved under {out_dir}")
    else:
        print(f"[qc] saved {len(image_paths)} plot image(s) under {out_dir}; "
              "browser opening disabled")
    return 0


def write_csv_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["participant"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


if __name__ == "__main__":
    sys.exit(main())
