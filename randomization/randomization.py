"""Balanced, reproducible trial order for the listening study.

Every participant gets 24 trials in four blocks of six:
  block 1  stimulus X1, distractor off
  block 2  stimulus X2, distractor off
  block 3  stimulus X1, distractor on
  block 4  stimulus X2, distractor on

Participants are handled in sets of 6, in ID order (P0001 to P0006, P0007 to
P0012, ...). Within every set of 6:
  group        3 in G1, 3 in G2
  X1           3 speech first, 3 saxophone first; the groups alternate between
               2 and 1 speech first from one set to the next
  conditions   a Williams Latin square gives 6 fixed orders of the 6
               conditions (every condition once in every position, every
               condition followed by every other exactly once). In each block
               the 6 participants each get a different order.
  who gets what inside the set is shuffled with the salt, and a block never
  starts with the condition the previous block ended on.

How it is reproducible:
  set seed   = SHA-256 of (SALT + "|set" + set number), UTF-8, read as one
               big-endian integer, into numpy PCG64
  the ID     decides the set and the place in it
Same ID, same salt, same numpy generator: same order, on any machine.

Codes
  C1 measured   C2 RT 0.4   C3 RT 0.6   C4 RT 1.4   C5 RT 1.8   (STUDY_v2 labels, 2026-09-24; codes unchanged)   C6 direct sound
  S1 speech     S2 saxophone
  G1, G2        the two headphone groups

Examples
  python randomization.py show P0001
  python randomization.py export P0001-P0030
  python randomization.py export P0001,P0004,P0010 --format json
  python randomization.py test
  python randomization.py check                     (1000 fake participants)
  python randomization.py check --ids P0001-P0030   (the real participants)
"""

import argparse
import csv
import functools
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SALT = "AAR_user_study_2026"  # never change after the first participant
MAX_REAL_ID = 30              # real participants P0001 to P0030
SET_SIZE = 6                  # everything is exactly balanced after each set

# FROZEN 2026-09-15 for P0001 to P0030. Hash of all 30 orders; the test fails if
# anything changes them. Frozen with Python 3.13.5 and numpy 2.3.1.
FROZEN_FINGERPRINT = "ed07951aca010549c96bf1c25ce1c263e65a60400edab28b3f51ebaa33e469f5"

CONDITIONS = ["C1", "C2", "C3", "C4", "C5", "C6"]
CONDITION_NAMES = {"C1": "measured", "C2": "RT 0.4", "C3": "RT 0.6",
                   "C4": "RT 1.4", "C5": "RT 1.8", "C6": "direct sound"}
STIMULI = ["S1", "S2"]
STIMULUS_NAMES = {"S1": "speech", "S2": "saxophone"}
GROUPS = ["G1", "G2"]
TRIALS_PER_BLOCK = len(CONDITIONS)
FIELDS = ["participant_id", "group", "trial", "block",
          "stimulus", "distractor", "condition"]

# Williams design for 6: row k is the base shifted by k. Columns are positions.
WILLIAMS_BASE = [0, 1, 5, 2, 4, 3]
WILLIAMS = [[(c + k) % 6 for c in WILLIAMS_BASE] for k in range(6)]

# Group and X1 slots of one set. Even sets give G1 two speech first, odd sets
# give G2 two, so over two sets each group has 3 and 3.
SET_SLOTS = {
    0: [("G1", "S1"), ("G1", "S1"), ("G1", "S2"), ("G2", "S1"), ("G2", "S2"), ("G2", "S2")],
    1: [("G1", "S1"), ("G1", "S2"), ("G1", "S2"), ("G2", "S1"), ("G2", "S1"), ("G2", "S2")],
}

HERE = Path(__file__).resolve().parent
ID_PATTERN = re.compile(r"^P(\d{4})$")


# ------------------------------------------------------------------ generator

def parse_id(participant_id):
    """Return the participant number of an ID like P0007."""
    match = ID_PATTERN.match(participant_id)
    if not match or int(match.group(1)) == 0:
        raise ValueError(f"'{participant_id}' is not a valid ID, expected P0001, P0002, ...")
    return int(match.group(1))


def seed_from_text(text):
    """SHA-256 of the text, read as one big-endian integer."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")


def make_rng(text):
    return np.random.Generator(np.random.PCG64(seed_from_text(text)))


@functools.lru_cache(maxsize=None)
def set_plan(set_number):
    """The balanced plan of one set of 6, shuffled with the salt.

    Returns (slots, rows, reshuffles): slots[place] is (group, X1),
    rows[block][place] is the Williams row that place uses in that block.
    Draw order is fixed: slots, then block 1 to 4. Never reorder these draws.
    """
    rng = make_rng(f"{SALT}|set{set_number}")
    base = SET_SLOTS[set_number % 2]
    slots = [base[int(i)] for i in rng.permutation(SET_SIZE)]
    rows = [[int(r) for r in rng.permutation(SET_SIZE)]]
    reshuffles = 0
    for _ in range(3):
        while True:
            candidate = [int(r) for r in rng.permutation(SET_SIZE)]
            if all(WILLIAMS[candidate[p]][0] != WILLIAMS[rows[-1][p]][-1]
                   for p in range(SET_SIZE)):
                break
            reshuffles += 1
        rows.append(candidate)
    return slots, rows, reshuffles


def generate_order(participant_id, max_id=MAX_REAL_ID):
    """The 24 trials of one participant. The only source of the order."""
    number = parse_id(participant_id)
    if max_id is not None and number > max_id:
        raise ValueError(f"{participant_id} is beyond the real participants P0001 to P{max_id:04d}")
    set_number, place = divmod(number - 1, SET_SIZE)
    slots, rows, _ = set_plan(set_number)
    group, x1 = slots[place]
    x2 = "S2" if x1 == "S1" else "S1"
    blocks = [(x1, "off"), (x2, "off"), (x1, "on"), (x2, "on")]

    trials = []
    for block, (stimulus, distractor) in enumerate(blocks, start=1):
        for position, c in enumerate(WILLIAMS[rows[block - 1][place]], start=1):
            trials.append({
                "participant_id": participant_id,
                "group": group,
                "trial": (block - 1) * TRIALS_PER_BLOCK + position,
                "block": block,
                "stimulus": stimulus,
                "distractor": distractor,
                "condition": CONDITIONS[c],
            })
    return trials


# --------------------------------------------------------------------- checks

def rule_problems(trials):
    """Every rule one participant's order must obey. Empty list means all pass."""
    problems = []
    if len(trials) != 24:
        problems.append(f"{len(trials)} trials instead of 24")
    if [t["trial"] for t in trials] != list(range(1, 25)):
        problems.append("trial numbers are not 1 to 24 in order")
    combos = {(t["condition"], t["stimulus"], t["distractor"]) for t in trials}
    if len(combos) != 24:
        problems.append("not every condition, stimulus and distractor combination exactly once")
    blocks = [trials[i:i + TRIALS_PER_BLOCK] for i in range(0, 24, TRIALS_PER_BLOCK)]
    for b, rows in enumerate(blocks, start=1):
        if sorted(t["condition"] for t in rows) != CONDITIONS:
            problems.append(f"block {b} does not hold all six conditions once")
        if {t["distractor"] for t in rows} != {"off" if b <= 2 else "on"}:
            problems.append(f"block {b} has the wrong distractor state")
        if len({t["stimulus"] for t in rows}) != 1:
            problems.append(f"block {b} mixes stimuli")
    stim = [rows[0]["stimulus"] for rows in blocks]
    if not (stim[0] != stim[1] and stim[2] == stim[0] and stim[3] == stim[1]):
        problems.append(f"stimulus pattern is {stim}, expected X1 X2 X1 X2")
    for b in range(3):
        if blocks[b][-1]["condition"] == blocks[b + 1][0]["condition"]:
            problems.append(f"block {b + 2} starts with the condition block {b + 1} ended on")
    if len({t["group"] for t in trials}) != 1:
        problems.append("group changes within the participant")
    return problems


def set_problems(orders):
    """Balance of every complete set of 6 in these orders. Empty list means all pass."""
    by_set = {}
    for o in orders:
        set_number, place = divmod(parse_id(o[0]["participant_id"]) - 1, SET_SIZE)
        by_set.setdefault(set_number, {})[place] = o
    problems = []
    complete = 0
    for s, members in sorted(by_set.items()):
        if len(members) != SET_SIZE:
            continue
        complete += 1
        group = [members[p][0]["group"] for p in range(SET_SIZE)]
        x1 = [members[p][0]["stimulus"] for p in range(SET_SIZE)]
        if group.count("G1") != 3:
            problems.append(f"set {s + 1}: groups not 3 and 3")
        if x1.count("S1") != 3:
            problems.append(f"set {s + 1}: speech first not 3 of 6")
        for b in range(4):
            for pos in range(TRIALS_PER_BLOCK):
                at = sorted(members[p][b * 6 + pos]["condition"] for p in range(SET_SIZE))
                if at != CONDITIONS:
                    problems.append(f"set {s + 1}: block {b + 1} position {pos + 1} not balanced")
    return problems, complete


def williams_problems():
    problems = []
    for pos in range(6):
        if sorted(WILLIAMS[k][pos] for k in range(6)) != list(range(6)):
            problems.append(f"position {pos + 1} does not hold every condition once")
    pairs = [(row[i], row[i + 1]) for row in WILLIAMS for i in range(5)]
    if len(set(pairs)) != 30:
        problems.append("not every ordered pair of conditions exactly once")
    return problems


def fingerprint(participant_ids):
    """One short hash of all orders, to compare runs and machines."""
    text = json.dumps([generate_order(p) for p in participant_ids], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def all_real_ids():
    return [f"P{n:04d}" for n in range(1, MAX_REAL_ID + 1)]


# ------------------------------------------------------------ balance check

RULE_LABELS = [
    ("24 trials numbered 1 to 24", ("trials instead", "trial numbers")),
    ("every combination exactly once", ("combination",)),
    ("each block holds all six conditions", ("all six",)),
    ("drums off in blocks 1-2, on in 3-4", ("distractor",)),
    ("one stimulus per block", ("mixes",)),
    ("stimulus pattern X1 X2 X1 X2", ("pattern",)),
    ("no repeat across a block boundary", ("starts with",)),
    ("one group per participant", ("group changes",)),
]


def run_check(ids, max_id, label, out_dir):
    """Plot how the orders of these IDs are distributed, against the expected value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    ci = {c: i for i, c in enumerate(CONDITIONS)}
    orders = [generate_order(p, max_id) for p in ids]
    n = len(orders)
    n_sets = -(-max(parse_id(p) for p in ids) // SET_SIZE)
    reshuffles = sum(set_plan(s)[2] for s in range(n_sets))

    # 1. which stimulus is X1. Expected 1 of 2, exact in every complete set.
    x1 = np.array([sum(o[0]["stimulus"] == s for o in orders) for s in STIMULI]) / n
    # 2. condition share per block and position. Expected 1 of 6, exact in
    #    every complete set.
    pos = np.zeros((4, 6, 6))
    for o in orders:
        for t in o:
            pos[t["block"] - 1, (t["trial"] - 1) % 6, ci[t["condition"]]] += 1
    pos /= n
    # 3. group split. Expected half, exact in every complete set.
    g = [o[0]["group"] for o in orders]
    share_g1 = g.count("G1") / n
    first_group = {grp: (g.index(grp) + 1 if grp in g else None) for grp in GROUPS}
    running_g1 = np.cumsum([x == "G1" for x in g]) / np.arange(1, n + 1)
    # 4. first trial of each stimulus (1 or 7) and of each condition (its place
    #    in block 1).
    first_stim = np.zeros((2, 2))
    for o in orders:
        first_stim[STIMULI.index(o[0]["stimulus"]), 0] += 1
        first_stim[STIMULI.index(o[6]["stimulus"]), 1] += 1
    first_stim /= n
    first_cond = pos[0].T
    # speech first within each group. Expected half; with 15 per group it is
    # 8 and 7 at best.
    x1_by_group = {grp: sum(o[0]["stimulus"] == "S1" for o in orders if o[0]["group"] == grp)
                   for grp in GROUPS}
    # 5. rules per participant, and balance per complete set.
    problems = [rule_problems(o) for o in orders]
    rule_pass = [sum(not any(k in pr for pr in ps for k in keys) for ps in problems) / n
                 for _, keys in RULE_LABELS]
    set_bad, complete_sets = set_problems(orders)
    # 6. extra: which condition directly follows which inside a block.
    #    Expected 1 of 30 for each ordered pair of different conditions.
    pairs = np.zeros((6, 6))
    for o in orders:
        for b in range(4):
            block = o[b * 6:(b + 1) * 6]
            for a, c in zip(block, block[1:]):
                pairs[ci[a["condition"]], ci[c["condition"]]] += 1
    pairs /= pairs.sum()
    off_diag = pairs[~np.eye(6, dtype=bool)]

    def row(name, values, expected):
        dev = 100 * np.abs(np.asarray(values) - expected)
        return name, 100 * expected, dev.max()

    summary = [
        row("stimulus as X1", x1, 0.5),
        row("condition per block and position", pos, 1 / 6),
        row("group split", [share_g1, 1 - share_g1], 0.5),
        row("first trial of a stimulus", first_stim, 0.5),
        row("first trial of a condition", first_cond, 1 / 6),
        row("neighbour pairs in a block", off_diag, 1 / 30),
    ]
    header = f"{'what':<34}{'expected':>9}{'worst':>8}"

    def fmt(r):
        return f"{r[0]:<34}{r[1]:>8.1f}%{r[2]:>8.2f}"

    note = ("" if n % SET_SIZE == 0 else
            f"the last {n % SET_SIZE} participants form an incomplete set")

    # ---- figure 1: overview
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle(f"Balance check, {label}: {n} participants in sets of {SET_SIZE}, "
                 f"salt '{SALT}'", fontsize=14)

    a = ax[0, 0]
    a.bar([STIMULUS_NAMES[s] for s in STIMULI], 100 * x1, color=["#4c72b0", "#dd8452"])
    a.axhline(50, color="k", ls="--", label="expected 50%")
    for i, v in enumerate(x1):
        a.text(i, 100 * v + 1, f"{100 * v:.1f}% ({round(v * n)})", ha="center")
    a.set(title=f"1. Which stimulus is X1\nspeech first: G1 {x1_by_group['G1']}, G2 {x1_by_group['G2']}",
          ylabel="% of participants", ylim=(0, 100))
    a.legend(loc="lower right")

    a = ax[0, 1]
    shares = [share_g1, 1 - share_g1]
    a.bar(GROUPS, [100 * s for s in shares], color=["#55a868", "#c44e52"])
    a.axhline(50, color="k", ls="--", label="expected 50%")
    for i, v in enumerate(shares):
        a.text(i, 100 * v + 1, f"{100 * v:.1f}% ({g.count(GROUPS[i])})", ha="center")
    a.set(title="3. Group split", ylabel="% of participants", ylim=(0, 100))
    a.legend(loc="lower right")

    a = ax[0, 2]
    a.plot(np.arange(1, n + 1), 100 * running_g1, color="#55a868")
    a.axhline(50, color="k", ls="--")
    a.set(title=f"4. Group G1 share so far\n"
                f"first G1: participant {first_group['G1']}, first G2: participant {first_group['G2']}",
          xlabel="participant number", ylabel="% G1 so far", ylim=(0, 100))

    a = ax[1, 0]
    w = 0.35
    xs = np.arange(2)
    for i, s in enumerate(STIMULI):
        a.bar(xs + (i - 0.5) * w, 100 * first_stim[i], w, label=STIMULUS_NAMES[s])
    a.axhline(50, color="k", ls="--")
    a.set_xticks(xs, ["trial 1", "trial 7"])
    a.set(title="4. First trial of each stimulus", ylabel="% of participants", ylim=(0, 100))
    a.legend(loc="lower right")

    a = ax[1, 1]
    norm = TwoSlopeNorm(vcenter=100 / 6, vmin=100 / 6 - 6, vmax=100 / 6 + 6)
    im = a.imshow(100 * first_cond, cmap="coolwarm", norm=norm)
    for r in range(6):
        for c in range(6):
            a.text(c, r, f"{100 * first_cond[r, c]:.1f}", ha="center", va="center", fontsize=8)
    a.set_xticks(range(6), [f"trial {i}" for i in range(1, 7)], fontsize=8)
    a.set_yticks(range(6), [f"{c} {CONDITION_NAMES[c]}" for c in CONDITIONS], fontsize=8)
    a.set_title("4. First trial of each condition, % (expected 16.7)")
    fig.colorbar(im, ax=a, fraction=0.046)

    a = ax[1, 2]
    labels = [lab for lab, _ in RULE_LABELS] + [f"every complete set of 6 balanced ({complete_sets} sets)"]
    values = [100 * v for v in rule_pass] + [0.0 if set_bad else 100.0]
    colors = ["#55a868" if v == 100 else "#c44e52" for v in values]
    a.barh(labels, values, color=colors)
    for i, v in enumerate(values):
        a.text(max(v, 8) - 2, i, f"{v:.0f}%", ha="right", va="center", color="white")
    a.invert_yaxis()
    a.set(title=f"5. Rules, % passing\n(boundary rule needed {reshuffles} reshuffles)", xlim=(0, 100))
    a.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    path1 = out_dir / f"check_{label}_overview.png"
    fig.savefig(path1, dpi=120)
    plt.close(fig)

    # ---- figure 2: positions and neighbour pairs
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle(f"Balance check, {label}: where each condition sits, % of participants "
                 f"(expected 16.7, red above, blue below)", fontsize=14)
    block_names = ["block 1: X1, drums off", "block 2: X2, drums off",
                   "block 3: X1, drums on", "block 4: X2, drums on"]
    for b in range(4):
        a = ax.flat[b]
        im = a.imshow(100 * pos[b], cmap="coolwarm", norm=norm)
        for r in range(6):
            for c in range(6):
                a.text(c, r, f"{100 * pos[b, r, c]:.1f}", ha="center", va="center", fontsize=8)
        a.set_xticks(range(6), CONDITIONS)
        a.set_yticks(range(6), [f"position {i}" for i in range(1, 7)])
        a.set_title(f"2. {block_names[b]}")
        fig.colorbar(im, ax=a, fraction=0.046)

    a = ax.flat[4]
    shown = np.where(np.eye(6, dtype=bool), np.nan, 100 * pairs)
    im = a.imshow(shown, cmap="coolwarm",
                  norm=TwoSlopeNorm(vcenter=100 / 30, vmin=100 / 30 - 2, vmax=100 / 30 + 2))
    for r in range(6):
        for c in range(6):
            if r != c:
                a.text(c, r, f"{100 * pairs[r, c]:.2f}", ha="center", va="center", fontsize=8)
    a.set_xticks(range(6), CONDITIONS)
    a.set_yticks(range(6), CONDITIONS)
    a.set(xlabel="heard next", ylabel="heard first")
    a.set_title("6. Which condition is heard right after which, % (expected 3.33)")
    fig.colorbar(im, ax=a, fraction=0.046)

    a = ax.flat[5]
    a.axis("off")
    lines = ["How far from expected (percentage points)", "", header]
    lines += [fmt(r) for r in summary]
    lines += ["", "worst = largest distance from expected",
              "        in that plot",
              "", "A complete set of 6 is exactly balanced,",
              "so with only complete sets every worst",
              "value is 0."]
    if note:
        lines += ["", f"Note: {note},", "which causes the small remaining spread."]
    a.text(0, 1, "\n".join(lines), family="monospace", fontsize=10, va="top")

    fig.tight_layout()
    path2 = out_dir / f"check_{label}_positions.png"
    fig.savefig(path2, dpi=120)
    plt.close(fig)

    print(f"{label}: {n} participants, {complete_sets} complete sets of {SET_SIZE}")
    if note:
        print(f"note: {note}")
    print(header)
    for r in summary:
        print(fmt(r))
    print(f"speech first within groups: G1 {x1_by_group['G1']} of {g.count('G1')}, "
          f"G2 {x1_by_group['G2']} of {g.count('G2')}")
    print(f"first G1 at participant {first_group['G1']}, first G2 at participant {first_group['G2']}")
    for (lab, _), v in zip(RULE_LABELS, rule_pass):
        print(f"rule {'PASS' if v == 1 else 'FAIL'}  {lab}: {100 * v:.0f}%")
    print(f"rule {'PASS' if not set_bad else 'FAIL'}  every complete set of 6 balanced"
          + (f": {set_bad[:5]}" if set_bad else ""))
    print(f"boundary rule reshuffles: {reshuffles}")
    print(f"wrote {path1}\nwrote {path2}")
    return 0 if all(v == 1 for v in rule_pass) and not set_bad else 1


# ---------------------------------------------------------------------- files

def parse_id_list(text):
    """'P0001-P0030', 'P0001,P0005' or a mix like 'P0001-P0003,P0010'."""
    ids = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            start, end = (parse_id(p.strip()) for p in part.split("-", 1))
            if end < start:
                raise ValueError(f"range '{part}' runs backwards")
            ids.extend(f"P{n:04d}" for n in range(start, end + 1))
        elif part:
            parse_id(part)
            ids.append(part)
    if len(set(ids)) != len(ids):
        raise ValueError("an ID is listed twice")
    return ids


def file_label(ids):
    numbers = [parse_id(p) for p in ids]
    if len(ids) == 1:
        return ids[0]
    if numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"{ids[0]}-{ids[-1]}"
    return "_".join(ids)


def write_orders(ids, fmt, out_dir):
    rows = [t for p in ids for t in generate_order(p)]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"orders_{file_label(ids)}.{fmt}"
    if fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return path, len(rows)


# ------------------------------------------------------------------- commands

def cmd_show(args):
    trials = generate_order(args.participant_id)
    t0 = trials[0]
    print(f"{t0['participant_id']}  group {t0['group']}  "
          f"X1 = {STIMULUS_NAMES[t0['stimulus']]}")
    print(f"{'trial':>5}  {'block':>5}  {'stimulus':<10} {'drums':<5}  condition")
    for t in trials:
        print(f"{t['trial']:>5}  {t['block']:>5}  {STIMULUS_NAMES[t['stimulus']]:<10} "
              f"{t['distractor']:<5}  {t['condition']} {CONDITION_NAMES[t['condition']]}")


def cmd_export(args):
    ids = parse_id_list(args.ids)
    out = Path(args.out) if args.out else HERE / f"balanced_real_{file_label(ids)}"
    path, n = write_orders(ids, args.format, out)
    print(f"wrote {n} rows to {path}")


def cmd_check(args):
    if args.ids:
        ids = parse_id_list(args.ids)
        label, max_id = f"real_{file_label(ids)}", MAX_REAL_ID
    else:
        ids = [f"P{i:04d}" for i in range(1, args.fake + 1)]
        label, max_id = f"fake_{args.fake}", None
    out = Path(args.out) if args.out else HERE / f"balanced_{label}"
    out.mkdir(parents=True, exist_ok=True)
    return run_check(ids, max_id, label, out)


def cmd_fingerprint(args):
    print(fingerprint(all_real_ids()))


def cmd_test(args):
    failures = []

    def check(ok, label):
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        if not ok:
            failures.append(label)

    ids = all_real_ids()
    orders = [generate_order(p) for p in ids]
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, generator PCG64")
    print(f"salt '{SALT}', real participants P0001 to P{MAX_REAL_ID:04d}, sets of {SET_SIZE}")

    wp = williams_problems()
    check(not wp, "Williams square: every condition once per position, every pair once"
          + (f": {wp}" if wp else ""))

    check(all(generate_order(p) == generate_order(p) for p in ids),
          "same ID twice in one run gives the same order (all 30 IDs)")

    here = fingerprint(ids)
    other = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "fingerprint"],
                           capture_output=True, text=True, check=True).stdout.strip()
    check(here == other, "a separate Python process gives the same orders (all 30 IDs)")

    check(here == FROZEN_FINGERPRINT, "orders match the frozen orders of 2026-09-15")

    bad = {p: v for p, v in ((p, rule_problems(o)) for p, o in zip(ids, orders)) if v}
    check(not bad, "every rule holds for all 30 IDs" + (f": {bad}" if bad else ""))

    sp, complete = set_problems(orders)
    check(not sp and complete == 5, f"all {complete} sets of 6 are balanced" + (f": {sp}" if sp else ""))

    groups = [o[0]["group"] for o in orders]
    check(groups.count("G1") == groups.count("G2") == 15,
          f"groups {groups.count('G1')} G1 and {groups.count('G2')} G2")

    x1 = [o[0]["stimulus"] for o in orders]
    check(x1.count("S1") == x1.count("S2") == 15,
          f"speech first {x1.count('S1')}, saxophone first {x1.count('S2')}")

    by_group = {grp: sum(s == "S1" for s, gg in zip(x1, groups) if gg == grp) for grp in GROUPS}
    check(sorted(by_group.values()) == [7, 8],
          f"speech first within groups: G1 {by_group['G1']} of 15, G2 {by_group['G2']} of 15")

    cells = np.zeros((4, 6, 6), dtype=int)
    for o in orders:
        for t in o:
            cells[t["block"] - 1, (t["trial"] - 1) % 6, CONDITIONS.index(t["condition"])] += 1
    check(bool((cells == 5).all()),
          "every condition exactly 5 times at every position in every block")

    check(generate_order("P0001") != generate_order("P0002"),
          "different IDs give different orders (P0001 against P0002)")

    for wrong in ["P1", "p0001", "P0000", f"P{MAX_REAL_ID + 1:04d}"]:
        try:
            generate_order(wrong)
            check(False, f"'{wrong}' is refused")
        except ValueError:
            check(True, f"'{wrong}' is refused")

    reshuffles = sum(set_plan(s)[2] for s in range(5))
    print(f"  info  block reshuffles needed for the boundary rule: {reshuffles} over 5 sets")
    print(f"  info  fingerprint of all 30 orders: {here}")
    print("\nReference, P0001:")
    cmd_show(argparse.Namespace(participant_id="P0001"))

    print(f"\n{'ALL PASS' if not failures else str(len(failures)) + ' FAILED'}")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("show", help="print one participant's group and 24 trials")
    p.add_argument("participant_id", help="e.g. P0001")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("export", help="save the orders of several participants to a file")
    p.add_argument("ids", help="e.g. P0001-P0030, or P0001,P0005, or P0001-P0003,P0010")
    p.add_argument("--format", choices=["csv", "json"], default="csv", help="default csv")
    p.add_argument("--out", help="folder to write to, default a new balanced_real_... folder here")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("test", help="check reproducibility, balance and every rule for the 30 IDs")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("check", help="plot the balance")
    p.add_argument("--fake", type=int, default=1000, help="number of fake participants, default 1000")
    p.add_argument("--ids", help="check real IDs instead, e.g. P0001-P0030")
    p.add_argument("--out", help="folder for the plots, default a new balanced_... folder here")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("fingerprint", help="print one hash of all 30 orders")
    p.set_defaults(func=cmd_fingerprint)

    args = parser.parse_args()
    try:
        return args.func(args) or 0
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
