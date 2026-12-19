"""Step 1: build the analysis tables from the merged study data.

Reads raw files read only, checks integrity, and writes:
  outputs/<run>/tables/*.csv and outputs/<run>/input_hashes.json
<run> is run_<YYYYMMDD>_n<N>. LATEST.txt in outputs/ names the newest run.
Stops with an error if any participant is incomplete or the order join fails.
No inferential statistics are computed here.
"""
import datetime as dt
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = yaml.safe_load(open(os.path.join(HERE, "config.yaml"), encoding="utf8"))
Q = CFG["design"]["questions"]


def p(key):
    return os.path.normpath(os.path.join(HERE, CFG["paths"][key]))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fail(msg):
    sys.exit("STOP: " + msg)


def parse_height_cm(text):
    """Free text height to cm. Returns NaN when the unit is ambiguous."""
    if not isinstance(text, str) or not text.strip():
        return np.nan
    t = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    m = re.search(r"(\d+(?:\.\d+)?)\s*cm", t)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d)\s*(?:ft|foot|feet|')\s*(\d+(?:\.\d+)?)?\s*(?:in|\")?", t)
    if m:
        inches = float(m.group(2)) if m.group(2) else 0.0
        return round((int(m.group(1)) * 12 + inches) * 2.54, 1)
    m = re.fullmatch(r"\s*(\d{3}(?:\.\d+)?)\s*", t)
    if m and 120 <= float(m.group(1)) <= 230:
        return float(m.group(1))
    return np.nan  # for example "5.5" or an encoding-damaged value


def legend_version(resp_dir, pid):
    files = glob.glob(os.path.join(resp_dir, f"{pid}_*.json"))
    if len(files) != 1:
        return "unknown"
    s = open(files[0], encoding="utf8").read()
    if re.search(r"6 Clearly YES\s+5 Mostly YES", s):
        return "descending"
    if re.search(r"1 Clearly NO\s+2 Mostly NO", s):
        return "ascending"
    return "unknown"


def main():
    m = pd.read_csv(p("merged_trials"))
    pt = pd.read_csv(p("participants"))
    at = pd.read_csv(p("attempts"))
    orders = pd.read_csv(p("orders"))

    # ---- integrity checks (stop on failure) ----
    n_trials = m.groupby("participant").size()
    if (n_trials != CFG["design"]["trials_per_participant"]).any():
        fail(f"incomplete participants: {n_trials[n_trials != 24].to_dict()}")
    if m[Q].isna().any().any() or not m[Q].isin(range(1, 7)).all().all():
        fail("ratings missing or outside 1 to 6")
    if (m.match_status != "matched").any():
        fail("unmatched trials present")
    o = orders.rename(columns={"participant_id": "participant", "condition": "cond_order", "group": "group_order"})
    j = m.merge(o, on=["participant", "trial"], how="left", suffixes=("", "_o"))
    bad = (j.cond_order != j.condition_code) | (j.group_order != j.group) | (j.distractor_o != j.distractor) | (j.stimulus_o != j.stimulus)
    if j.cond_order.isna().any() or bad.any():
        fail(f"order join failed for {int(bad.sum())} rows")
    cells = m.groupby("participant").apply(lambda d: d[["condition_code", "signal", "distractor"]].drop_duplicates().shape[0], include_groups=False)
    if (cells != 24).any():
        fail("some participant lacks a condition x signal x distractor cell")
    if (m.rendered_condition_id != m.condition_db_id).any():
        fail("rendered condition differs from assigned condition")

    N = m.participant.nunique()
    run = f"run_{dt.date.today():%Y%m%d}_n{N}"
    out = os.path.join(HERE, CFG["paths"]["outputs"], run)
    tdir = os.path.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)

    # ---- participant table ----
    pt = pt.copy()
    pt["experienced"] = pt.experience.str.startswith("Experienced")
    hr = pd.read_csv(p("heights"))
    missing = sorted(set(pt.participant) - set(hr.participant))
    if missing:
        fail(f"no resolved height for {missing}; add them to heights_resolved.csv")
    pt = pt.merge(hr[["participant", "height_cm", "source"]].rename(columns={"source": "height_source"}), on="participant", how="left")
    form_cm = pt.height.map(parse_height_cm)
    clash = form_cm.notna() & ((form_cm - pt.height_cm).abs() > 1)
    if clash.any():
        fail(f"form height and resolved height differ for {pt.participant[clash].tolist()}")
    pt["legend"] = pt.participant.map(lambda x: legend_version(p("responses_dir"), x))
    r = at[at.was_rated == "yes"].copy()
    r["t"] = pd.to_datetime(r.stopped_at)
    tim = r.groupby("participant").t.agg(["min", "max"])
    pt = pt.merge(((tim["max"] - tim["min"]).dt.total_seconds() / 60).rename("session_minutes").round(1),
                  left_on="participant", right_index=True, how="left")
    pt = pt.merge(tim["min"].dt.date.rename("session_date"), left_on="participant", right_index=True, how="left")
    keep = ["participant", "group", "device", "age", "gender", "experienced", "height", "height_cm", "height_source", "legend",
            "session_date", "session_minutes", "attempts_total", "attempts_aborted", "repeated_trials", "final_comment"]
    pt[keep].to_csv(os.path.join(tdir, "participants.csv"), index=False)

    # ---- trial table ----
    tr = m[["participant", "group", "device", "trial", "block", "position_in_block", "signal", "distractor",
            "condition_code", "condition", "nominal_rt_s", "yaw_deg_at_onset", "distance_cm_at_onset"] + Q].copy()
    tr = tr.merge(pt[["participant", "experienced", "legend", "height_cm"]], on="participant")
    tr.to_csv(os.path.join(tdir, "trials.csv"), index=False)

    # ---- participant cell means (overall and per signal) ----
    long = tr.melt(id_vars=["participant", "device", "condition_code", "signal", "distractor"], value_vars=Q,
                   var_name="question", value_name="rating")
    cm_all = long.groupby(["participant", "device", "question", "condition_code"]).rating.mean().reset_index()
    cm_all["signal"] = "pooled"
    cm_sig = long.groupby(["participant", "device", "question", "signal", "condition_code"]).rating.mean().reset_index()
    cmeans = pd.concat([cm_all, cm_sig], ignore_index=True)
    cmeans.to_csv(os.path.join(tdir, "participant_condition_means.csv"), index=False)

    # ---- mismatch drops D_k = C1 minus Ck (positive = lower than measured) ----
    wide = cmeans.pivot_table(index=["participant", "device", "question", "signal"], columns="condition_code", values="rating").reset_index()
    rows = []
    for k in CFG["design"]["mismatch_conditions"] + [CFG["design"]["anchor_condition"]]:
        d = wide[["participant", "device", "question", "signal"]].copy()
        d["condition_code"] = k
        d["drop_from_C1"] = wide["C1"] - wide[k]
        rows.append(d)
    drops = pd.concat(rows, ignore_index=True)
    drops.to_csv(os.path.join(tdir, "participant_drops.csv"), index=False)

    # ---- audit and balance tables ----
    bal = pt.groupby("device").agg(n=("participant", "size"), age_median=("age", "median"), age_min=("age", "min"),
                                   age_max=("age", "max"), experienced=("experienced", "sum"),
                                   female=("gender", lambda s: (s == "female").sum()),
                                   diverse=("gender", lambda s: (s == "diverse").sum()),
                                   height_known=("height_cm", lambda s: s.notna().sum()),
                                   height_median_cm=("height_cm", "median"), height_min_cm=("height_cm", "min"),
                                   height_max_cm=("height_cm", "max"),
                                   legend_descending=("legend", lambda s: (s == "descending").sum()),
                                   first_session=("session_date", "min"), last_session=("session_date", "max"),
                                   minutes_median=("session_minutes", "median"))
    bal.to_csv(os.path.join(tdir, "balance_by_device.csv"))
    pd.crosstab([tr.device, tr.condition_code], tr.position_in_block).to_csv(os.path.join(tdir, "counterbalance_condition_by_position.csv"))
    first = tr[tr.trial == 1]
    pd.crosstab(first.device, [first.signal]).to_csv(os.path.join(tdir, "counterbalance_first_signal.csv"))
    pd.crosstab(first.device, [first.condition_code]).to_csv(os.path.join(tdir, "counterbalance_first_condition.csv"))
    at[at.was_rated != "yes"][["participant", "trial", "attempt", "final_status", "repeat_reason", "condition_code",
                              "signal", "distractor"]].to_csv(os.path.join(tdir, "unrated_attempts.csv"), index=False)

    cq = cm_all[cm_all.question.isin(["q1", "q2", "q3", "q4"])].groupby(["participant", "condition_code"]).rating.mean().unstack()
    anchor = pd.DataFrame({"C6_mean_q1to4": cq.C6, "reverberant_mean_q1to4": cq[CFG["design"]["reverberant_conditions"]].mean(axis=1),
                           "C6_lowest": cq.rank(axis=1, method="min").C6.eq(1)})
    for q in Q:
        w = cm_all[cm_all.question == q].pivot(index="participant", columns="condition_code", values="rating")
        anchor[f"C6_minus_C1_{q}"] = w.C6 - w.C1
    anchor = anchor.join(pt.set_index("participant")[["device", "legend"]])
    anchor.round(3).to_csv(os.path.join(tdir, "anchor_check.csv"))

    patt = tr.groupby("participant")[Q].apply(lambda d: pd.Series({
        "distinct_values": len(np.unique(d.values)), "share_extreme": np.isin(d.values, [1, 6]).mean(),
        "share_same_all5": (d.nunique(axis=1) == 1).mean(), "mean_rating": d.values.mean()}))
    patt.round(3).to_csv(os.path.join(tdir, "response_patterns.csv"))

    hashes = {k: {"path": p(k), "sha256": sha256(p(k))} for k in ["merged_trials", "participants", "attempts", "orders"]}
    meta = {"run": run, "built": dt.datetime.now().isoformat(timespec="seconds"), "participants": int(N),
            "by_device": pt.device.value_counts().to_dict(), "inputs": hashes}
    json.dump(meta, open(os.path.join(out, "input_hashes.json"), "w"), indent=2)
    open(os.path.join(HERE, CFG["paths"]["outputs"], "LATEST.txt"), "w").write(run)
    print(f"OK {run}: {N} participants {meta['by_device']}, tables in {tdir}")


if __name__ == "__main__":
    main()
