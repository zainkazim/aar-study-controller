"""Offline check of pretest_qc_report.py.

It reuses the two mock sessions built by merge_check.py, the faulty P0007 and the
clean P0008, merges them together, then runs the quality control script and
checks that only valid ratings reach the plots while everything else is reported.
"""
import csv
import json
import importlib.util
import subprocess
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "controller"
SCRATCH = HERE / "_output" / "merge_test"
LOG_ROOT = SCRATCH / "root"
MERGED = SCRATCH / "out_all"
QC = SCRATCH / "qc"

failures = []


def check(ok, label, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + label + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(label)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# The two sessions come from the merge check, so nothing is invented twice.
print("=== rebuilding the two mock sessions ===")
subprocess.run([sys.executable, str(HERE / "merge_check.py")],
               check=True, capture_output=True)
print(f"  logs in {LOG_ROOT}")

# The merge check wrote what `pretest_master.py fetch` would write. Put both
# files where a real run puts them, one per participant, and let the merge find
# them by itself.
responses_dir = LOG_ROOT / "logs" / "study" / "mock" / "responses"
responses_dir.mkdir(parents=True, exist_ok=True)
for name in ("fetched_P0007.json", "fetched_P0008.json"):
    payload = json.loads((SCRATCH / name).read_text(encoding="utf-8"))
    target = responses_dir / f"{payload['participant']}_{payload['session_id']}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"  two fetched forms in {responses_dir}")

sys.path.insert(0, str(STUDY))
master = load("pretest_master", STUDY / "pretest_master.py")
# In the lab the order file sat next to the scripts. Here it is in setup_record/.
master.ACTIVE_PROFILE["orders"] = ROOT / "setup_record" / "orders_P0001-P0036.csv"
real_load_config = master.load_config


def patched_config():
    cfg = real_load_config()
    cfg["log_root"] = str(LOG_ROOT)
    master.LOG_ROOT_OVERRIDE = LOG_ROOT
    return cfg


master.load_config = patched_config
master.LOG_ROOT_OVERRIDE = LOG_ROOT

merge = load("pretest_merge", STUDY / "pretest_merge.py")
merge.master = master
print("\n=== merging both participants ===")
merge.main(["--all", "--session-type", "mock", "--out", str(MERGED)])

qc = load("pretest_qc_report", STUDY / "pretest_qc_report.py")
# The regression must be repeatable on Windows; do not open and lock every PNG.
webbrowser.open = lambda *args, **kwargs: True
qc.master = master
print("\n=== quality control ===")
code = qc.main(["--session-type", "mock", "--merged-dir", str(MERGED),
                "--out", str(QC), "--participant", "P0008"])
check(code == 0, "the quality control run finished")

merged = list(csv.DictReader((MERGED / "merged_trials.csv").open(encoding="utf-8")))
flags = list(csv.DictReader((QC / "participant_flags.csv").open(encoding="utf-8")))
unresolved = list(csv.DictReader((QC / "unresolved_and_incomplete.csv").open(encoding="utf-8")))
report = (QC / "qc_report.md").read_text(encoding="utf-8")
by_participant = {f["participant"]: f for f in flags}

print("\n=== only valid ratings are counted ===")
check(len(merged) == 48, "48 assigned trials for two participants", str(len(merged)))
check(by_participant["P0007"]["valid_ratings"] == "21",
      "P0007 contributes 21 valid ratings", by_participant["P0007"]["valid_ratings"])
check(by_participant["P0008"]["valid_ratings"] == "24",
      "P0008 contributes 24 valid ratings", by_participant["P0008"]["valid_ratings"])
check(len(unresolved) == 3, "3 trials are not ratings", str(len(unresolved)))
statuses = sorted(u["match_status"] for u in unresolved)
check(statuses == ["flagged_for_review", "incomplete_page", "missing_response"],
      "and each one says why", str(statuses))
check(all(u["participant"] == "P0007" for u in unresolved),
      "all of them belong to the faulty session")

print("\n=== the unresolved answers never became ratings ===")
partial = [u for u in unresolved if u["match_status"] == "incomplete_page"][0]
check("five answers" in partial["note"],
      "the incomplete page says what is wrong with it", partial["note"])
valid_rows = [m for m in merged if qc.is_rating(m)]
check(len(valid_rows) == 45, "45 valid ratings in total", str(len(valid_rows)))
check(all(m["match_status"] == "matched" for m in valid_rows),
      "every counted rating is a matched one")
check(not any(m["trial"] == "3" and m["participant"] == "P0007" for m in valid_rows),
      "the incomplete page is not among them")
check(not any(m["trial"] == "12" and m["participant"] == "P0007" for m in valid_rows),
      "neither is the trial that was never answered")

print("\n=== completeness ===")
check(by_participant["P0008"]["complete"] == "yes", "P0008 is complete")
check(by_participant["P0007"]["complete"] == "no", "P0007 is not")
check(by_participant["P0007"]["aborted_attempts"] == "1",
      "the interrupted playback is reported")
check(by_participant["P0007"]["repeated_trials"] == "1", "so is the repeat")
check(by_participant["P0008"]["straight_line_trials"] == "0",
      "no straight line trials in the clean session")

print("\n=== the plots ===")
expected = ["means_by_condition.png", "radar_conditions.png", "box_by_condition.png",
            "violin_by_condition.png", "heatmap_condition_attribute.png",
            "heatmap_signal_condition.png", "heatmap_extreme_ratings.png",
            "heatmap_participant_attribute.png"]
for name in expected:
    p = QC / "plots" / "overall" / name
    check(p.exists() and p.stat().st_size > 5000, f"{name} was drawn",
          str(p.stat().st_size) if p.exists() else "missing")
for group in ("G1_Mushroom", "G2_DT770"):
    for name in expected[:-1]:
        p = QC / "plots" / group / name
        check(p.exists() and p.stat().st_size > 5000,
              f"{group}/{name} was drawn",
              str(p.stat().st_size) if p.exists() else "missing")
# The report sorts these pages into one folder per headphone group.
PAGES = {p.stem: p for p in (QC / "plots" / "participants").rglob("P*.png")}
for pid in ("P0007", "P0008"):
    p = PAGES.get(pid, QC / "missing")
    check(p.exists() and p.stat().st_size > 5000, f"a page for {pid}")

print("\n=== the report ===")
check("45" in report and "valid ratings" in report,
      "the report states how many valid ratings there are")
check("incomplete_page" in report and "missing_response" in report,
      "and lists the unresolved statuses")
check("No participant is excluded" in report, "and says nobody was excluded")
check("exclusions.csv` does not exist" in report or "does not exist" in report,
      "and explains how to exclude someone after review")
check(not (QC / "reviewed_exclusions").exists(),
      "no exclusion plots are written while there are no exclusions")

print("\n=== a reviewed exclusion, once it is written by hand ===")
(QC / "exclusions.csv").write_text(
    "participant,reason\nP0007,did not understand the task\n", encoding="utf-8")
qc.main(["--session-type", "mock", "--merged-dir", str(MERGED), "--out", str(QC)])
report2 = (QC / "qc_report.md").read_text(encoding="utf-8")
check((QC / "reviewed_exclusions" / "overall" / "means_by_condition.png").exists(),
      "a second set of plots is written")
check("P0007" in report2 and "did not understand the task" in report2,
      "the report names the exclusion and its reason")
check("P0007" in PAGES and PAGES["P0007"].exists(),
      "the full dataset plots are still there, unchanged")
flags2 = list(csv.DictReader((QC / "participant_flags.csv").open(encoding="utf-8")))
check(any(f["participant"] == "P0007" for f in flags2),
      "and the excluded participant is still reported in full")

print("\n" + "=" * 60)
print(f"{len(failures)} failures" if failures else "ALL CHECKS PASSED")
for f in failures:
    print("  FAILED:", f)
print("=" * 60)
sys.exit(1 if failures else 0)
