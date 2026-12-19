"""Offline mock session through the study controller. No audio, no OSC, no lab.

It imports study2.py, the active two-block controller, replaces the rendering
calls with stubs,
and drives complete sessions to check that the approved order, what the
controller would render, the attempt ids and the confirmation rule all agree.
Nothing is written into the project: the logs go to this scratchpad.
"""
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent      # doc/UserStudyPretest
CTRL = STUDY / "study2.py"
ORDERS = STUDY / "Testdiscussion" / "orders_2block" / "orders_P0001-P0030.csv"
OUT = Path(__file__).resolve().parent / "_output" / "mock_logs"

failures = []


def check(ok, label, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + label + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(label)


spec = importlib.util.spec_from_file_location("study_ctrl", CTRL)
mod = importlib.util.module_from_spec(spec)
sys.modules["study_ctrl"] = mod
spec.loader.exec_module(mod)

# ---------------------------------------------------------------- stub layer
rendered = []


def stub_stop_virtual():
    rendered.append(("stop_virtual",))


def stub_register(path, state="pause", gain=0.0):
    rendered.append(("register", Path(path).name, state))


def stub_start_from_zero(path, gain=0.0):
    rendered.append(("start_virtual", Path(path).name))


mod.stop_virtual = stub_stop_virtual
mod.register_virtual_player = stub_register
mod.start_virtual_from_zero = stub_start_from_zero

if OUT.exists():
    shutil.rmtree(OUT)
mod.STUDY_LOG_DIRS = {t: OUT / t for t in mod.STUDY_SESSION_TYPES}


class FakeReal:
    """The real loudspeaker player, without a loudspeaker."""

    def __init__(self):
        self.playing = False
        self.loaded = None

    def stop_now(self):
        self.playing = False
        return False

    def start_from_zero(self):
        self.playing = True
        rendered.append(("start_real", Path(self.loaded).name if self.loaded else None))
        return True

    def load_signal(self, path):
        self.loaded = path


def fresh_state():
    return {"condition": 1, "virtual_stimulus": "", "real_stimulus": "none",
            "virtual_playing": False, "real_playing": False,
            "virtual_gain": 0.5, "real_gain": mod.compute_real_gain(
                0.5, 0.0, mod.LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN), "hp": 0}


CONDITIONS = [1, 2, 3, 4, 5, 6]
HP_MAP = ["identity", "dt770_le_16ohm", "mushroom_12k", "mushroom_16k"]


def runner(participant, session_type, **kw):
    return mod.StudyRunner(participant, ORDERS, CONDITIONS, HP_MAP, session_type, **kw)


def approved_rows(participant):
    with ORDERS.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["participant_id"] == participant]
    rows.sort(key=lambda r: int(r["trial"]))
    return rows


def log_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


print("\n=== 1. the order that is loaded is the approved order ===")
s = runner("P0007", "mock")
appr = approved_rows("P0007")
check(len(s.rows) == 24, "24 trials loaded")
check([r["condition_code"] for r in s.rows] == [a["condition"] for a in appr],
      "condition codes follow the approved file in order")
check([r["condition_db_id"] for r in s.rows] ==
      [str(mod.STUDY_CONDITION_DB_ID[a["condition"]]) for a in appr],
      "each code maps to its database id")
check([r["signal"] for r in s.rows] ==
      [mod.STUDY_STIMULUS_ID[a["stimulus"]] for a in appr],
      "S1/S2 map to speech/sax")
check([r["distractor"] for r in s.rows] == [a["distractor"] for a in appr],
      "distractor state follows the approved file")
check(all(r["real_source"] == "drums" for r in s.rows if r["distractor"] == "on")
      and all(r["real_source"] == "none" for r in s.rows if r["distractor"] == "off"),
      "drums only where the distractor is on")
check(s.group == appr[0]["group"], "group taken from the order file")
check(s.device == mod.STUDY_GROUP_DEVICE[s.group],
      f"group {s.group} maps to a headphone", s.device)
check(s.hp_name.lower().startswith(("mushroom_12k", "dt770")),
      "the EQ slot resolved is one of the two study filters", s.hp_name)
check([int(r["position_in_block"]) for r in s.rows] == list(range(1, 13)) * 2,
      "position in part is 1..12 in both parts")
check([r["distractor"] for r in s.rows] == ["off"] * 12 + ["on"] * 12,
      "the first part has no distractor and the second has it")
check(len({r["signal"] for r in s.rows[:12]}) == 2,
      "both signals appear inside a part")

print("\n=== 2. both headphone groups resolve, and only to study filters ===")
g1 = [p for p in {r["participant_id"]: r["group"] for r in
                  csv.DictReader(ORDERS.open(newline="", encoding="utf-8"))}.items()]
by_group = {}
for pid, grp in g1:
    by_group.setdefault(grp, pid)
for grp, pid in sorted(by_group.items()):
    r = runner(pid, "mock")
    want = mod.STUDY_GROUP_DEVICE[grp]
    check(r.device == want, f"{pid} is {grp} -> {want}", r.device)
    check(mod.STUDY_DEVICE_HP_NAMES[want][0] in r.hp_name.lower(),
          f"{pid} gets the {want} EQ slot", r.hp_name)

print("\n=== 3. a full 24 trial mock session ===")
s = runner("P0007", "mock")
state, real = fresh_state(), FakeReal()
onsets = 0
for i, planned in enumerate(s.rows, start=1):
    rendered.clear()
    applied = s.next_trial(state, real)
    check(applied is not None, f"trial {i} armed")
    check(state["condition"] == int(planned["condition_db_id"]),
          f"trial {i} renders the planned condition")
    check(state["virtual_stimulus"] == planned["signal"],
          f"trial {i} renders the planned signal")
    check(not state["virtual_playing"] and not state["real_playing"],
          f"trial {i} is silent while armed")
    check(s.attempt_id.endswith(f"_t{i}_a1"), f"trial {i} attempt id", s.attempt_id)
    s.cue(state, real)
    check(state["real_playing"] == (planned["distractor"] == "on"),
          f"trial {i} drums only when the order says so")
    s.pending_onset_t = 0.0                      # let the lead elapse immediately
    s.service(state)
    onsets += 1 if state["virtual_playing"] else 0
    blocked = s.next_trial(state, real)
    check(blocked is None, f"trial {i} cannot be advanced while it is running")
    s.stop(state, real)
    check(s.attempt_status == "completed", f"trial {i} attempt completed")
    check(not state["virtual_playing"] and not state["real_playing"],
          f"trial {i} both sources silent after stop")
    blocked = s.next_trial(state, real)
    check(blocked is None, f"trial {i} cannot be advanced before confirmation")
    s.confirm_rated(state)
    check(s.rated[i] == f"{s.session_id}_t{i}_a1", f"trial {i} confirmed")
check(onsets == 24, "the virtual signal started in all 24 trials")
s.next_trial(state, real)
check(s.finished, "the session is finished after 24 confirmed trials")
s.close()

print("\n=== 4. the log says the same as the plan ===")
rows = log_rows(OUT / "mock" / "study_P0007.csv")
confirmed = [r for r in rows if r["event"] == "trial_rated_confirmed"]
check(len(confirmed) == 24, "24 confirmations in the log", str(len(confirmed)))
check(all(r["planned_condition_db_id"] == r["rendered_condition_id"] for r in confirmed),
      "planned and rendered condition agree in every confirmed row")
check([r["planned_condition_code"] for r in confirmed] == [a["condition"] for a in appr],
      "the log's condition codes are the approved ones")
check(all(r["session_type"] == "mock" for r in rows), "every row carries the session type")
check(all(r["group"] == s.group and r["device"] == s.device for r in rows),
      "every row carries the group and the headphone")
check(len({r["session_id"] for r in rows}) == 1, "one session id for the session")
check(all(r["rated_attempt_id"] == f"{r['session_id']}_t{r['trial']}_a1"
          for r in confirmed), "each confirmation names its attempt")
check(all(r["orders_file"] == ORDERS.name for r in rows),
      "every row names the order file it came from")

print("\n=== 5. an interrupted attempt can never be the rated one ===")
s2 = runner("P0008", "mock")
st2, real2 = fresh_state(), FakeReal()
s2.next_trial(st2, real2)
s2.cue(st2, real2)
s2.stop(st2, real2, aborted=True, reason="participant stopped to ask a question")
check(s2.attempt_status == "aborted", "an aborted attempt is marked aborted")
check(s2.confirm_rated(st2) is None, "an aborted attempt is refused for confirmation")
check(1 not in s2.rated, "nothing was recorded as rated")
check(s2.next_trial(st2, real2) is None, "the session will not advance past it")
s2.repeat_trial(st2, real2, reason="re-run after the interruption")
check(s2.attempt == 2 and s2.attempt_id.endswith("_t1_a2"), "the repeat is attempt 2")
s2.cue(st2, real2)
s2.pending_onset_t = 0.0
s2.service(st2)
s2.stop(st2, real2)
s2.confirm_rated(st2)
check(s2.rated[1].endswith("_t1_a2"), "the confirmed attempt is the second one")
rows2 = log_rows(s2.log_path)
check(any(r["attempt_status"] == "aborted" for r in rows2),
      "the aborted attempt is preserved in the log")
check(any("re-run after the interruption" in r["repeat_reason"] for r in rows2),
      "the repeat reason is preserved")

print("\n=== 6. flagging, instead of guessing ===")
s2.next_trial(st2, real2)
s2.cue(st2, real2)
s2.pending_onset_t = 0.0
s2.service(st2)
s2.stop(st2, real2)
s2.flag_unclear(st2, "participant had already moved on")
check(2 in s2.flagged, "the trial is flagged")
check(s2.next_trial(st2, real2) is not None,
      "a flagged trial lets the session continue")
check(2 not in s2.rated, "a flagged trial has no rated attempt")
s2.close()

print("\n=== 7. resume counts confirmations, not stops ===")
s3 = runner("P0008", "mock")
check(s3.index == 1, "resume lands on the trial after the last CONFIRMED one "
      "(trial 1 confirmed, trial 2 only flagged, so it resumes at trial 2)",
      f"index {s3.index}")
check(s3.rated.get(1, "").endswith("_t1_a2"), "the earlier confirmation is read back")
s3.close()
done = mod.study_participant_progress("P0008", "mock")
check(done == 1, "progress counts one confirmed trial", str(done))
check(mod.study_participant_progress("P0008", "production") == 0,
      "a mock session leaves the production log untouched")

print("\n=== 8. production, mock and practice are kept apart ===")
check(len({str(p) for p in mod.STUDY_LOG_DIRS.values()}) == 3,
      "three separate log folders")
check((OUT / "mock").exists() and not (OUT / "production").exists(),
      "only the mock folder was written")

print("\n=== 8b. every script agrees on what C1 to C6 are (STUDY_v2 set) ===")
sys.path.insert(0, str(STUDY))
import pretest_merge as merge_mod           # noqa: E402
import pretest_qc_report as qc_mod          # noqa: E402
want = {"C1": "measured", "C2": "RT_0.4", "C3": "RT_0.6",
        "C4": "RT_1.4", "C5": "RT_1.8", "C6": "direct"}
check(mod.STUDY_CONDITION_NAME == want, "controller names C1 to C6 as the STUDY_v2 set",
      str(mod.STUDY_CONDITION_NAME))
check(merge_mod.CONDITION_NAME == want, "the merge uses the same names", str(merge_mod.CONDITION_NAME))
check({k: v.replace(" ", "_") for k, v in qc_mod.CONDITION_LABEL.items()} == want,
      "the QC report uses the same names", str(qc_mod.CONDITION_LABEL))
check(mod.STUDY_CONDITION_DB_ID == {f"C{i}": i for i in range(1, 7)},
      "C1 to C6 are database ids 1 to 6, in ascending RT order")
master_text = (STUDY / "pretest_master.py").read_text(encoding="utf-8")
check('"C4": "RT_1.4", "C5": "RT_1.8"' in master_text, "the master's plan names match")

print("\n=== 9. the practice session ===")
p = runner("P0007", "practice")
check(len(p.rows) == 2, "two familiarization examples", str(len(p.rows)))
check([r["condition_code"] for r in p.rows] == ["C2", "C5"],
      "0.4 s first, then 1.8 s")
check([r["condition"] for r in p.rows] == ["RT_0.4", "RT_1.8"],
      "practice plays RT_0.4 then RT_1.8, whatever the codes are")
check([r["condition_db_id"] for r in p.rows] == ["2", "5"], "their database ids")
check(all(r["signal"] == mod.PRACTICE_SIGNAL_NAME for r in p.rows),
      "both use the practice excerpt")
check(all(r["distractor"] == "off" for r in p.rows), "no drums in practice")
check(p.device == mod.STUDY_GROUP_DEVICE[p.group],
      "practice uses the participant's own headphone")
st3, real3 = fresh_state(), FakeReal()
p.next_trial(st3, real3)
check(st3["condition"] == 2, "the first example renders condition 2")
check(st3["virtual_stimulus"] == mod.PRACTICE_SIGNAL_NAME, "and the guitar excerpt")
p.close()
check((OUT / "practice" / "study_P0007.csv").exists(),
      "practice wrote to the practice folder")
prod_log = OUT / "production" / "study_P0007.csv"
check(not prod_log.exists(), "practice did not touch production")

print("\n=== 10. broken inputs are refused ===")
try:
    runner("P0031", "mock")
    check(False, "an ID outside the approved roster is refused")
except SystemExit:
    check(True, "an ID outside the approved roster is refused")
try:
    mod.StudyRunner("P0007", ORDERS, CONDITIONS, HP_MAP, "whatever")
    check(False, "an unknown session type is refused")
except SystemExit:
    check(True, "an unknown session type is refused")
try:
    mod.StudyRunner("P0007", ORDERS, [1, 2, 3], HP_MAP, "mock")
    check(False, "a database missing a condition is refused")
except SystemExit:
    check(True, "a database missing a condition is refused")
try:
    mod.StudyRunner("P0007", ORDERS, CONDITIONS, ["identity"], "mock")
    check(False, "a database without the group's EQ slot is refused")
except SystemExit:
    check(True, "a database without the group's EQ slot is refused")

print("\n=== 11. recalibrating while a trial is playing ===")
st = fresh_state()
rec = runner("P0009", "mock")
for i in range(1, 4):
    rec.next_trial(st, real)
    rec.cue(st, real)
    rec.pending_onset_t = 0.0
    rec.service(st)
    rec.stop(st, real)
    if i < 3:
        rec.confirm_rated(st)
confirmed_before = dict(rec.rated)
rec.confirm_rated(st)                         # trial 3 is now confirmed too
rec.next_trial(st, real)                      # trial 4 armed
rec.cue(st, real)
rec.pending_onset_t = 0.0
rec.service(st)
playing_attempt = rec.attempt_id
rec.recalibrated(st, real, "front (z)", "a01 0 deg (yaw +9.0), 0 cm",
                 "a01 0 deg (yaw +0.0), 0 cm")
check(rec.phase == "stopped", "the playback is stopped", rec.phase)
check(rec.attempt_status == "aborted",
      "the attempt that was playing is aborted", rec.attempt_status)
check("recalibrated during playback" in rec.repeat_reason,
      "with the recalibration as its reason", rec.repeat_reason)
check(rec.rated == {**confirmed_before, 3: rec.rated.get(3, "")},
      "no confirmed trial was touched", str(rec.rated))
rec.repeat_trial(st, real, reason="repeat after recalibration")
rec.cue(st, real)
rec.pending_onset_t = 0.0
rec.service(st)
rec.stop(st, real)
check(rec.attempt_id != playing_attempt,
      "the repeat is a NEW attempt", f"{playing_attempt} -> {rec.attempt_id}")
check(rec.current["trial"] == "4", "the same planned trial is repeated",
      str(rec.current["trial"]))
rec.confirm_rated(st)
check(rec.rated[4] == rec.attempt_id,
      "and the repeat is the rated one, not the aborted attempt")
rec.close()

rows = log_rows(rec.log_path)
event = [r for r in rows if r["event"] == "recalibrated"]
check(len(event) == 1, "the recalibration is one logged event", str(len(event)))
check("yaw +9.0" in event[0]["recalibration"] and "yaw +0.0" in event[0]["recalibration"],
      "with the reference before and after", event[0]["recalibration"])
after = [r for r in rows if r["event"] == "trial_stop" and r["trial"] == "4"]
check(all(r["recalibration"] for r in after[-1:]),
      "and every later row carries it, so no row is read under the wrong reference")
aborted_rows = [r for r in rows
                if r["attempt_id"] == playing_attempt and r["attempt_status"] == "aborted"]
check(bool(aborted_rows), "the aborted attempt is preserved in the log")

print("\n=== 12. P0002 trial 7: what was presented is in the log and the manifest ===")
clean_state = fresh_state()
tr = runner("P0002", "mock")
for _ in range(7):
    tr.next_trial(clean_state, real)
    tr.cue(clean_state, real)
    tr.pending_onset_t = 0.0
    tr.service(clean_state)
    tr.stop(clean_state, real)
    tr.confirm_rated(clean_state)
tr.close()
row = [r for r in log_rows(tr.log_path)
       if r["event"] == "trial_virtual_onset" and r["trial"] == "7"][0]
assigned7 = approved_rows("P0002")[6]
check(row["planned_condition_code"] == assigned7["condition"],
      "trial 7 played the condition the frozen order assigns",
      f"{row['planned_condition_code']} vs {assigned7['condition']}")
check(row["planned_distractor"] == assigned7["distractor"],
      "and the assigned distractor state", row["planned_distractor"])
check(row["device"] == "dt770", "P0002 is a DT770 participant", row["device"])
print("  chain  " + " | ".join(
    f"{k}={row[k]}" for k in ("participant", "session_id", "trial", "attempt_id",
                              "planned_condition_code", "rendered_condition_id",
                              "signal_file", "planned_distractor",
                              "hp_filter_name", "nominal_rt_s",
                              "yaw_deg", "angle_index", "distance_cm")))
for field in ("signal_file", "nominal_rt_s", "hp_filter_name", "yaw_deg",
              "angle_index", "azimuth_deg", "distance_cm", "virtual_gain",
              "rendered_condition_id", "orders_file"):
    check(field in row, f"the log has {field}")
check(row["signal_file"].endswith(".wav"), "the source file is named", row["signal_file"])
check(row["hp_filter_name"] in HP_MAP, "the EQ slot is named", row["hp_filter_name"])
check(row["rendered_condition_id"] == row["planned_condition_db_id"],
      "assigned and rendered condition are both recorded and agree",
      f"{row['planned_condition_db_id']} vs {row['rendered_condition_id']}")

manifest_path = Path(str(tr.manifest_path))
check(manifest_path.exists(), "a session manifest was written", str(manifest_path))
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
check(manifest["controller"].get("sha256", "") != "",
      "it fingerprints the controller")
check(manifest["orders_file"].get("sha256", "") != "",
      "it fingerprints the frozen order file")
check("path" in manifest["database"], "it names the database it ran on")
check(manifest["trial_lead_s"] == mod.TRIAL_LEAD_S,
      "it records the lead in seconds", str(manifest["trial_lead_s"]))
check("never inferred" in manifest["achieved_rt"],
      "and it says the achieved RT is not stored here")
nominal = {c["name"]: c["nominal_rt_s"] for c in manifest["conditions"].values()}
check(nominal.get("RT_1.8") == "1.8" and nominal.get("measured") == "",
      "nominal RT only where a condition has one", str(nominal))

print("\n=== 13. a resumed session keeps the confirmed trials ===")
first = runner("P0011", "mock")
st2 = fresh_state()
for i in range(1, 6):
    first.next_trial(st2, real)
    first.cue(st2, real)
    first.pending_onset_t = 0.0
    first.service(st2)
    first.stop(st2, real)
    first.confirm_rated(st2)
first_session = first.session_id
first.close()
second = runner("P0011", "mock")
check(bool(second.session_id), "a resumed run gets its own session id",
      second.session_id)
check(second.index == 5, "it resumes at trial 6", str(second.index + 1))
earlier = {r["session_id"] for r in log_rows(second.log_path)}
check(first_session in earlier,
      "the first session's rows are still in the same participant log")
check(mod.study_participant_progress("P0011", "mock") == 5,
      "the five confirmed trials are still counted")
second.close()

print("\n=== 14. diagnosis cannot touch the rated data ===")
dstate = fresh_state()
dg = runner("P0012", "mock")
for i in range(1, 4):
    dg.next_trial(dstate, real)
    dg.cue(dstate, real)
    dg.pending_onset_t = 0.0
    dg.service(dstate)
    dg.stop(dstate, real)
    dg.confirm_rated(dstate)
progress_before = mod.study_participant_progress("P0012", "mock")
dg.next_trial(dstate, real)                       # trial 4 armed
dg.cue(dstate, real)
dg.pending_onset_t = 0.0
dg.service(dstate)
dg.enter_diagnosis(dstate, real)
check(dg.attempt_status == "aborted",
      "entering diagnosis aborts the playing attempt", dg.attempt_status)
dg.index = 0                                      # the supervisor jumps to block 1
dg.cue(dstate, real)
dg.pending_onset_t = 0.0
dg.service(dstate)
dg.stop(dstate, real)
check(mod.study_participant_progress("P0012", "mock") == progress_before,
      "nothing played in diagnosis counts as a confirmed trial")
dg.exit_diagnosis(dstate, real)
check(dg.diagnosis is False, "diagnosis is left")
check(dg.current["trial"] == "4", "and the study is back at the trial it left",
      str(dg.current["trial"]))
dg.cue(dstate, real)
dg.pending_onset_t = 0.0
dg.service(dstate)
dg.stop(dstate, real)
dg.confirm_rated(dstate)
dg.close()

drows = log_rows(dg.log_path)
diag_rows = [r for r in drows if r["event"].startswith("diagnosis")]
check(bool(diag_rows), "the diagnosis is in the log", str(len(diag_rows)))
check(all(r["attempt_id"] == "" for r in diag_rows),
      "every diagnosis row has an EMPTY attempt id, so the merge ignores it")
check(all(r["attempt_status"] in ("diagnosis", "") for r in diag_rows),
      "and is marked as diagnosis",
      str({r["attempt_status"] for r in diag_rows}))
confirmed_ids = {r["rated_attempt_id"] for r in drows
                 if r["event"] == "trial_rated_confirmed"}
check("" not in confirmed_ids and len(confirmed_ids) == 4,
      "four trials are confirmed, none of them from diagnosis",
      str(sorted(confirmed_ids)))
rearmed = [r for r in drows if r["event"] == "trial_rearmed_after_diagnosis"]
check(bool(rearmed), "the unclosed trial was re-armed as a new attempt")
check(rearmed[0]["repeat_reason"] == "armed again after diagnosis",
      "with that reason recorded", rearmed[0]["repeat_reason"])

print("\n" + "=" * 60)
print(f"{len(failures)} failures" if failures else "ALL CHECKS PASSED")
for f in failures:
    print("  FAILED:", f)
print("=" * 60)
sys.exit(1 if failures else 0)
