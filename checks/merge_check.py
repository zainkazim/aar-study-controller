"""Offline check of pretest_merge.py.

It drives a complete mock session through the study controller with stubs, then
invents a response file with exactly the problems the merge has to catch: a
missing answer, a duplicate submission, an answer belonging to an interrupted
attempt, and a flagged trial. Everything is written into this scratchpad.
"""
import csv
import json
import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / "controller"
SCRATCH = Path(__file__).resolve().parent / "_output" / "merge_test"
LOG_ROOT = SCRATCH / "root"
OUT = SCRATCH / "out"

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


if SCRATCH.exists():
    shutil.rmtree(SCRATCH)
sys.path.insert(0, str(STUDY))

ctrl = load("study_ctrl", STUDY / "study2.py")
ctrl.stop_virtual = lambda: None
ctrl.register_virtual_player = lambda *a, **k: None
ctrl.start_virtual_from_zero = lambda *a, **k: None
ctrl.STUDY_LOG_DIRS = {t: LOG_ROOT / "logs" / "study" / t for t in ctrl.STUDY_SESSION_TYPES}

ORDERS = ROOT / "setup_record" / "orders_P0001-P0036.csv"
CONDITIONS = [1, 2, 3, 4, 5, 6]
HP_MAP = ["identity", "dt770_le_16ohm", "mushroom_12k"]


class FakeReal:
    def stop_now(self):
        return False

    def start_from_zero(self):
        return True

    def load_signal(self, path):
        pass


state = {"condition": 1, "virtual_stimulus": "", "real_stimulus": "none",
         "virtual_playing": False, "real_playing": False,
         "virtual_gain": 0.5, "real_gain": ctrl.compute_real_gain(
             0.5, 0.0, ctrl.LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN), "hp": 0}
real = FakeReal()

print("\n=== driving a mock session with known problems ===")
s = ctrl.StudyRunner("P0007", ORDERS, CONDITIONS, HP_MAP, "mock")
attempt_of = {}
for i in range(1, 25):
    s.next_trial(state, real)
    if i == 5:
        # interrupted first, then a clean repeat. The interrupted one must never
        # be matched to an answer.
        s.cue(state, real)
        s.stop(state, real, aborted=True, reason="participant stopped to ask")
        aborted_id = s.attempt_id
        s.repeat_trial(state, real, reason="re-run after the interruption")
    s.cue(state, real)
    s.pending_onset_t = 0.0
    s.service(state)
    s.stop(state, real)
    attempt_of[i] = s.attempt_id
    if i == 9:
        s.flag_unclear(state, "participant had already moved on")
    else:
        s.confirm_rated(state)
s.close()
session_id = s.session_id
print(f"  session {session_id}, log {s.log_path}")

# ------------------------------- an invented form, fetched the way Google gives it

QUESTION_TITLES = [
    "Do you perceive the sound source outside of your head?",
    "Do you have the impression the sound is coming from the loudspeaker?",
    "Does it sound like the original room?",
    "Does the sound field integrate well into the room?",
    "Do you like what you hear?",
]


def build_form(trials=24, break_after=12):
    """The template as the Forms API returns it: page 1, then one page a trial."""
    items = []
    question_ids = {"profile": {}, "trials": {}}
    counter = [0]

    def question(title):
        counter[0] += 1
        qid = f"q{counter[0]}"
        items.append({"itemId": f"i{counter[0]}", "title": title,
                      "questionItem": {"question": {"questionId": qid}}})
        return qid

    for word in ("Age", "Height", "Gender", "Experience with listening tests and audio"):
        question_ids["profile"][word.split()[0].lower()] = question(word)
    for trial in range(1, trials + 1):
        items.append({"itemId": f"p{trial}", "title": f"Trial {trial} of {trials}",
                      "pageBreakItem": {}})
        question_ids["trials"][trial] = [question(t) for t in QUESTION_TITLES]
        if trial == break_after:
            items.append({"itemId": "pbreak", "title": "Break", "pageBreakItem": {}})
    # The optional last page, as create_study_form_DRAFT.gs builds it.
    items.append({"itemId": "pcomments", "title": "Final comments", "pageBreakItem": {}})
    question_ids["comment"] = question("Any comments about the study")
    return {"items": items}, question_ids


def build_response(question_ids, answers_by_trial, profile, submitted, comment=""):
    """One submitted form: page 1 plus every trial page that was answered, and
    the optional comment when one was typed."""
    answers = {}

    def put(qid, value):
        answers[qid] = {"textAnswers": {"answers": [{"value": str(value)}]}}

    for word, qid in question_ids["profile"].items():
        put(qid, profile[word])
    if comment:
        put(question_ids["comment"], comment)
    for trial, ratings in answers_by_trial.items():
        for qid, value in zip(question_ids["trials"][trial], ratings):
            if value != "":
                put(qid, value)
    return {"responseId": f"r{submitted}", "createTime": submitted,
            "lastSubmittedTime": submitted, "answers": answers}


def write_fetched(name, participant, session_id, form, responses):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    path = SCRATCH / name
    path.write_text(json.dumps({
        "participant": participant,
        "session_id": session_id,
        "session_type": "mock",
        "form_id": "FORM_" + participant,
        "fetched": "2026-09-17T18:00:00",
        "form": form,
        "responses": responses,
    }, indent=2), encoding="utf-8")
    return path


PROFILE = {"age": "29", "height": "175 cm", "gender": "female",
           "experience": "Experienced: I have taken part in listening tests before"}

form, question_ids = build_form()
faulty_answers = {}
for trial in range(1, 25):
    if trial == 12:
        continue                                   # the page was never answered
    if trial == 3:
        faulty_answers[trial] = [6, 5, "", 4, 3]   # one question left empty
        continue
    faulty_answers[trial] = [6, 5, 4, 4, 3]
faulty_answers[1] = ["6  Clearly YES", 5, 4, 4, 3]  # the text label form

responses_json = write_fetched(
    "fetched_P0007.json", "P0007", session_id, form,
    [build_response(question_ids, faulty_answers, PROFILE, "2026-09-16T10:30:00Z")])
print(f"  {len(faulty_answers)} answered pages written to {responses_json.name}")

# The same session submitted twice, kept apart so it does not mask the rest.
duplicate_json = write_fetched(
    "fetched_P0007_twice.json", "P0007", session_id, form,
    [build_response(question_ids, faulty_answers, PROFILE, "2026-09-16T10:30:00Z"),
     build_response(question_ids, faulty_answers, PROFILE, "2026-09-16T10:41:00Z")])

# --------------------------------------------------------------- run the merge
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

print("\n=== merging ===")
code = merge.main(["--participant", "P0007", "--session-type", "mock",
                   "--responses", str(responses_json), "--out", str(OUT)])
check(code == 0, "the merge ran")

merged = list(csv.DictReader((OUT / "merged_trials.csv").open(encoding="utf-8")))
attempts = list(csv.DictReader((OUT / "attempts.csv").open(encoding="utf-8")))
problems = list(csv.DictReader((OUT / "problems.csv").open(encoding="utf-8")))
approved = [r for r in csv.DictReader(ORDERS.open(encoding="utf-8"))
            if r["participant_id"] == "P0007"]
approved.sort(key=lambda r: int(r["trial"]))
by_trial = {int(m["trial"]): m for m in merged}

print("\n=== what the merge concluded ===")
check(len(merged) == 24, "24 trial rows", str(len(merged)))
status = {t: m["match_status"] for t, m in by_trial.items()}
check(sum(1 for v in status.values() if v == "matched") == 21,
      "21 trials matched", str(sorted(status.items())))
check(status[12] == "missing_response", "trial 12 reported as missing", status[12])
check(status[3] == "incomplete_page",
      "trial 3 answered with four of five questions is reported", status[3])
check(status[5] == "matched",
      "trial 5 matches the confirmed attempt, not the interrupted one", status[5])
check(by_trial[5]["rated_attempt_id"] != aborted_id,
      "and the interrupted attempt is not the rated one")
check(status[9] == "flagged_for_review", "trial 9 stays flagged", status[9])
check(len(problems) == 3, "three rows need a decision", str(len(problems)))

print("\n=== the assigned design survived the merge ===")
check([m["condition_code"] for m in merged] == [a["condition"] for a in approved],
      "condition codes are the approved ones")
check([m["signal"] for m in merged] ==
      [{"S1": "speech", "S2": "sax"}[a["stimulus"]] for a in approved],
      "signals are the approved ones")
check([m["distractor"] for m in merged] == [a["distractor"] for a in approved],
      "distractor states are the approved ones")
check(all(m["group"] == approved[0]["group"] for m in merged), "group carried through")
check(all(m["device"] == "dt770" for m in merged) or approved[0]["group"] == "G1",
      "headphone follows the group")

print("\n=== ratings ===")
check(by_trial[1]["q1"] == "6" and by_trial[1]["q5"] == "3",
      "the six point answers came through, text labels included",
      f"{by_trial[1]['q1']}/{by_trial[1]['q5']}")
check(all(by_trial[3][f"q{i}"] == "" for i in range(1, 6)),
      "an incomplete page sets NO analysis value until it is reviewed",
      str([by_trial[3][f"q{i}"] for i in range(1, 6)]))
check("five answers" in by_trial[3]["note"], "and the reason is stated",
      by_trial[3]["note"])
check(all(by_trial[5][f"q{i}"] != "" for i in range(1, 6)),
      "the repeated trial keeps its five ratings")
check(by_trial[1]["rating_source"] == by_trial[1]["rated_attempt_id"],
      "a matched trial names the attempt its rating came from")

print("\n=== every raw answer is preserved ===")
raw = list(csv.DictReader((OUT / "responses_all.csv").open(encoding="utf-8")))
check(len(raw) == 23, "all 23 answered pages are written out", str(len(raw)))
partial = [r for r in raw if r["trial"] == "3"]
check(len(partial) == 1 and partial[0]["q3"] == "",
      "the incomplete page is kept exactly as it arrived")
check(sum(1 for r in raw if r["used_as_analysis_value"] == "yes") == 21,
      "21 answers are used as analysis values",
      str(sum(1 for r in raw if r["used_as_analysis_value"] == "yes")))
check(all(by_trial[t][f"q{i}"] == "" for t in (12,) for i in range(1, 6)),
      "a missing answer leaves the ratings empty")

print("\n=== the same form submitted twice is caught ===")
OUT_DUP = SCRATCH / "out_duplicate"
code_dup = merge.main(["--participant", "P0007", "--session-type", "mock",
                       "--responses", str(duplicate_json), "--out", str(OUT_DUP)])
dup_merged = {int(m["trial"]): m for m in
              csv.DictReader((OUT_DUP / "merged_trials.csv").open(encoding="utf-8"))}
check(dup_merged[1]["match_status"] == "duplicate",
      "a second submission makes every answered trial a duplicate",
      dup_merged[1]["match_status"])
check(all(dup_merged[1][f"q{i}"] == "" for i in range(1, 6)),
      "and no analysis value is set")
check("UNRESOLVED" in dup_merged[1]["note"], "and it is called unresolved")

print("\n=== every attempt is preserved ===")
check(len(attempts) == 25, "25 attempts for 24 trials", str(len(attempts)))
aborted = [a for a in attempts if a["final_status"] == "aborted"]
check(len(aborted) == 1, "the interrupted attempt is still there")
check(aborted[0]["was_rated"] == "no", "and it was never the rated one")
check("participant stopped to ask" in aborted[0]["repeat_reason"],
      "with the reason it was interrupted", aborted[0]["repeat_reason"])
check(any("re-run after the interruption" in a["repeat_reason"] for a in attempts),
      "and the reason it was repeated")
check(sum(1 for a in attempts if a["was_rated"] == "yes") == 23,
      "23 attempts were confirmed as rated",
      str(sum(1 for a in attempts if a["was_rated"] == "yes")))
check(by_trial[1]["experience"].startswith("Experienced"),
      "page 1 of the same form carries the experience answer",
      by_trial[1]["experience"])
check(all(a["rendered_condition_id"] == a["condition_db_id"] for a in attempts),
      "every attempt rendered the condition it was assigned")

print("\n=== the participant summary ===")
summary = list(csv.DictReader((OUT / "participants.csv").open(encoding="utf-8")))[0]
check(summary["trials_matched"] == "21", "summary counts the matched trials")
check(summary["complete"] == "no", "an incomplete participant is not called complete")
check(summary["attempts_aborted"] == "1", "aborted attempts are counted")
check(summary["repeated_trials"] == "1", "repeated trials are counted")
check(summary["problems"] == "3", "problems are counted")
check(summary.get("age") == PROFILE["age"],
      "participants.csv keeps age", repr(summary.get("age")))
check(summary.get("height") == PROFILE["height"],
      "participants.csv keeps height", repr(summary.get("height")))
check(summary.get("gender") == PROFILE["gender"],
      "participants.csv keeps gender", repr(summary.get("gender")))
check(summary.get("final_comment", None) == "",
      "a skipped comments page leaves final_comment empty", repr(summary.get("final_comment")))

print("\n=== nothing leaked into production ===")
check(not (LOG_ROOT / "logs" / "study" / "production").exists(),
      "no production log folder was created")

print("\n=== a clean session, nothing wrong with it ===")
state2 = {"condition": 1, "virtual_stimulus": "", "real_stimulus": "none",
          "virtual_playing": False, "real_playing": False,
          "virtual_gain": 0.5, "real_gain": ctrl.compute_real_gain(
              0.5, 0.0, ctrl.LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN), "hp": 0}
clean = ctrl.StudyRunner("P0008", ORDERS, CONDITIONS, HP_MAP, "mock")
clean_attempts = {}
for i in range(1, 25):
    clean.next_trial(state2, real)
    clean.cue(state2, real)
    clean.pending_onset_t = 0.0
    clean.service(state2)
    clean.stop(state2, real)
    clean_attempts[i] = clean.attempt_id
    clean.confirm_rated(state2)
clean.close()

clean_form, clean_ids = build_form()
# Mentions a trial number on purpose: the answer text must never be read as a page.
CLEAN_COMMENT = "Trial 5 felt long, and the drums were loud near the loudspeaker."
clean_answers = {trial: [5, 4, "6  Clearly YES", 3, 2] for trial in range(1, 25)}
clean_json = write_fetched(
    "fetched_P0008.json", "P0008", clean.session_id, clean_form,
    [build_response(clean_ids, clean_answers, PROFILE, "2026-09-16T12:30:00Z",
                    comment=CLEAN_COMMENT)])

OUT2 = SCRATCH / "out_clean"
code2 = merge.main(["--participant", "P0008", "--session-type", "mock",
                    "--responses", str(clean_json), "--out", str(OUT2)])
check(code2 == 0, "the clean merge ran")
clean_merged = list(csv.DictReader((OUT2 / "merged_trials.csv").open(encoding="utf-8")))
clean_problems = list(csv.DictReader((OUT2 / "problems.csv").open(encoding="utf-8")))
clean_att = list(csv.DictReader((OUT2 / "attempts.csv").open(encoding="utf-8")))
clean_raw = list(csv.DictReader((OUT2 / "responses_all.csv").open(encoding="utf-8")))
clean_summary = list(csv.DictReader((OUT2 / "participants.csv").open(encoding="utf-8")))[0]
check(len(clean_merged) == 24, "24 trial rows")
check(all(m["match_status"] == "matched" for m in clean_merged),
      "24 of 24 matched",
      str({m["match_status"] for m in clean_merged}))
check(len(clean_problems) == 0, "no problems", str(len(clean_problems)))
check(len(clean_att) == 24, "24 attempts, one per trial", str(len(clean_att)))
check(all(a["was_rated"] == "yes" for a in clean_att), "24 confirmed attempts")
check(all(a["final_status"] == "rated" for a in clean_att),
      "every attempt ends as rated", str({a["final_status"] for a in clean_att}))
check(all(m[f"q{i}"] != "" for m in clean_merged for i in range(1, 6)),
      "every trial has all five answers")
check(all(m["rating_source"] == m["rated_attempt_id"] for m in clean_merged),
      "every rating names the confirmed attempt it came from")
check(all(r["used_as_analysis_value"] == "yes" for r in clean_raw),
      "all 24 raw answers are used")
check(clean_summary["trials_matched"] == "24", "summary says 24 matched",
      clean_summary["trials_matched"])
check(clean_summary["trials_with_five_answers"] == "24", "and five answers each")
check(clean_summary["problems"] == "0", "and no problems")
check(clean_summary.get("final_comment") == CLEAN_COMMENT,
      "the final comment is kept word for word in participants.csv",
      repr(clean_summary.get("final_comment")))
check(clean_summary["attempts_aborted"] == "0", "no aborted attempts")
check(clean_summary["repeated_trials"] == "0", "no repeated trials")
check(clean_summary["complete"] == "yes", "the participant is marked complete",
      clean_summary["complete"])

print("\n" + "=" * 60)
print(f"{len(failures)} failures" if failures else "ALL CHECKS PASSED")
for f in failures:
    print("  FAILED:", f)
print("=" * 60)
sys.exit(1 if failures else 0)
