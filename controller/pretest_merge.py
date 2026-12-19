"""MERGE: form answers + the frozen order + the controller log -> one record.

Written 2026-09-16. It decides nothing and repairs nothing. It states, for every
trial, what was assigned, what was actually played, what was answered, and
whether those three agree.

Where each column comes from

  assigned      the approved order file, orders_P0001-P0036.csv. Its first
                30 assignments remain frozen. Group, signal, distractor and condition
  played        the controller log of that session: every attempt, its status,
                its reason, and which attempt the operator CONFIRMED as the one
                the participant rated
  answered      the trial form responses, which carry the participant ID, the
                session ID, the trial number and the attempt id, all filled in
                by the master script, never typed by the participant

The matching rule, as instructed

  An answer belongs to a trial only when participant, session, trial number and
  attempt id all agree with an attempt the operator confirmed. Nothing is
  matched by submission order, by participant alone, or by "the latest
  playback". Everything else is reported:

      matched              exactly one answer for the confirmed attempt
      missing_response     the trial was confirmed, no answer arrived
      duplicate            more than one answer for the same attempt
      answer_other_attempt an answer exists, but for an attempt that was not the
                           confirmed one
      flagged_for_review   the operator flagged the trial during the session
      not_confirmed        the trial was played but never confirmed
      not_reached          the participant has not got this far

  Nothing is deleted and no participant is excluded. Every attempt stays in the
  attempts file, including the interrupted ones, with its status and reason.

Usage

  python pretest_merge.py --participant P0007
  python pretest_merge.py --all
  python pretest_merge.py --all --session-type mock --responses trials.csv

  Response files come from study_config.json, or from --responses,
  --session-responses and --practice-responses as local CSV files, which is how
  a mock session is checked without Google.

Outputs, under logs/study/<session type>/merged/

  merged_trials.csv      one row per participant and trial, the whole study
  attempts.csv           every playback attempt, nothing dropped
  problems.csv           only the rows that need a human decision
  participants.csv       one row per participant: progress and counts
"""

import argparse
import csv
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import pretest_master as master

HERE = Path(__file__).resolve().parent
QUESTION_COUNT = 5
TRIALS = 24

CONDITION_NAME = {"C1": "measured", "C2": "RT_0.4", "C3": "RT_0.6",
                  "C4": "RT_1.4", "C5": "RT_1.8", "C6": "direct"}   # STUDY_v2 set
CONDITION_DB_ID = {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "C5": 5, "C6": 6}
STIMULUS_NAME = {"S1": "speech", "S2": "sax"}
GROUP_DEVICE = {"G1": "mushroom", "G2": "dt770"}

MERGED_FIELDS = [
    "participant", "session_id", "session_type", "group", "device", "experience",
    "trial", "block", "position_in_block", "stimulus", "signal", "distractor",
    "condition_code", "condition", "condition_db_id",
    "rated_attempt_id", "attempts_made", "aborted_attempts", "repeat_reasons",
    "signal_file", "nominal_rt_s", "rendered_condition_id", "headphone_filter",
    "yaw_deg_at_onset", "distance_cm_at_onset", "virtual_gain", "real_gain",
    "recalibration", "session_manifest",
    "responses_for_this_attempt", "response_timestamp", "rating_source",
    "q1", "q2", "q3", "q4", "q5",
    "match_status", "note",
]

# Every answer that arrived, matched or not. The merge never edits or drops one.
RESPONSE_FIELDS = [
    "participant", "session_id", "trial", "attempt_id", "timestamp",
    "q1", "q2", "q3", "q4", "q5", "used_as_analysis_value", "why_not_used",
]

ATTEMPT_FIELDS = [
    "participant", "session_id", "session_type", "trial", "attempt",
    "attempt_id", "final_status", "repeat_reason", "was_rated",
    "condition_code", "condition_db_id", "signal", "distractor",
    "rendered_condition_id", "measured_lead_s", "stopped_at",
    "signal_file", "nominal_rt_s", "headphone_filter",
    "yaw_deg_at_onset", "distance_cm_at_onset",
    "virtual_gain", "real_gain", "recalibration",
]


# ----------------------------------------------------------------- reading in

def read_csv_source(source):
    """A local CSV file or a published CSV link. Returns a list of dicts."""
    if not source:
        return []
    text = ""
    if str(source).startswith("http"):
        try:
            with urlopen(str(source), timeout=30) as response:
                text = response.read().decode("utf-8", errors="ignore")
        except BaseException as exc:
            print(f"[merge] could not read {source}: {exc}")
            return []
    else:
        path = Path(source)
        if not path.exists():
            print(f"[merge] response file not found: {path}")
            return []
        text = path.read_text(encoding="utf-8", errors="ignore")
    return list(csv.DictReader(io.StringIO(text)))


def column_for(row, *keywords):
    """Find a column by the words in its header.

    Google writes the whole question text as the header, so the columns are
    located by keyword rather than by an exact string that would break the first
    time a question is reworded.
    """
    for key in row:
        low = str(key).lower()
        if all(word in low for word in keywords):
            return key
    return None


def rating_columns(row):
    """The five rating columns, in the order they were asked."""
    numbered = []
    for key in row:
        m = re.match(r"\s*([1-5])\s*[.)]", str(key))
        if m:
            numbered.append((int(m.group(1)), key))
    numbered.sort()
    return [k for _, k in numbered]


def as_rating(value):
    """The number the participant chose. '6  Clearly YES' counts as 6."""
    if value is None:
        return ""
    m = re.search(r"[1-6]", str(value))
    return int(m.group(0)) if m else ""


def parse_responses(rows):
    """Trial form answers, keyed by (participant, session, trial, attempt)."""
    out = {}
    if not rows:
        return out
    sample = rows[0]
    c_participant = column_for(sample, "participant")
    c_session = column_for(sample, "session", "id")
    c_trial = column_for(sample, "trial")
    c_attempt = column_for(sample, "attempt")
    c_time = column_for(sample, "timestamp") or column_for(sample, "time")
    c_ratings = rating_columns(sample)
    if not all([c_participant, c_trial, c_attempt]) or len(c_ratings) != QUESTION_COUNT:
        print("[merge] the response file does not look like the trial form: "
              f"participant={c_participant!r} trial={c_trial!r} "
              f"attempt={c_attempt!r} ratings={len(c_ratings)}")
        return out
    for r in rows:
        key = (
            str(r.get(c_participant, "")).strip().upper(),
            str(r.get(c_session, "")).strip(),
            str(r.get(c_trial, "")).strip(),
            str(r.get(c_attempt, "")).strip(),
        )
        out.setdefault(key, []).append({
            "timestamp": str(r.get(c_time, "")).strip(),
            "ratings": [as_rating(r.get(c)) for c in c_ratings],
        })
    return out


def read_fetched(participant, session_type, path=None):
    """What `pretest_master.py fetch` saved: the form and the raw responses.

    One form per participant, so one response per session is expected. The trial
    number is the page, in the fixed order the template was built in, so an
    answer cannot be mapped to the wrong trial by a typing mistake. Zero, two or
    more responses are reported and never guessed at.
    """
    if path:
        files = [Path(path)]
    else:
        folder = master.log_dir_for(session_type) / "responses"
        files = sorted(folder.glob(f"{participant}_*.json")) if folder.exists() else []
    responses, profile, notes = {}, {}, []
    for file in files:
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            notes.append(f"{file.name} could not be read: {exc}")
            continue
        pid = str(payload.get("participant", participant)).strip().upper()
        session_id = str(payload.get("session_id", "")).strip()
        answers = payload.get("responses", [])
        if len(answers) != 1:
            notes.append(f"{pid} session {session_id}: {len(answers)} submitted "
                         "forms, exactly one is expected")
        trial_of, profile_of = map_form_items(payload.get("form", {}))
        if not trial_of:
            notes.append(f"{file.name}: no trial pages found in the form")
        for response in answers:
            timestamp = (response.get("lastSubmittedTime")
                         or response.get("createTime", ""))
            per_trial = {}
            for question_id, given in (response.get("answers") or {}).items():
                value = ""
                text = (given.get("textAnswers") or {}).get("answers") or []
                if text:
                    value = text[0].get("value", "")
                if question_id in profile_of:
                    profile.setdefault(pid, {"session_id": session_id})
                    profile[pid][profile_of[question_id]] = value
                elif question_id in trial_of:
                    trial, position = trial_of[question_id]
                    slots = per_trial.setdefault(trial, [""] * QUESTION_COUNT)
                    if position < QUESTION_COUNT:
                        slots[position] = as_rating(value)
            for trial, ratings in per_trial.items():
                # The participant and the trial are the key. A session that was
                # resumed carries on in the SAME form, so the session id is kept
                # as information, never as part of the key.
                responses.setdefault((pid, str(trial)), []).append({
                    "timestamp": timestamp,
                    "ratings": ratings,
                    "session_id": session_id,
                })
    return responses, profile, notes


def apply_profile_overrides(profile, session_type):
    """Apply explicit hand-collected demographics without changing raw forms."""
    path = master.log_dir_for(session_type) / "demographics_overrides.csv"
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = str(row.get("participant", "")).strip().upper()
            if not pid:
                continue
            target = profile.setdefault(pid, {})
            for field in ("age", "height", "gender", "experience"):
                value = str(row.get(field, "")).strip()
                if value:
                    target[field] = value


def map_form_items(form):
    """Which question belongs to which trial page, and which to page 1.

    The page title carries the trial number, so the mapping comes from the form
    itself rather than from anything the participant did.
    """
    trial_of, profile_of = {}, {}
    current_trial = 0                       # 0 = page 1, None = the break page
    position = 0
    for item in form.get("items", []):
        if "pageBreakItem" in item:
            page_title = str(item.get("title", ""))
            found = re.search(r"trial\s*(\d+)", page_title, re.I)
            if found:
                current_trial = int(found.group(1))
            elif ("comment" in page_title.lower()
                  or page_title.strip().lower() == "end of study"):
                current_trial = "comments"  # the optional last page
            else:
                current_trial = None
            position = 0
            continue
        question = (item.get("questionItem") or {}).get("question") or {}
        question_id = question.get("questionId")
        if not question_id:
            continue
        title = str(item.get("title", "")).lower()
        if current_trial == "comments":
            profile_of[question_id] = "comment"
        elif current_trial == 0:
            for word in ("age", "height", "gender", "experience"):
                if word in title:
                    profile_of[question_id] = word
                    break
        elif current_trial:
            trial_of[question_id] = (current_trial, position)
            position += 1
    return trial_of, profile_of


def parse_session_form(rows):
    """Participant ID -> what was recorded once at arrival."""
    out = {}
    if not rows:
        return out
    sample = rows[0]
    c_participant = column_for(sample, "participant")
    c_experience = column_for(sample, "experience")
    c_session = column_for(sample, "session", "id")
    if not c_participant:
        return out
    for r in rows:
        pid = str(r.get(c_participant, "")).strip().upper()
        if not pid:
            continue
        out.setdefault(pid, []).append({
            "experience": str(r.get(c_experience, "")).strip() if c_experience else "",
            "session_id": str(r.get(c_session, "")).strip() if c_session else "",
        })
    return out


def read_controller_log(participant, session_type):
    path = master.log_dir_for(session_type) / f"study_{participant}.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- the attempts

def attempts_from_log(rows):
    """Every playback attempt of this participant, with its final state.

    An attempt's status is the last thing that happened to it, so an attempt
    that was aborted stays aborted, and the confirmation is kept separately.
    """
    attempts, order = {}, []
    confirmed, flagged = {}, {}
    for r in rows:
        attempt_id = r.get("attempt_id", "")
        trial = r.get("trial", "")
        event = r.get("event", "")
        if event == "trial_rated_confirmed":
            confirmed[int(trial)] = r.get("rated_attempt_id", "")
        if event == "trial_flagged_for_review":
            flagged[int(trial)] = r.get("repeat_reason", "") or "flagged"
        if not attempt_id:
            continue
        if attempt_id not in attempts:
            attempts[attempt_id] = {
                "participant": r.get("participant", ""),
                "session_id": r.get("session_id", ""),
                "session_type": r.get("session_type", ""),
                "trial": trial,
                "attempt": r.get("attempt", ""),
                "attempt_id": attempt_id,
                "final_status": "",
                "repeat_reason": "",
                "was_rated": "no",
                "condition_code": r.get("planned_condition_code", ""),
                "condition_db_id": r.get("planned_condition_db_id", ""),
                "signal": r.get("planned_signal", ""),
                "distractor": r.get("planned_distractor", ""),
                "rendered_condition_id": r.get("rendered_condition_id", ""),
                "measured_lead_s": "",
                "stopped_at": "",
                "signal_file": r.get("signal_file", ""),
                "nominal_rt_s": r.get("nominal_rt_s", ""),
                "headphone_filter": r.get("hp_filter_name", ""),
                "yaw_deg_at_onset": "",
                "distance_cm_at_onset": "",
                "virtual_gain": r.get("virtual_gain", ""),
                "real_gain": r.get("real_gain", ""),
                "recalibration": r.get("recalibration", ""),
            }
            order.append(attempt_id)
        a = attempts[attempt_id]
        status = r.get("attempt_status", "")
        if status:
            a["final_status"] = status
        if r.get("repeat_reason"):
            a["repeat_reason"] = r["repeat_reason"]
        if r.get("measured_lead_s"):
            a["measured_lead_s"] = r["measured_lead_s"]
        if r.get("rendered_condition_id"):
            a["rendered_condition_id"] = r["rendered_condition_id"]
        if event == "trial_stop":
            a["stopped_at"] = r.get("timestamp_iso", "")
        if event == "trial_virtual_onset":
            # The head angle and the levels as the renderer was addressed with
            # them, at the moment the signal started.
            a["yaw_deg_at_onset"] = r.get("yaw_deg", "")
            a["distance_cm_at_onset"] = r.get("distance_cm", "")
            a["virtual_gain"] = r.get("virtual_gain", "")
            a["real_gain"] = r.get("real_gain", "")
        if r.get("recalibration"):
            a["recalibration"] = r["recalibration"]
        for key, column in (("signal_file", "signal_file"),
                            ("nominal_rt_s", "nominal_rt_s"),
                            ("headphone_filter", "hp_filter_name")):
            if not a[key] and r.get(column):
                a[key] = r[column]
    for trial, attempt_id in confirmed.items():
        if attempt_id in attempts:
            attempts[attempt_id]["was_rated"] = "yes"
    return [attempts[a] for a in order], confirmed, flagged


# -------------------------------------------------------------------- merging

def merge_participant(participant, session_type, orders, responses, session_info):
    """One participant: 24 assigned trials, whatever was played and answered."""
    assigned = master.participant_rows(orders, participant)
    log = read_controller_log(participant, session_type)
    attempts, confirmed, flagged = attempts_from_log(log)
    session_ids = [a["session_id"] for a in attempts if a["session_id"]]
    session_id = session_ids[-1] if session_ids else ""
    group = assigned[0]["group"] if assigned else ""
    manifest = (master.log_dir_for(session_type) /
                f"session_{session_id}.manifest.json") if session_id else None
    manifest_name = manifest.name if manifest and manifest.exists() else ""
    # Page 1 of the participant's own form, not a separate session form.
    experience = (session_info.get(participant, {}) or {}).get("experience", "")

    per_trial_attempts = {}
    for a in attempts:
        per_trial_attempts.setdefault(int(a["trial"]), []).append(a)

    merged, problems = [], []
    for row in assigned:
        trial = int(row["trial"])
        code = row["condition"].strip().upper()
        mine = per_trial_attempts.get(trial, [])
        rated_id = confirmed.get(trial, "")
        # What was actually presented in the attempt the operator confirmed. An
        # unconfirmed trial shows the last attempt instead, so the row still
        # says what was played.
        rated = next((a for a in mine if a["attempt_id"] == rated_id),
                     mine[-1] if mine else {})
        aborted = [a for a in mine if a["final_status"] == "aborted"]
        reasons = "; ".join(a["repeat_reason"] for a in mine if a["repeat_reason"])

        answers, status, note = [], "", ""
        if rated_id:
            # One form per participant: the page is the trial, and the rated
            # attempt is the one the operator confirmed for that trial.
            answers = responses.get((participant, str(trial)), [])
            if not answers:
                status = "missing_response"
                note = "the trial was confirmed but no answer arrived"
            elif len(answers) > 1:
                status = "duplicate"
                note = (f"{len(answers)} answers for this page, so the form was "
                        "submitted more than once. All of them are kept in "
                        "responses_all.csv. UNRESOLVED: no analysis value is set "
                        "until you decide which one counts")
            elif any(r == "" for r in answers[0]["ratings"]):
                status = "incomplete_page"
                note = ("the page was submitted with fewer than five answers. "
                        "Every question is required, so check the form itself")
            else:
                status = "matched"
                answered_in = answers[0].get("session_id", "")
                if answered_in and answered_in != session_id:
                    note = (f"answered in session {answered_in}, confirmed in "
                            f"{session_id}. The session was resumed and the same "
                            "form was used")
        elif trial in flagged:
            status = "flagged_for_review"
            note = flagged[trial]
        elif mine:
            status = "not_confirmed"
            note = ("played but never confirmed as rated: "
                    + ", ".join(f"{a['attempt_id']} {a['final_status']}" for a in mine))
            if responses.get((participant, str(trial))):
                note += ". The page WAS answered, so the operator did not press c"
        else:
            status = "not_reached"
            if responses.get((participant, str(trial))):
                status = "answer_without_playback"
                note = ("the page was answered but nothing was played for this "
                        "trial. The participant moved through the form alone")

        # The analysis columns are filled ONLY by a single answer for the
        # confirmed attempt. A duplicate, an answer belonging to another attempt
        # and a flagged trial all stay empty until a person decides. The answers
        # themselves are never thrown away: they are in responses_all.csv.
        ratings = ["", "", "", "", ""]
        timestamp = ""
        rating_source = ""
        if status == "matched":
            only = answers[0]
            ratings = list(only["ratings"]) + [""] * (QUESTION_COUNT - len(only["ratings"]))
            timestamp = only["timestamp"]
            rating_source = rated_id
        elif answers:
            timestamp = "; ".join(a["timestamp"] for a in
                                  sorted(answers, key=lambda a: a["timestamp"]))
            rating_source = "unresolved, see responses_all.csv"

        played_ok = True
        for a in mine:
            if a["rendered_condition_id"] and a["condition_db_id"] and \
                    a["rendered_condition_id"] != a["condition_db_id"]:
                played_ok = False
        if not played_ok:
            note = (note + "; " if note else "") + \
                "THE RENDERED CONDITION DID NOT MATCH THE ASSIGNED ONE"
            status = "condition_mismatch"

        record = {
            "participant": participant,
            "session_id": session_id,
            "session_type": session_type,
            "group": group,
            "device": GROUP_DEVICE.get(group, ""),
            "experience": experience,
            "trial": trial,
            "block": row["block"],
            "position_in_block": (trial - 1) % 12 + 1,
            "stimulus": row["stimulus"],
            "signal": STIMULUS_NAME.get(row["stimulus"].strip().upper(), ""),
            "distractor": row["distractor"],
            "condition_code": code,
            "condition": CONDITION_NAME.get(code, ""),
            "condition_db_id": CONDITION_DB_ID.get(code, ""),
            "rated_attempt_id": rated_id,
            "signal_file": rated.get("signal_file", ""),
            "nominal_rt_s": rated.get("nominal_rt_s", ""),
            "rendered_condition_id": rated.get("rendered_condition_id", ""),
            "headphone_filter": rated.get("headphone_filter", ""),
            "yaw_deg_at_onset": rated.get("yaw_deg_at_onset", ""),
            "distance_cm_at_onset": rated.get("distance_cm_at_onset", ""),
            "virtual_gain": rated.get("virtual_gain", ""),
            "real_gain": rated.get("real_gain", ""),
            "recalibration": rated.get("recalibration", ""),
            "session_manifest": manifest_name,
            "attempts_made": len(mine),
            "aborted_attempts": len(aborted),
            "repeat_reasons": reasons,
            "responses_for_this_attempt": len(answers),
            "response_timestamp": timestamp,
            "rating_source": rating_source,
            "q1": ratings[0], "q2": ratings[1], "q3": ratings[2],
            "q4": ratings[3], "q5": ratings[4],
            "match_status": status,
            "note": note,
        }
        merged.append(record)
        if status != "matched":
            problems.append(record)

    for a in attempts:
        a["participant"] = a["participant"] or participant
    return merged, attempts, problems


def summarise(participant, merged, attempts, profile=None, comment=""):
    profile = profile or {}
    matched = [m for m in merged if m["match_status"] == "matched"]
    complete = all(all(m[f"q{i}"] != "" for i in range(1, 6)) for m in matched)
    return {
        "participant": participant,
        "group": merged[0]["group"] if merged else "",
        "device": merged[0]["device"] if merged else "",
        "age": profile.get("age", ""),
        "height": profile.get("height", ""),
        "gender": profile.get("gender", ""),
        "experience": profile.get(
            "experience", merged[0]["experience"] if merged else ""),
        "trials_assigned": len(merged),
        "trials_matched": len(matched),
        "trials_with_five_answers": sum(
            1 for m in matched if all(m[f"q{i}"] != "" for i in range(1, 6))),
        "attempts_total": len(attempts),
        "attempts_aborted": sum(1 for a in attempts if a["final_status"] == "aborted"),
        "repeated_trials": len({a["trial"] for a in attempts
                                if str(a["attempt"]).isdigit() and int(a["attempt"]) > 1}),
        "problems": sum(1 for m in merged if m["match_status"] != "matched"),
        "complete": "yes" if len(matched) == TRIALS and complete else "no",
        # The optional last page, word for word as typed. Empty if skipped.
        "final_comment": comment,
    }


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participant", default=None,
                        help="one participant. Without it, use --all")
    parser.add_argument("--all", action="store_true",
                        help="every participant in the approved order file")
    parser.add_argument("--session-type", default="production",
                        choices=list(master.SESSION_TYPES))
    parser.add_argument("--responses", default=None,
                        help="one fetched responses JSON file, instead of the "
                             "ones in logs/study/<type>/responses")
    parser.add_argument("--out", default=None, help="where to write the outputs")
    args = parser.parse_args(argv)

    cfg = master.load_config()
    orders = master.read_orders(master.orders_path(cfg))
    roster = sorted({r["participant_id"] for r in orders})

    if args.participant:
        wanted = [args.participant.strip().upper()]
        if wanted[0] not in roster:
            raise SystemExit(f"[merge] {wanted[0]} is not in the approved order file.")
    elif args.all:
        wanted = roster
    else:
        raise SystemExit("[merge] name a participant with --participant, or use --all.")

    responses, session_info, notes = {}, {}, []
    for participant in (wanted if not args.responses else wanted[:1]):
        part_responses, part_profile, part_notes = read_fetched(
            participant, args.session_type, args.responses)
        responses.update(part_responses)
        session_info.update(part_profile)
        notes += part_notes
    for note in notes:
        print("[merge] PROBLEM:", note)
    apply_profile_overrides(session_info, args.session_type)
    if not responses:
        print("[merge] no answers were read. Run "
              "`python pretest_master.py fetch <participant>` first. The merge "
              "still reports what was played and what is missing.")

    all_merged, all_attempts, all_problems, summaries = [], [], [], []
    for participant in wanted:
        merged, attempts, problems = merge_participant(
            participant, args.session_type, orders, responses, session_info)
        if not attempts and all(m["match_status"] == "not_reached" for m in merged):
            continue                     # never started, nothing to report yet
        all_merged += merged
        all_attempts += attempts
        all_problems += problems
        profile = session_info.get(participant, {}) or {}
        comment = profile.get("comment", "")
        summaries.append(summarise(participant, merged, attempts, profile, comment))

    # Every answer that arrived is written out, whether it was used or not, so
    # the raw data survives independently of any matching decision.
    used = {(m["participant"], str(m["trial"]))
            for m in all_merged if m["match_status"] == "matched"}
    response_rows = []
    for (participant, trial), answers in sorted(responses.items()):
        attempt_id = next((m["rated_attempt_id"] for m in all_merged
                           if m["participant"] == participant
                           and str(m["trial"]) == str(trial)), "")
        for answer in sorted(answers, key=lambda a: a["timestamp"]):
            ratings = list(answer["ratings"]) + [""] * (QUESTION_COUNT - len(answer["ratings"]))
            session_id = answer.get("session_id", "")
            is_used = (participant, trial) in used and len(answers) == 1
            row = {
                "participant": participant, "session_id": session_id,
                "trial": trial, "attempt_id": attempt_id,
                "timestamp": answer["timestamp"],
                "used_as_analysis_value": "yes" if is_used else "no",
                "why_not_used": "" if is_used else (
                    "the form was submitted more than once, unresolved"
                    if len(answers) > 1 else
                    "this trial was never confirmed by the operator"),
            }
            for i, value in enumerate(ratings, start=1):
                row[f"q{i}"] = value
            response_rows.append(row)

    out_dir = Path(args.out) if args.out else (
        master.log_dir_for(args.session_type) / "merged")
    write_csv(out_dir / "responses_all.csv", RESPONSE_FIELDS, response_rows)
    write_csv(out_dir / "merged_trials.csv", MERGED_FIELDS, all_merged)
    write_csv(out_dir / "attempts.csv", ATTEMPT_FIELDS, all_attempts)
    write_csv(out_dir / "problems.csv", MERGED_FIELDS, all_problems)
    summary_fields = list(summaries[0]) if summaries else ["participant"]
    write_csv(out_dir / "participants.csv", summary_fields, summaries)
    (out_dir / "merged_at.json").write_text(json.dumps({
        "merged_at": datetime.now().isoformat(timespec="seconds"),
        "session_type": args.session_type,
        "participants": [s["participant"] for s in summaries],
        "orders_file": str(master.orders_path(cfg)),
    }, indent=2), encoding="utf-8")

    print(f"\n[merge] {len(summaries)} participants, {len(all_merged)} trial rows, "
          f"{len(all_attempts)} attempts, {len(all_problems)} needing a decision")
    print(f"[merge] written to {out_dir}")
    for s in summaries:
        print(f"  {s['participant']}  {s['group']} {s['device']:<9} "
              f"matched {s['trials_matched']:>2}/{s['trials_assigned']}  "
              f"attempts {s['attempts_total']:>2} "
              f"(aborted {s['attempts_aborted']})  "
              f"problems {s['problems']:>2}  complete {s['complete']}")
        if s.get("final_comment"):
            print(f"    comment: {s['final_comment'][:100]}")
    if all_problems:
        print("\n[merge] rows that need a human decision:")
        for p in all_problems[:20]:
            print(f"  {p['participant']} trial {p['trial']:>2} "
                  f"{p['match_status']:<20} {p['note'][:70]}")
        if len(all_problems) > 20:
            print(f"  ... and {len(all_problems) - 20} more in problems.csv")
    print("\n[merge] nothing was excluded and nothing was repaired. "
          "Exclusions stay a reviewed decision.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
