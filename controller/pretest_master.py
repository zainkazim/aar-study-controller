"""MASTER SCRIPT of the pre-test. One entry point for running one participant.

Written 2026-09-16. It owns the participant's identity and the order of the
session; it renders nothing and decides nothing about the design.

What it coordinates, and who actually does the work:

  approved order        Testdiscussion/orders_2block/orders_P0001-P0036.csv,
                        produced and frozen by Testdiscussion/rand_2block.py.
                        This script only READS it
  participant setup     this script: session type, participant ID, session ID,
                        and the session record written beside the logs
  forms                 the official two-block Google Forms copy
  familiarization       study2.py --session-type practice,
                        two examples, plus one separate practice form
  playback              study2.py, the official two-block study session
  correlation           merge script, once the responses are available
  quality control       QC report and plotting script, refreshed after every
                        completed participant

  Nothing here duplicates those files. If a step's file is missing, the step
  says so and stops rather than doing the work a second way.

How a session runs

  python pretest_master.py run
      asks for the session type and the participant, prints the operator plan,
  opens one separate familiarization form, then opens the participant's
  detailed study form after the two examples. The forms remain separate.

  python pretest_master.py plan P0007          the operator plan, nothing else
  python pretest_master.py roster              who is approved, and who is done
  python pretest_master.py selfcheck           everything that can be checked
                                               without Google, the database or
                                               the lab

The tablet

  With "tablet_page" enabled in study_config.json, a run serves one small page
  from this PC, http://<this PC>:8765/ . The tablet opens it once, on the same
  network, and leaves it open. The participant form and the separate
  familiarization form appear there at their appropriate phases. Nothing is
  typed on the tablet except the answers.

Configuration lives in study_config.json beside this file. Copy the template it
writes on first use and fill in the form links once they exist.
"""

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import time
import socket
import threading
import types
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
# The only active production design is the approved two-block workflow.
ACTIVE_DESIGN = "two_block"
ORDERS_DEFAULT = HERE / "Testdiscussion" / "orders_2block" / "orders_P0001-P0036.csv"
# The approved 36-person file keeps the first 30 participants byte-for-byte
# identical to the frozen order used by the original production sessions.
APPROVED_ORDERS_SHA256 = "07490b919691dc3ab34139c2f19ec6982602334521673d47de28fb04158ba0c6"
APPROVED_PARTICIPANTS = 36
FROZEN_P0030_ORDERS = HERE / "Testdiscussion" / "orders_2block" / "orders_P0001-P0030.csv"
FROZEN_P0030_SHA256 = "3a045eeafa7410d98d825a40daebfeb6364cc387945e3ddcb8cf124dfb2936c5"
DESIGN_PROFILES = {
    "two_block": {
        "controller": HERE / "study2.py",
        "orders": ORDERS_DEFAULT,
        "forms": True,
        "label": "official two-block Forms study",
    },
}
if ACTIVE_DESIGN not in DESIGN_PROFILES:
    raise RuntimeError(f"unknown ACTIVE_DESIGN: {ACTIVE_DESIGN}")
ACTIVE_PROFILE = DESIGN_PROFILES[ACTIVE_DESIGN]
CONTROLLER = ACTIVE_PROFILE["controller"]
CONFIG_PATH = HERE / "study_config.json"

# Practice remains an internal log/controller phase for familiarization, but it
# is not a selectable top-level session. Mock and production both include it
# automatically before the rated trials.
SESSION_TYPES = ("production", "mock", "practice")
RUN_SESSION_TYPES = ("production", "mock")
TRIALS = 24
PRACTICE_EXAMPLES = 2

# Google Forms is queried only after the local playback log is complete.  A
# dropped TLS connection must therefore never make the operator rerun a
# participant.  The Google client has its own limited retry policy, but it
# does not reliably retry every socket-level EOF, so the whole read operation
# gets a bounded retry policy here as well.
FETCH_MAX_ATTEMPTS = 6
FETCH_RETRY_DELAYS_S = (2, 5, 10, 20, 30)

# The controller writes here. Kept in step with study_controller_pretest.py.
STACK_ROOT_MARKERS = ("signals", "generatedDB")

CONFIG_TEMPLATE = {
    "_comment": "Fill this in once the forms exist. Until then only mock and "
                "practice sessions can run, and links are printed, not opened.",
    "database": "",
    "orders": "",
    "python": "",
    "log_root": "",
    "_log_root_comment": "Where the controller writes its study logs, the folder "
                         "that holds logs/study. Leave empty to let both scripts "
                         "find it the same way the controller does. Set it on the "
                         "lab PC if AAR_STACK_ROOT is used for one and not the other.",
    "open_links_in_browser": True,
    "tablet_page": {"enabled": True, "port": 8765},
    "forms": {
        "study_template_form_id": "",
        "practice_form_url": "",
        "mock_folder_id": "",
        "production_folder_id": "",
        "credentials_file": "",
        "token_file": "",
        "session_form_url": "",
        "session_prefill_template": "",
        "trial_prefill_template": "",
        "practice_prefill_template": "",
        "trial_responses_csv_url": "",
        "practice_responses_csv_url": "",
        "session_form_responses_csv_url": "",
    },
}

PLACEHOLDERS = {
    "participant": "PARTICIPANT_ID",
    "session": "SESSION_ID",
    "trial": "TRIAL_NUMBER",
    "example": "EXAMPLE_NUMBER",
    "attempt": "ATTEMPT_ID",
    "session_type": "production",
}


# ------------------------------------------------------------------- plumbing

def load_config():
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(CONFIG_TEMPLATE, indent=2), encoding="utf-8")
        print(f"[master] wrote a configuration template to {CONFIG_PATH.name}. "
              "Fill in the form links before a production session.")
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for key, value in CONFIG_TEMPLATE.items():
        cfg.setdefault(key, value)
    for key, value in CONFIG_TEMPLATE["forms"].items():
        cfg["forms"].setdefault(key, value)
    for key, value in CONFIG_TEMPLATE["tablet_page"].items():
        cfg["tablet_page"].setdefault(key, value)
    global LOG_ROOT_OVERRIDE
    configured_root = (cfg.get("log_root") or "").strip()
    LOG_ROOT_OVERRIDE = Path(configured_root) if configured_root else None
    return cfg


def resolve_stack_root(start=HERE):
    forced = os.environ.get("AAR_STACK_ROOT")
    if forced:
        return Path(forced).resolve()
    for candidate in [start] + list(start.parents):
        if all((candidate / m).is_dir() for m in STACK_ROOT_MARKERS):
            return candidate
    return start.parent


LOG_ROOT_OVERRIDE = None       # set from the configuration at startup


def log_dir_for(session_type):
    """Where the controller's logs are. The same rule the controller uses.

    Both scripts must agree on this or the master would watch an empty folder,
    so the configuration can state it outright instead of leaving it to be
    inferred from the folder layout.
    """
    root = LOG_ROOT_OVERRIDE or resolve_stack_root()
    return Path(root) / "logs" / "study" / session_type


def orders_path(cfg):
    profile_order = ACTIVE_PROFILE["orders"]
    if profile_order is not None:
        if not profile_order.exists():
            raise SystemExit(f"[master] the {ACTIVE_DESIGN} order file is missing: {profile_order}")
        return profile_order
    configured = (cfg.get("orders") or "").strip()
    if configured:
        p = Path(configured)
        if not p.exists():
            raise SystemExit(f"[master] the configured order file is missing: {p}")
        return p
    if not ORDERS_DEFAULT.exists():
        raise SystemExit(f"[master] the approved order file is missing: {ORDERS_DEFAULT}")
    return ORDERS_DEFAULT


def read_orders(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    needed = {"participant_id", "group", "trial", "block", "stimulus",
              "distractor", "condition"}
    missing = needed.difference(rows[0] if rows else {})
    if missing:
        raise SystemExit(f"[master] {path} is missing columns {sorted(missing)}. "
                         "This is not the approved order file.")
    return rows


def participant_rows(rows, participant):
    mine = [r for r in rows if r["participant_id"].strip().upper() == participant]
    mine.sort(key=lambda r: int(r["trial"]))
    return mine


def confirmed_trials(participant, session_type, session_id=None):
    """Trials with a confirmed rated attempt, from the controller's own log."""
    log = log_dir_for(session_type) / f"study_{participant}.csv"
    if not log.exists():
        return {}
    out = {}
    try:
        with log.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("event") == "trial_rated_confirmed":
                    if session_id and r.get("session_id") != session_id:
                        continue
                    out[int(r["trial"])] = r.get("rated_attempt_id", "")
    except BaseException as exc:
        print(f"[master] could not read {log.name}: {exc}")
    return out


# ---------------------------------------------------------------------- forms

def fill_prefill(template, participant, session_id, session_type,
                 trial=None, example=None, attempt_id=""):
    """Put this trial's identity into the prefilled link.

    The participant types none of this. A link is only built for a playback that
    actually happened, so the attempt id in the answer is the attempt the
    operator is about to confirm.
    """
    if not template:
        return ""
    url = template
    pairs = [
        (PLACEHOLDERS["participant"], participant),
        (PLACEHOLDERS["session"], session_id),
        (PLACEHOLDERS["attempt"], attempt_id),
    ]
    if trial is not None:
        pairs.append((PLACEHOLDERS["trial"], str(trial)))
    if example is not None:
        pairs.append((PLACEHOLDERS["example"], str(example)))
    for placeholder, value in pairs:
        url = url.replace(quote(placeholder), quote(str(value)))
        url = url.replace(placeholder, quote(str(value)))
    # The template is built in the production phase, so the session type in it
    # has to be corrected for a mock or practice session.
    if session_type != PLACEHOLDERS["session_type"]:
        url = url.replace(f"={PLACEHOLDERS['session_type']}", f"={session_type}")
    return url


# ------------------------------------------------- one form per participant

# The template form is built once by Testdiscussion/create_study_form_DRAFT.gs.
# At the start of a session this script copies it into the mock or production
# folder, publishes the copy, and writes the participant, session and study day
# into it.
# The participant types no identity at all: the copy already carries it, printed
# and not editable.

GOOGLE_SCOPES = [
    # The study template is created separately by Apps Script. drive.file can
    # only see files created or opened by this OAuth client, so Drive reports
    # that template as not found when the master tries to copy it.
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/forms.body",
    "https://www.googleapis.com/auth/forms.responses.readonly",
]

TEMPLATE_FIELDS = {
    "participant": "{PARTICIPANT_ID}",
    "session": "{SESSION_ID}",
    "date": "{DATE}",
}

_GOOGLE = {}


def google_services(cfg):
    """Drive and Forms, signed in once as the study Google account.

    The first call opens a browser and asks for consent; the token is then kept
    beside this script, so a session never waits for a login.
    """
    if _GOOGLE:
        return _GOOGLE["drive"], _GOOGLE["forms"]
    try:
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError:
        raise SystemExit(
            "[master] the Google libraries are not installed. Run once:\n"
            "  pip install google-api-python-client google-auth-oauthlib")

    forms_cfg = cfg.get("forms", {})
    creds_file = Path((forms_cfg.get("credentials_file") or "").strip()
                      or HERE / "credentials.json")
    token_file = Path((forms_cfg.get("token_file") or "").strip()
                      or HERE / "token.json")
    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), GOOGLE_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not creds_file.exists():
                raise SystemExit(
                    f"[master] {creds_file.name} is missing. Download the OAuth "
                    "client (Desktop app) from the Google Cloud project that has "
                    "the Drive and Forms APIs enabled, and put it beside this script.")
            creds = InstalledAppFlow.from_client_secrets_file(
                str(creds_file), GOOGLE_SCOPES).run_local_server(port=0)
        token_file.write_text(creds.to_json(), encoding="utf-8")
    _GOOGLE["drive"] = build("drive", "v3", credentials=creds, cache_discovery=False)
    _GOOGLE["forms"] = build("forms", "v1", credentials=creds, cache_discovery=False)
    return _GOOGLE["drive"], _GOOGLE["forms"]


def _fill(text, values):
    for key, placeholder in TEMPLATE_FIELDS.items():
        text = text.replace(placeholder, values[key])
    return text


def make_participant_form(cfg, participant, session_id, session_type, day=None):
    """Copy the template and write this participant's identity into the copy.

    Returns (form_id, responder_url). Nothing else in the copy is touched, so
    every participant answers exactly the same 24 pages in the same order.
    """
    forms_cfg = cfg.get("forms", {})
    template_id = (forms_cfg.get("study_template_form_id") or "").strip()
    if not template_id:
        raise SystemExit("[master] study_config.json has no study_template_form_id. "
                         "Run createStudyForms in Apps Script first.")
    folder_key = "production_folder_id" if session_type == "production" else "mock_folder_id"
    folder_id = (forms_cfg.get(folder_key) or "").strip()
    if not folder_id:
        raise SystemExit(f"[master] study_config.json has no {folder_key}.")

    values = {
        "participant": participant,
        "session": session_id,
        "date": day or datetime.now().strftime("%Y-%m-%d"),
    }
    drive, forms_api = google_services(cfg)
    name = f"{participant} | {values['date']} | {session_type}"
    copy = drive.files().copy(fileId=template_id,
                              body={"name": name, "parents": [folder_id]},
                              supportsAllDrives=True).execute()
    form_id = copy["id"]

    form = forms_api.forms().get(formId=form_id).execute()
    info = form.get("info", {})
    requests = [{
        "updateFormInfo": {
            "info": {
                "title": _fill(info.get("title", ""), values),
                "description": _fill(info.get("description", ""), values),
            },
            "updateMask": "title,description",
        }
    }]
    for index, item in enumerate(form.get("items", [])):
        title = item.get("title", "")
        description = item.get("description", "")
        filled_title = _fill(title, values)
        filled_description = _fill(description, values)
        if filled_title == title and filled_description == description:
            continue
        # Keep the item's concrete type (pageBreakItem, questionItem, etc.).
        # Sending only itemId/title/description makes the Forms API interpret
        # the update as an attempt to change a page break into another type.
        updated_item = dict(item)
        updated_item["title"] = filled_title
        updated_item["description"] = filled_description
        requests.append({
            "updateItem": {
                "item": updated_item,
                "location": {"index": index},
                "updateMask": "title,description",
            }
        })
    forms_api.forms().batchUpdate(formId=form_id, body={"requests": requests}).execute()

    # New Google Forms created/copied through the API are unpublished until
    # explicitly enabled. Do this before exposing the responder URI to the
    # tablet; otherwise the participant sees "Form not published".
    forms_api.forms().setPublishSettings(
        formId=form_id,
        body={
            "publishSettings": {
                "publishState": {
                    "isPublished": True,
                    "isAcceptingResponses": True,
                }
            }
        },
    ).execute()

    form = forms_api.forms().get(formId=form_id).execute()
    return form_id, form.get("responderUri", "")


def session_records(session_type, participant=None):
    """Every session record written by this script, newest first."""
    folder = log_dir_for(session_type) / "sessions"
    if not folder.exists():
        return []
    records = []
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[master] {path.name} is not readable, skipped")
            continue
        if participant and record.get("participant") != participant:
            continue
        record["_path"] = str(path)
        records.append(record)
    records.sort(key=lambda r: r.get("started", ""), reverse=True)
    return records


def responses_dir(session_type):
    return log_dir_for(session_type) / "responses"


def fetch_participant(cfg, participant, session_type):
    """Save the raw form structure and responses of this participant.

    One form per participant, so exactly one response is expected. Nothing is
    reshaped and nothing is judged here: the raw JSON is written as it came back
    and the merge script does the correlation. Zero or more than one response is
    reported and left for a human.
    """
    records = [r for r in session_records(session_type, participant) if r.get("form_id")]
    if not records:
        raise SystemExit(f"[master] no session of {participant} ({session_type}) "
                         "carries a form id. Was the form made by this script?")
    _, forms_api = google_services(cfg)
    out_dir = responses_dir(session_type)
    out_dir.mkdir(parents=True, exist_ok=True)

    problems = []
    for record in records:
        form_id = record["form_id"]
        session_id = record.get("session_id", "unknown")
        structure = forms_api.forms().get(formId=form_id).execute()
        answers = []
        request = forms_api.forms().responses().list(formId=form_id)
        while request is not None:
            page = request.execute()
            answers.extend(page.get("responses", []))
            request = forms_api.forms().responses().list_next(request, page)
        payload = {
            "participant": participant,
            "session_id": session_id,
            "session_type": session_type,
            "form_id": form_id,
            "fetched": datetime.now().isoformat(timespec="seconds"),
            "form": structure,
            "responses": answers,
        }
        path = out_dir / f"{participant}_{session_id}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[fetch] {participant} | {session_id} | {len(answers)} response(s) "
              f"-> {path.name}")
        if len(answers) != 1:
            problems.append(f"{session_id}: {len(answers)} responses, one expected")
    for problem in problems:
        print("[fetch] PROBLEM:", problem)
    return 1 if problems else 0


def fetch_participant_with_retry(cfg, participant, session_type):
    """Fetch a participant's Form without letting a transient API error abort.

    The playback/session records are already durable when this runs.  A
    failure here is therefore recoverable and must be reported as a fetch
    problem, never as a reason to repeat the participant.
    """
    last_exc = None
    for attempt in range(1, FETCH_MAX_ATTEMPTS + 1):
        try:
            return fetch_participant(cfg, participant, session_type)
        except Exception as exc:  # network/TLS/API errors are recoverable here
            last_exc = exc
            if attempt >= FETCH_MAX_ATTEMPTS:
                break
            delay = FETCH_RETRY_DELAYS_S[attempt - 1]
            print(f"[fetch] Google read failed on attempt {attempt}/"
                  f"{FETCH_MAX_ATTEMPTS}: {type(exc).__name__}: {exc}")
            print(f"[fetch] keeping the completed local session; retrying in {delay}s")
            time.sleep(delay)
    print(f"[fetch] Google read failed after {FETCH_MAX_ATTEMPTS} attempts: "
          f"{type(last_exc).__name__}: {last_exc}")
    print(f"[fetch] nothing was rerun; retry later with: "
          f"python pretest_master.py fetch {participant} "
          f"--session-type {session_type}")
    return 2


# ----------------------------------------------------------------- the tablet

TABLET_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening study</title>
<style>
  html, body { margin: 0; height: 100%; background: #f4f4f2; color: #1d1d1b;
               font-family: system-ui, sans-serif; }
  header { padding: 10px 16px; font-size: 18px; display: flex;
           justify-content: space-between; align-items: center; gap: 12px; }
  nav { display: flex; gap: 6px; }
  button { font: inherit; font-size: 14px; padding: 5px 9px; }
  #wait { padding: 60px 16px; text-align: center; font-size: 24px; }
  iframe { border: 0; width: 100%; height: calc(100% - 50px); display: none;
           background: #fff; }
  a { color: #1d1d1b; font-size: 14px; }
</style></head><body>
<header><span id="title">Listening study</span><nav>
<button id="studyTab" style="display:none">study form</button>
<button id="practiceTab" style="display:none">familiarization form</button>
<a id="newtab" href="#" target="_blank" style="display:none">open in a new tab</a>
</nav></header>
<div id="wait">Please wait. The form appears here by itself.</div>
<iframe id="studyForm" title="participant study form"></iframe>
<iframe id="practiceForm" title="familiarization form"></iframe>
<script>
let seq = -1;
let state = {study_url:"", practice_url:"", active:"wait"};
function show(which) {
  const study = document.getElementById("studyForm"), practice = document.getElementById("practiceForm");
  if (which === "wait") {
    study.style.display = "none"; practice.style.display = "none";
    document.getElementById("wait").style.display = "block";
    return;
  }
  study.style.display = which === "study" ? "block" : "none";
  practice.style.display = which === "practice" ? "block" : "none";
  const url = which === "practice" ? state.practice_url : state.study_url;
  const frame = which === "practice" ? practice : study;
  if (url && frame.dataset.url !== url) {
    frame.src = url + (url.includes("?") ? "&" : "?") + "embedded=true";
    frame.dataset.url = url;
  }
  document.getElementById("wait").style.display = url ? "none" : "block";
}
document.getElementById("studyTab").onclick = () => show("study");
document.getElementById("practiceTab").onclick = () => show("practice");
async function poll() {
  try {
    const r = await fetch("state?" + Date.now(), {cache: "no-store"});
    const s = await r.json();
    if (s.seq !== seq) {
      seq = s.seq;
      document.getElementById("title").textContent = s.title || "Listening study";
      state = s;
      const studyTab = document.getElementById("studyTab"), practiceTab = document.getElementById("practiceTab"),
            a = document.getElementById("newtab"), active = s.active || "wait";
      studyTab.style.display = s.study_url ? "inline" : "none";
      practiceTab.style.display = s.practice_url ? "inline" : "none";
      const activeUrl = active === "practice" ? s.practice_url : s.study_url;
      if (activeUrl) { a.href = activeUrl; a.style.display = "inline"; }
      else { a.style.display = "none"; }
      show(active);
      document.getElementById("wait").textContent = s.message || "Please wait. The form appears here by itself.";
    }
  } catch (e) { }
  setTimeout(poll, 1500);
}
poll();
</script></body></html>
"""


class TabletPage:
    """The page the tablet keeps open. It shows whatever link was pushed last.

    Only the link and a short title leave this PC: never the condition, the
    block or anything else from the operator plan.
    """

    def __init__(self, port):
        self.lock = threading.Lock()
        self.state = {"seq": 0, "title": "Listening study", "study_url": "",
                      "practice_url": "", "active": "wait",
                      "message": "Please wait. The form appears here by itself."}
        page = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/state"):
                    with page.lock:
                        body = json.dumps(page.state).encode("utf-8")
                    kind = "application/json"
                elif self.path in ("/", "/index.html"):
                    body = TABLET_PAGE.encode("utf-8")
                    kind = "text/html; charset=utf-8"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass                                    # keep the operator console clean

        self.server = ThreadingHTTPServer(("0.0.0.0", int(port)), Handler)
        self.port = int(port)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def push(self, title, url="", message=""):
        with self.lock:
            state = dict(self.state)
            state.update({"seq": self.state["seq"] + 1, "title": title,
                          "message": message})
            if url:
                if "familiarization" in title.lower():
                    state["practice_url"] = url
                    state["active"] = "practice"
                else:
                    state["study_url"] = url
                    state["active"] = "study"
            self.state = state

    def addresses(self):
        found = set()
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                found.add(info[4][0])
        except OSError:
            pass
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.connect(("8.8.8.8", 80))                # no packet is sent
            found.add(probe.getsockname()[0])
            probe.close()
        except OSError:
            pass
        return sorted(a for a in found if not a.startswith("127."))


TABLET = None                    # the running TabletPage, when enabled


def start_tablet_page(cfg):
    global TABLET
    settings = cfg.get("tablet_page") or {}
    if TABLET is not None or not settings.get("enabled", False):
        return TABLET
    try:
        TABLET = TabletPage(settings.get("port", 8765))
    except OSError as exc:
        print(f"[master] tablet relay unavailable ({exc}); use the Google Form URL/QR instead")
        return None
    practice_url = (cfg.get("forms") or {}).get("practice_form_url", "")
    print("\nTABLET: use the Google Form URL or QR code; relay addresses are optional")
    if practice_url:
        print("  familiarization form (shared):")
        print(f"    {practice_url}")
    print("  main study form: generated and displayed after familiarization")
    print()
    return TABLET


def tablet_wait(message):
    if TABLET is not None:
        TABLET.push("Listening study", "", message)


def write_form_qr(url, record_dir, session_id, what):
    """Save a local QR image for the tablet fallback, when qrcode is available."""
    try:
        import qrcode
    except ImportError:
        print("[form] QR unavailable (install qrcode in the configured project environment)")
        return None
    label = "familiarization" if "familiarization" in what else "study"
    path = Path(record_dir) / f"{session_id}_{label}_form_qr.png"
    image = qrcode.make(url)
    image.save(path)
    print(f"[form] QR image (scan with tablet camera):\n  {path}")
    try:
        webbrowser.open(path.resolve().as_uri(), new=2)
        print("[form] QR image opened automatically on this PC")
    except BaseException as exc:
        print(f"[form] QR auto-open failed ({exc}); open the PNG path above")
    return path


def open_link(url, cfg, what, record_dir=None, session_id="session"):
    if not url:
        print(f"[master] NO LINK for {what} in study_config.json")
        return False
    if TABLET is not None:
        # The title the participant sees names the trial and nothing else.
        TABLET.push(what.split(",")[0].capitalize(), url)
        print(f"[form] {what} -> tablet")
        print("[form] direct Google Form URL (copy into the tablet browser if the relay is blocked):")
        print(f"  {url}")
        if record_dir is not None:
            write_form_qr(url, record_dir, session_id, what)
        return True
    if cfg.get("open_links_in_browser", True):
        try:
            webbrowser.open(url, new=2)
            print(f"[form] {what} -> browser")
            print("[form] direct Google Form URL (also usable on the tablet):")
            print(f"  {url}")
            if record_dir is not None:
                write_form_qr(url, record_dir, session_id, what)
            return True
        except BaseException as exc:
            print(f"[form] browser failed ({exc})")
    print(f"[form] {what} direct URL (copy into the tablet browser):\n  {url}")
    if record_dir is not None:
        write_form_qr(url, record_dir, session_id, what)
    return False


def receipt_seen(cfg, key, attempt_id):
    """Has this attempt's answer arrived in the response sheet yet?

    Returns True, False, or None when no responses link is configured, which is
    the case until the forms exist. None means 'cannot tell', never 'yes'.
    """
    url = (cfg["forms"].get(key) or "").strip()
    if not url or not attempt_id:
        return None
    try:
        with urlopen(url, timeout=20) as response:
            text = response.read().decode("utf-8", errors="ignore")
    except BaseException as exc:
        print(f"[form] response sheet unreadable: {exc}")
        return None
    return attempt_id in text


def wait_for_receipt(cfg, key, attempt_id, tries=40, pause=3.0):
    """Wait until the answer for this attempt is in the sheet.

    A duplicate is visible here too: the same attempt id appearing more than
    once is reported, not silently accepted.
    """
    state = receipt_seen(cfg, key, attempt_id)
    if state is None:
        print("[form] cannot check answers. Watch the tablet")
        return None
    print(f"[form] waiting for answer ({int(tries * pause)} s max)")
    for _ in range(tries):
        if state:
            print(f"[form] ANSWER IN ({attempt_id})")
            return True
        time.sleep(pause)
        state = receipt_seen(cfg, key, attempt_id)
    print(f"[form] NO ANSWER yet ({attempt_id}). Check tablet")
    return False


# ------------------------------------------------------------------- the plan

# ------------------------------------------- resolved configuration check

# One read-only view of what this session will actually run. It exists because
# the values that decide a session live in four different places (the
# controller, study_config.json, the order file and the database sidecar), and
# an operator cannot see any of them from the terminal before pressing y.
#
# IT CHANGES NOTHING. It starts no audio, renders nothing, and never feeds a
# value back into the run. Every number below is READ from the same source the
# controller itself uses, never copied into this file, so it cannot drift out
# of step with study2.py.

_CONTROLLER_MODULE = {}


def controller_module():
    """study2.py loaded as a module, for reading its constants only.

    Same mechanism as checks/mock_session_check.py. Import is side effect free
    in the controller: it parses arguments and opens devices only under
    __main__. Returns None if it cannot be loaded, because a missing diagnostic
    must never stop a session.
    """
    if "mod" not in _CONTROLLER_MODULE:
        try:
            spec = importlib.util.spec_from_file_location("study_ctrl_readonly", CONTROLLER)
            mod = importlib.util.module_from_spec(spec)
            # The controller prints its own status lines. They belong to a real
            # session, not to this read-only probe, so they are swallowed here.
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(mod)
            _CONTROLLER_MODULE["mod"] = mod
        except BaseException as exc:
            _CONTROLLER_MODULE["mod"] = None
            _CONTROLLER_MODULE["error"] = "%s: %s" % (type(exc).__name__, exc)
    return _CONTROLLER_MODULE["mod"]


def gain_db(linear):
    """Digital gain in dB, 20*log10(linear). NOT dBFS and NOT an SPL value.

    These are gain coefficients applied to the signal, so 1.0 is unity, 0.5 is
    -6.02 dB, and every further -6 dB halves the amplitude. Calling 0.300
    "-6 dBFS" would claim a measured signal peak, which this is not.
    """
    return 20.0 * math.log10(linear) if linear > 0 else float("-inf")


def resolved_configuration(cfg, participant, session_type, session_id, rows):
    """What this session resolves to, gathered from the real runtime sources."""
    orders = orders_path(cfg)
    database = (cfg.get("database") or "").strip()
    group = rows[0]["group"] if rows else ""
    res = {
        "participant": participant,
        "session_id": session_id,
        "session_type": session_type,
        "design": ACTIVE_DESIGN,
        "design_label": ACTIVE_PROFILE["label"],
        "controller": CONTROLLER.name,
        "trials": len(rows),
        "blocks": sorted({r["block"] for r in rows}) if rows else [],
        "group": group,
        "orders_file": str(orders),
        "orders_sha256": hashlib.sha256(orders.read_bytes()).hexdigest(),
        "database": database,
    }
    if database:
        db = Path(database)
        res["database_exists"] = db.exists()
        res["database_bytes"] = db.stat().st_size if db.exists() else 0

    mod = controller_module()
    if mod is None:
        res["controller_read_error"] = _CONTROLLER_MODULE.get("error", "unknown")
        return res

    res["device"] = mod.STUDY_GROUP_DEVICE.get(group, "")
    res["trials_per_block"] = mod.TRIALS_PER_STUDY_BLOCK
    res["trial_lead_s"] = mod.TRIAL_LEAD_S
    res["distractor_source"] = mod.STUDY_DISTRACTOR_SOURCE

    # The HpEQ slot the controller will pick, resolved the way the controller
    # resolves it: its own sidecar loader and its own matching rule, against
    # the database this session is configured with. Setting FILTER_MAT here is
    # exactly what --database does inside the controller, and it applies to
    # this read-only copy of the module only, never to the session subprocess.
    if database:
        try:
            mod.FILTER_MAT = Path(database).resolve()
            with contextlib.redirect_stdout(io.StringIO()):
                hp_map = mod.load_hp_map()
                slot = mod.StudyRunner._resolve_hp(
                    types.SimpleNamespace(device=res["device"]), hp_map)
            res["hpeq_slot"] = slot
            res["hpeq_name"] = hp_map[slot]
            res["hpeq_source"] = Path(database).stem + "_hpmap.json"
        except BaseException as exc:
            res["hpeq_error"] = "%s: %s" % (type(exc).__name__, exc)

    # The group's own start gain, from the controller's own helper when it has
    # one (study2.py); a controller without it uses one VIRTUAL_GAIN for all.
    per_device = getattr(mod, "study_virtual_gain", None)
    virtual = per_device(res["device"]) if per_device else mod.VIRTUAL_GAIN
    real = mod.compute_real_gain(
        virtual, mod.REAL_GAIN_TRIM,
        getattr(mod, "LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN", mod.VIRTUAL_GAIN),
    )   # common HWD-independent loudspeaker baseline
    res.update({
        "virtual_gain_reference": mod.VIRTUAL_GAIN,
        "virtual_vs_reference_db": gain_db(virtual) - gain_db(mod.VIRTUAL_GAIN),
        "virtual_gain": virtual,
        "virtual_gain_db": gain_db(virtual),
        "real_gain": real,
        "real_gain_db": gain_db(real),
        "real_vs_virtual_db": gain_db(real) - gain_db(virtual),
        "loudspeaker_reference_virtual_gain": getattr(
            mod, "LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN", mod.VIRTUAL_GAIN),
        "loudspeaker_reference_virtual_gain_db": gain_db(getattr(
            mod, "LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN", mod.VIRTUAL_GAIN)),
        "loudspeaker_drum_gain_ratio": mod.LOUDSPEAKER_DRUM_GAIN_RATIO,
        "loudspeaker_drum_gain_ratio_db": gain_db(mod.LOUDSPEAKER_DRUM_GAIN_RATIO),
        "real_gain_trim": mod.REAL_GAIN_TRIM,
        "real_trim_db": mod.REAL_TRIM_DB,
        "signal_gain_db": dict(getattr(mod, "SIGNAL_GAIN_DB", {})),
    })
    return res


def print_resolved_configuration(res):
    """The compact operator view of resolved_configuration()."""
    line = "=" * 86
    print("\n" + line)
    print("RESOLVED STUDY CONFIGURATION   read from the controller, the config, "
          "the orders and the database")
    print(line)
    print("  session     {}  |  {}  |  {}, {}".format(
        res["session_id"], res["session_type"], res["design"], res["design_label"]))
    blocks = "+".join(res["blocks"]) if res["blocks"] else "?"
    per = res.get("trials_per_block")
    shape = "{} trials, blocks {}".format(res["trials"], blocks)
    if per:
        shape += ", {} per block".format(per)
    if res.get("distractor_source"):
        shape += "  |  block 2 distractor: {}".format(res["distractor_source"])
    print("  design      " + shape)
    print("  participant {}  |  group {}{}".format(
        res["participant"], res["group"],
        " -> " + res["device"] if res.get("device") else ""))
    if "hpeq_slot" in res:
        print("  HpEQ        slot {}  {!r}   (by name from {})".format(
            res["hpeq_slot"], res["hpeq_name"], res["hpeq_source"]))
    elif "hpeq_error" in res:
        print("  HpEQ        NOT RESOLVED: " + res["hpeq_error"])
    else:
        print("  HpEQ        not resolvable without a configured database")
    if res.get("database"):
        state = ("{} bytes".format(res.get("database_bytes", 0))
                 if res.get("database_exists") else "MISSING ON THIS PC")
        print("  database    {}  ({})".format(res["database"], state))
    else:
        print("  database    none configured (mock only; production refuses to start)")
    print("  orders      " + res["orders_file"])
    print("              sha256 " + res["orders_sha256"][:8])
    if "virtual_gain" in res:
        print("  levels      virtual {:.3f} linear ({:+.2f} dB) | real {:.3f} linear ({:+.2f} dB)"
              " | real-vs-virtual {:+.2f} dB | trim {:+.2f} dB".format(
                  res["virtual_gain"], res["virtual_gain_db"],
                  res["real_gain"], res["real_gain_db"],
                  res["real_vs_virtual_db"], res["real_trim_db"]))
        print("              virtual = reference {:.3f} linear, {:+.2f} dB for this headphone"
              " (broadband, both ears)".format(
                  res["virtual_gain_reference"], res["virtual_vs_reference_db"]))
        print("              real = fixed reference {:.3f} linear ({:+.2f} dB) x match ratio {:.4f} linear ({:+.2f} dB) + trim {:+.2f} linear,"
              " then x 10^({:+.1f} dB/20)".format(
                  res["loudspeaker_reference_virtual_gain"],
                  res["loudspeaker_reference_virtual_gain_db"],
                  res["loudspeaker_drum_gain_ratio"],
                  res["loudspeaker_drum_gain_ratio_db"],
                  res["real_gain_trim"], res["real_trim_db"]))
        if res.get("signal_gain_db"):
            print("              signal gains, same for both headphones: " + ", ".join(
                "{} {:+.2f} dB".format(k, v) for k, v in res["signal_gain_db"].items()))
            print("              sent to BinSim for this headphone:")
            for k, v in res["signal_gain_db"].items():
                lin = min(1.0, res["virtual_gain"] * 10 ** (v / 20.0))
                print("                {:18s} {:.3f} linear ({:+.2f} dB)".format(k, lin, gain_db(lin)))
            print("                {:18s} {:.3f} linear ({:+.2f} dB)   loudspeaker".format(
                "drums", res["real_gain"], res["real_gain_db"]))
        print("              dB gain = 20*log10(linear): a DIGITAL gain relationship.")
        print("              Not dBFS, and not an SPL difference at the ears."
              " Only an at-ear measurement gives that.")
    if "controller_read_error" in res:
        print("  levels      NOT READ from {}: {}".format(
            res["controller"], res["controller_read_error"]))
    print(line + "\n")


def print_plan(participant, rows, session_type, confirmed):
    names = {"C1": "measured", "C2": "RT_0.4", "C3": "RT_0.6",
             "C4": "RT_1.4", "C5": "RT_1.8", "C6": "direct"}   # STUDY_v2 set
    signals = {"S1": "speech", "S2": "sax"}
    group = rows[0]["group"]
    device = {"G1": "mushroom", "G2": "dt770"}[group]
    print("\n" + "=" * 86)
    print(f"SESSION PLAN   {participant}   |   {session_type}   |   "
          f"group {group} -> {device}   |   {len(rows)} trials")
    print("=" * 86)
    print("  OPERATOR SCREEN. Do not show it to the participant.")
    print(f"{'trial':>6} {'blk':>4} {'signal':<8} {'distractor':<11} "
          f"{'code':<5} {'condition':<9} state")
    print("-" * 86)
    last_block = None
    for r in rows:
        trial = int(r["trial"])
        if last_block is not None and r["block"] != last_block:
            print("-" * 86)
            if r["block"] == "2":
                print("  BREAK, about 3 min, then the drum part.")
                print("-" * 86)
        last_block = r["block"]
        state = "confirmed" if trial in confirmed else ""
        mark = ">>" if trial == (max(confirmed) + 1 if confirmed else 1) else "  "
        print(f"{mark}{trial:>4} {r['block']:>4} {signals[r['stimulus']]:<8} "
              f"{r['distractor']:<11} {r['condition']:<5} "
              f"{names[r['condition']]:<9} {state}")
    print("=" * 86 + "\n")


# ------------------------------------------------------------ running a session

def next_free_participant(roster, session_type):
    for pid in roster:
        if len(confirmed_trials(pid, session_type)) < TRIALS:
            return pid
    return roster[0]


def choose(prompt, options):
    for i, o in enumerate(options, start=1):
        print(f"   {i}. {o}")
    while True:
        raw = input(f"{prompt} [1 to {len(options)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print("   not a valid choice")


def launch_controller(cfg, participant, session_type, extra=None):
    """Start the study controller. It owns the audio; this script never does."""
    python = (cfg.get("python") or "").strip() or sys.executable
    command = [python, str(CONTROLLER),
               "--participant", participant,
               "--session-type", session_type,
               "--orders", str(orders_path(cfg))]
    database = (cfg.get("database") or "").strip()
    if database:
        command += ["--database", database]
    elif session_type == "production":
        raise SystemExit(
            "[master] a production session needs the official study database. "
            "Put its path in study_config.json under \"database\"."
        )
    command += list(extra or [])
    env = dict(os.environ)
    # The operator has completed before_the_participant(), including the
    # explicit Do-not-disturb / Windows-alert-silence confirmation.
    env["AAR_QUIET_CONFIRMED"] = "1"
    if LOG_ROOT_OVERRIDE is not None:
        # Both sides must write and watch the same folder, so the controller is
        # told outright rather than inferring it from where it happens to sit.
        env["AAR_STACK_ROOT"] = str(LOG_ROOT_OVERRIDE)
    print(f"[master] controller starting ({session_type})")
    return subprocess.Popen(command, env=env)


def follow_logs(pairs, stop_when, poll=0.5):
    """Follow the controller's trial logs as they are written.

    pairs is a list of (log path, handler). Familiarization and study write to
    different folders, and one controller writes both. Rows already in a file
    when following starts are passed too; the handlers skip other sessions.
    """
    seen = {path: 0 for path, _ in pairs}
    while True:
        for path, on_event in pairs:
            if path.exists():
                with path.open(newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                for row in rows[seen[path]:]:
                    on_event(row)
                seen[path] = len(rows)
        if stop_when():
            return
        time.sleep(poll)


def windows_notifications_state():
    """Read the Windows toast-notification setting without changing it.

    This is only a prompt for the operator. It is not proof that every Windows
    alert sound is disabled, so the operator must still confirm silence.
    """
    try:
        import winreg
    except ImportError:
        return None, "not a Windows PC"
    findings = []
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\PushNotifications")
        toasts = winreg.QueryValueEx(key, "ToastEnabled")[0]
        findings.append(("toasts", int(toasts)))
    except OSError:
        findings.append(("toasts", None))
    quiet = all(v == 0 for name, v in findings if name == "toasts" and v is not None)
    return quiet, ", ".join(f"{name} {value}" for name, value in findings)


def before_the_participant(cfg, participant, session_type, group):
    """The two things that ruin a session and are invisible in the data.

    A Windows sound during a trial is an unrepeatable event the analysis cannot
    see, and the wrong headphone on the head makes every rating of that session
    wrong while the log still says what was assigned. Both are confirmed by the
    operator here and the confirmation is written into the session record.
    """
    device = {"G1": "Mushroom (open)", "G2": "DT770 (closed)"}.get(group, group)
    quiet, detail = windows_notifications_state()
    print("\nBEFORE THE PARTICIPANT")
    if quiet is True:
        print(f"  CHECK: notifications appear OFF ({detail}). In Control Panel > Sound > Sounds, select Sound Scheme: No Sounds; keep study volume UNMUTED.")
    elif quiet is False:
        print(f"  ACTION: notifications are ON ({detail}). Turn them off, select Sound Scheme: No Sounds in Control Panel > Sound > Sounds, and keep study volume UNMUTED.")
    else:
        print(f"  CHECK: notification state unknown ({detail}). Select Sound Scheme: No Sounds in Control Panel > Sound > Sounds, and keep study volume UNMUTED.")
    input("  Press Enter only after checking this; otherwise close the run: ")
    print(f"\n  {participant} is group {group}. Fit the {device}.")
    typed = ""
    while typed not in ("g1", "g2"):
        typed = input("  Which headphone is physically on the head? [G1/G2] ").strip().lower()
    fitted = typed.upper()
    if fitted != group:
        print(f"  STOP. {participant} must hear the {device}. Change it and run again.")
        raise SystemExit("[master] the fitted headphone is not the assigned one.")
    return {
        "quiet_pc_confirmed": datetime.now().isoformat(timespec="seconds"),
        "notification_state": detail,
        "headphone_assigned": device,
        "headphone_confirmed_by_operator": datetime.now().isoformat(timespec="seconds"),
    }


def order_file_problems(path):
    """Return problems with the approved 36-person order file, if any."""
    problems = []
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != APPROVED_ORDERS_SHA256:
        problems.append(f"{Path(path).name} is not the approved order file")
    if not FROZEN_P0030_ORDERS.exists():
        problems.append(f"{FROZEN_P0030_ORDERS.name} is missing")
    else:
        frozen = FROZEN_P0030_ORDERS.read_bytes()
        if hashlib.sha256(frozen).hexdigest() != FROZEN_P0030_SHA256:
            problems.append(f"{FROZEN_P0030_ORDERS.name} has changed")
        elif not data.startswith(frozen):
            problems.append("P0001 to P0030 differ from the frozen orders")
    return problems


def production_refusal(cfg, participant):
    """Refuse an invalid order or a completed participant rerun."""
    problems = order_file_problems(orders_path(cfg))
    if problems:
        return "; ".join(problems)
    done = confirmed_trials(participant, "production")
    if len(done) >= TRIALS:
        return (f"{participant} is complete in production ({len(done)} of {TRIALS}); "
                "use the next approved ID or explicitly archived replacement ID.")
    return None


def run_session(cfg, participant, session_type, run_name=None):
    if session_type == "production":
        refusal = production_refusal(cfg, participant)
        if refusal:
            raise SystemExit(f"[master] production refused: {refusal}")
    if not ACTIVE_PROFILE["forms"]:
        raise SystemExit(
            "[master] Forms are disabled for the four-block comparison profile. "
            "Run study4.py directly for that comparison; switch ACTIVE_DESIGN "
            "back to 'two_block' for the official Forms workflow."
        )
    rows = participant_rows(read_orders(orders_path(cfg)), participant)
    if not rows:
        raise SystemExit(f"[master] {participant} is not in the approved order file.")
    # A new run is always a new session. Historical rows are retained for
    # audit, but never silently resume or suppress familiarization in a new
    # session. Any future continuation must explicitly reuse its session id.
    confirmed = {}
    session_id = f"{participant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_name = str(run_name or f"{participant}_{session_type}").strip()
    print(f"\n[master] {participant} | {session_type} | session {session_id}")
    print(f"         run name: {run_name}")
    print("FLOW  familiarization form + 2 examples -> study form page 1 -> y")
    print(f"      24 trials -> Submit -> Esc -> fetch {participant} {session_type}")
    print()

    record_dir = log_dir_for(session_type) / "sessions"
    record_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "participant": participant,
        "session_id": session_id,
        "session_type": session_type,
        "run_name": run_name,
        "group": rows[0]["group"],
        "started": datetime.now().isoformat(timespec="seconds"),
        "study_day": datetime.now().strftime("%Y-%m-%d"),
        "orders_file": str(orders_path(cfg)),
        "database": cfg.get("database", ""),
        "already_confirmed_before_this_session": sorted(confirmed),
    }

    resolved = resolved_configuration(cfg, participant, session_type,
                                     session_id, rows)
    print_resolved_configuration(resolved)
    record["resolved_configuration"] = resolved

    record.update(before_the_participant(cfg, participant, session_type,
                                        rows[0]["group"]))

    with_practice = False
    if session_type != "practice":
        with_practice = input("[master] familiarization first? [Y/n] ").strip().lower() in ("", "y")

    record["practice_in_same_controller"] = with_practice
    if with_practice:
        # Familiarization has one dedicated form, kept separate from the
        # participant's study form.  It is opened once before both examples,
        # remains available while the operator explains the task, and is never
        # fetched or passed to the study merge.
        practice_form_url = cfg["forms"].get("practice_form_url", "")
        if not practice_form_url:
            raise SystemExit("[master] familiarization needs forms.practice_form_url")
        record["practice_form_url"] = practice_form_url
        open_link(practice_form_url, cfg, "the separate familiarization form",
                  record_dir, session_id)
        print("[master] familiarization form is separate from the study form")
        input("[master] participant has read the manual and the familiarization form is visible? Enter ")
    elif session_type != "practice":
        form_id, form_url = make_participant_form(cfg, participant, session_id,
                                                  session_type, record["study_day"])
        record["form_id"] = form_id
        record["form_url"] = form_url
        print(f"[form] {participant} detailed study form ready")
        open_link(form_url, cfg, "the participant's detailed study form",
                  record_dir, session_id)
        print("[master] participant completes page 1; then press y in the controller terminal when ready")
    (record_dir / f"{session_id}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")

    log_path = log_dir_for(session_type) / f"study_{participant}.csv"
    practice_log = log_dir_for("practice") / f"study_{participant}.csv"
    tablet_wait("Please wait. Your first walk starts soon.")
    # One controller for familiarization and study, so the tracker is calibrated
    # once. It must write this session id, or the handlers skip every row.
    extra = ["--session-id", session_id, "--run-name", run_name]
    if with_practice:
        extra += ["--with-practice"]
    process = launch_controller(cfg, participant, session_type, extra=extra)

    opened = set()

    def activate_study_form():
        """Create/show the main form before the controller asks for study y."""
        if session_type == "practice" or record.get("form_id"):
            return
        form_id, form_url = make_participant_form(
            cfg, participant, session_id, session_type, record["study_day"])
        record["form_id"] = form_id
        record["form_url"] = form_url
        (record_dir / f"{session_id}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8")
        print(f"[form] {participant} detailed study form ready before study start")
        open_link(form_url, cfg, "the participant's detailed study form",
                  record_dir, session_id)
        print("[master] participant completes page 1; then press y in the controller terminal")

    def on_practice_event(row):
        if row.get("session_id") != session_id:
            return                                  # an earlier session's rows
        if row["event"] != "trial_stop" or row["attempt_status"] != "completed":
            return
        example = int(row["trial"])
        key = ("practice", example, row["attempt_id"])
        if key in opened:
            return
        opened.add(key)
        # Both examples use the same separate familiarization form. It is never
        # fetched and never enters the participant's study data.
        print(f"[master] example {example} complete; explain/questions on practice form, then c")
        if example == 2:
            # The controller pauses for the operator's y immediately after the
            # second example. Prepare the detailed form while it is paused.
            activate_study_form()

    def on_event(row):
        if row.get("session_id") != session_id:
            return                                  # an earlier session's rows
        if row["event"] == "study_start_after_familiarization":
            # Create the detailed participant form only after familiarization.
            # This prevents the practice form and study form from competing for
            # the tablet and makes the participant's page-1 action explicit.
            if not record.get("form_id") and session_type != "practice":
                activate_study_form()
            print("[master] familiarization complete; detailed study form is now active")
            return
        trial = int(row["trial"])
        if row["event"] == "trial_stop" and row["attempt_status"] == "completed":
            key = (trial, row["attempt_id"])
            if key in opened:
                return
            opened.add(key)
            # The form is already open on the tablet at page "Trial N". Nothing
            # is opened and nothing is waited for here: the operator watches the
            # participant finish the page and presses c.
            print(f"[master] T{trial} answered on page 'Trial {trial}' > c")
        elif row["event"] == "trial_flagged_for_review":
            print(f"[master] T{trial} flagged, listed in QC")
        elif row["event"] == "diagnosis_start":
            print("[master] DIAGNOSIS: no forms until d")
        elif row["event"] == "diagnosis_end":
            print("[master] back to study, forms on")

    follow_logs([(practice_log, on_practice_event), (log_path, on_event)],
                lambda: process.poll() is not None)
    process.wait()
    controller_exit_code = process.returncode

    done = confirmed_trials(participant, session_type, session_id)
    record["finished"] = datetime.now().isoformat(timespec="seconds")
    record["controller_exit_code"] = controller_exit_code
    record["confirmed_trials"] = sorted(done)
    (record_dir / f"{session_id}.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    print(f"\n[master] session ended: {len(done)}/{TRIALS} confirmed")
    if len(done) == TRIALS:
        print("[master] NEXT STEPS")
        print(f"  1. Make sure the participant submitted the study Form.")
        print(f"  2. Fetch answers and rebuild merge/QC automatically:")
        print(f"     python pretest_master.py fetch {participant} --session-type {session_type}")
        print("  3. Optional: rerun report later if you need a fresh report without fetching.")
        print(f"     python pretest_master.py report {participant} --session-type {session_type}")
        after_participant(cfg, participant, session_type)
    elif controller_exit_code not in (0, None) and not done:
        print(
            "[master] controller failed before any trial was confirmed; "
            "this session is not resumable. Fix the startup error and start "
            "a new session."
        )
    else:
        print(f"[master] not finished. run again to resume {participant}")


def refresh_reports(cfg, session_type, participant=None):
    """Merge and QC on demand, complete session or not.

    A session that broke off is exactly the one whose problems have to be
    visible straight away, so this does not wait for 24 confirmed trials.
    """
    if not ACTIVE_PROFILE["forms"]:
        raise SystemExit(
            "[master] reporting through the Forms pipeline is disabled for the "
            "four-block comparison profile."
        )
    python = (cfg.get("python") or "").strip() or sys.executable
    # Always rebuild the cumulative dataset so every report and plot includes
    # all fetched participants seen so far. `participant` only identifies the
    # session that triggered the refresh.
    merge_args = ["--all"]
    steps = [("pretest_merge.py", merge_args + ["--session-type", session_type]),
             ("pretest_qc_report.py", ["--session-type", session_type]
              + (["--participant", participant] if participant else []))]
    for name, args in steps:
        script = HERE / name
        if not script.exists():
            print(f"[master] {name} missing, skipped")
            continue
        print(f"[master] {name} ...")
        # A failed merge/QC must be visible to the operator.  Previously the
        # return code was ignored, which could leave an older qc_report.md and
        # older plots looking like a successful refresh.
        subprocess.run([python, str(script)] + args, check=True)
    return 0


def after_participant(cfg, participant, session_type):
    """Fetch the submitted Form, then refresh merge/QC automatically."""
    if session_type == "practice" or not ACTIVE_PROFILE["forms"]:
        print("[master] practice: no merge, no QC")
        return
    print("[master] fetching submitted Google Form; please wait")
    fetch_code = fetch_participant_with_retry(cfg, participant, session_type)
    if fetch_code != 0:
        print("[master] fetch did not complete; merge/QC not run")
        print(f"[master] the completed session for {participant} is retained locally")
        return
    print("[master] answers fetched; refreshing merge and QC")
    refresh_reports(cfg, session_type, participant)


# ----------------------------------------------------------------- selfcheck

def selfcheck(cfg):
    """Everything that can be checked without Google, the database or the lab."""
    problems, notes = [], []

    def ok(condition, label, detail=""):
        print(("  PASS  " if condition else "  FAIL  ") + label +
              (f"   {detail}" if detail else ""))
        if not condition:
            problems.append(label)

    print(f"\n=== active design: {ACTIVE_DESIGN} ===")
    print(f"  controller  {CONTROLLER.name}")
    print(f"  Forms       {'enabled' if ACTIVE_PROFILE['forms'] else 'disabled (comparison only)'}")

    print("\n=== files ===")
    ok(CONTROLLER.exists(), "the study controller is beside this script")
    path = orders_path(cfg)
    ok(path.exists(), "the approved order file is there", path.name)

    print("\n=== the approved roster ===")
    rows = read_orders(path)
    roster = sorted({r["participant_id"] for r in rows})
    ok(len(roster) == APPROVED_PARTICIPANTS,
       f"{APPROVED_PARTICIPANTS} approved participants", str(len(roster)))
    ok(all(len(participant_rows(rows, p)) == TRIALS for p in roster),
       "every participant has 24 trials")
    groups = {r["participant_id"]: r["group"] for r in rows}
    ok(sorted(set(groups.values())) == ["G1", "G2"], "two groups")
    ok(list(groups.values()).count("G1") * TRIALS ==
       (APPROVED_PARTICIPANTS // 2) * TRIALS,
       f"{APPROVED_PARTICIPANTS // 2} participants in G1")

    print("\n=== configuration ===")
    if ACTIVE_PROFILE["forms"]:
        for key, label in (("study_template_form_id", "study form template"),
                           ("practice_form_url", "practice form link"),
                           ("mock_folder_id", "mock forms folder"),
                           ("production_folder_id", "production forms folder")):
            if (cfg["forms"].get(key) or "").strip():
                print(f"  PASS  {label} is configured")
            else:
                notes.append(f"{label} is not configured yet")
                print(f"  open  {label} is not configured yet")
    else:
        print("  INFO  Google Forms are intentionally disabled for comparison")
    if (cfg.get("database") or "").strip():
        db = Path(cfg["database"])
        ok(db.exists(), "the configured database exists", str(db))
    else:
        notes.append("the official study database is not configured, so only "
                     "mock and practice sessions can run")
        print("  open  the official study database is not configured")

    if ACTIVE_PROFILE["forms"]:
        print("\n=== the Google side ===")
        creds = Path((cfg["forms"].get("credentials_file") or "").strip()
                     or HERE / "credentials.json")
        token = Path((cfg["forms"].get("token_file") or "").strip() or HERE / "token.json")
        if creds.exists():
            print(f"  PASS  {creds.name} is here")
        else:
            notes.append(f"{creds.name} is missing, so no form can be made or fetched")
            print(f"  open  {creds.name} is missing")
        print(f"  {'PASS' if token.exists() else 'open'}  "
              f"{token.name} {'is here, no login needed' if token.exists() else 'will be written at the first login'}")
        try:
            import googleapiclient                      # noqa: F401
            import google_auth_oauthlib                 # noqa: F401
            print("  PASS  the Google libraries are installed")
        except ImportError:
            notes.append("pip install google-api-python-client google-auth-oauthlib")
            print("  open  the Google libraries are not installed")

        print("\n=== what the form copy will say ===")
        values = {"participant": "P0007", "session": "P0007_20260916_101530",
                  "date": "2026-09-16"}
        filled = _fill("Participant: {PARTICIPANT_ID}, session {SESSION_ID}, {DATE}", values)
        ok("P0007" in filled and "{" not in filled,
           "the identity is written in and no placeholder is left", filled)

    print("\n=== progress reading ===")
    for t in SESSION_TYPES:
        d = log_dir_for(t)
        print(f"  logs  {t:<11} {d}")
    ok(len({str(log_dir_for(t)) for t in SESSION_TYPES}) == 3,
       "production, mock and practice have separate log folders")

    print("\n=== the study PC itself ===")
    quiet, detail = windows_notifications_state()
    if quiet is True:
        print(f"  PASS  Windows notifications are off   {detail}")
    elif quiet is False:
        notes.append("Windows notifications are on. Turn them off before a session")
        print(f"  open  Windows notifications are ON   {detail}")
    else:
        print(f"  open  notification state unknown   {detail}")

    print("\n=== the steps after a participant ===")
    for name in ("pretest_merge.py", "pretest_qc_report.py"):
        if (HERE / name).exists():
            print(f"  PASS  {name} is present")
        else:
            notes.append(f"{name} is not written yet")
            print(f"  open  {name} is not written yet")

    print("\n" + "=" * 60)
    if problems:
        print(f"{len(problems)} problems")
        for p in problems:
            print("  PROBLEM:", p)
    else:
        print("no problems")
    for n in notes:
        print("  STILL OPEN:", n)
    print("=" * 60)
    return 1 if problems else 0


# ---------------------------------------------------------------------- entry

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="run one participant, start to finish")
    p_plan = sub.add_parser("plan", help="print the operator plan for one participant")
    p_plan.add_argument("participant")
    p_plan.add_argument("--session-type", default="production", choices=SESSION_TYPES)
    p_form = sub.add_parser("makeform",
                            help="make this participant's form copy by hand")
    p_form.add_argument("participant")
    p_form.add_argument("--session-type", default="mock", choices=SESSION_TYPES)
    p_form.add_argument("--session-id", default="")
    p_fetch = sub.add_parser("fetch", help="pull this participant's answers from Google")
    p_fetch.add_argument("participant")
    p_fetch.add_argument("--session-type", default="mock", choices=SESSION_TYPES)
    p_report = sub.add_parser("report",
                              help="merge and QC now, finished session or not")
    p_report.add_argument("participant", nargs="?", default=None)
    p_report.add_argument("--session-type", default="mock", choices=SESSION_TYPES)
    sub.add_parser("roster", help="who is approved, and how far each one got")
    sub.add_parser("selfcheck", help="what can be checked without Google or the lab")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "selfcheck":
        return selfcheck(cfg)

    rows = read_orders(orders_path(cfg))
    roster = sorted({r["participant_id"] for r in rows})

    if args.command == "plan":
        pid = args.participant.strip().upper()
        mine = participant_rows(rows, pid)
        if not mine:
            raise SystemExit(f"[master] {pid} is not in the approved order file.")
        print_plan(pid, mine, args.session_type, confirmed_trials(pid, args.session_type))
        return 0

    if args.command == "makeform":
        if not ACTIVE_PROFILE["forms"]:
            raise SystemExit("[master] makeform is available only for the two-block Forms design.")
        pid = args.participant.strip().upper()
        if pid not in roster:
            raise SystemExit(f"[master] {pid} is not in the approved order file.")
        session_id = args.session_id or f"{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        form_id, url = make_participant_form(cfg, pid, session_id, args.session_type)
        print(f"[form] {pid} | session {session_id}")
        print(f"[form] id  {form_id}")
        print(f"[form] url {url}")
        return 0

    if args.command == "report":
        pid = args.participant.strip().upper() if args.participant else None
        if pid and pid not in roster:
            raise SystemExit(f"[master] {pid} is not in the approved order file.")
        return refresh_reports(cfg, args.session_type, pid)

    if args.command == "fetch":
        if not ACTIVE_PROFILE["forms"]:
            raise SystemExit("[master] fetch is available only for the two-block Forms design.")
        pid = args.participant.strip().upper()
        fetch_code = fetch_participant_with_retry(cfg, pid, args.session_type)
        if fetch_code == 2:
            return fetch_code
        print("[master] refreshing cumulative merge and QC after fetch")
        report_code = refresh_reports(cfg, args.session_type, pid)
        return max(fetch_code, report_code)

    if args.command == "roster":
        print(f"\n{'participant':<12}{'group':<7}{'headphone':<11}"
              f"{'production':<12}{'mock':<8}practice")
        for pid in roster:
            group = {r["participant_id"]: r["group"] for r in rows}[pid]
            device = {"G1": "mushroom", "G2": "dt770"}[group]
            counts = {t: len(confirmed_trials(pid, t)) for t in SESSION_TYPES}
            print(f"{pid:<12}{group:<7}{device:<11}"
                  f"{counts['production']:<12}{counts['mock']:<8}{counts['practice']}")
        print()
        return 0

    # run
    print("\n" + "=" * 60)
    print("PRE-TEST RUN")
    print("=" * 60)
    print("   familiarization runs automatically inside mock/production")
    session_type = choose("session type", list(RUN_SESSION_TYPES))
    suggestion = next_free_participant(roster, session_type)
    while True:
        pid = input(f"Participant ID [{suggestion}]: ").strip().upper() or suggestion
        if pid in roster:
            break
        print(f"  {pid} not in the approved roster")
    start_tablet_page(cfg)
    run_name = input(
        f"Run name [{pid}_{session_type}]: "
    ).strip() or f"{pid}_{session_type}"
    run_session(cfg, pid, session_type, run_name=run_name)
    tablet_wait("Thank you. The session is finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
