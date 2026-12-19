#!/usr/bin/env python3
"""
fetch_google_forms.py

Fetch a Google Form's structure (questions) and/or its submitted responses
using the Google Forms API.

SETUP (one-time)
-----------------
1. Go to https://console.cloud.google.com/ and create (or select) a project.
2. Enable the "Google Forms API" for that project
   (APIs & Services -> Library -> search "Google Forms API" -> Enable).
3. Create OAuth credentials:
   APIs & Services -> Credentials -> Create Credentials -> OAuth client ID
   -> Application type: Desktop app.
   Download the JSON file and save it here as `credentials.json`
   (same folder as this script).
4. Install dependencies:
   pip install --break-system-packages \
       google-api-python-client google-auth-httplib2 google-auth-oauthlib

5. Run the script. The first run will open a browser window for you to
   log in and grant access; a `token.json` file will be cached afterwards
   so you won't have to log in again.

NOTE ON SCOPES
--------------
- forms.body.readonly   -> lets you read the form's structure/questions
- forms.responses.readonly -> lets you read submitted responses
Both are requested by default below. You only need to grant them once;
if you add a scope later you must delete token.json and re-authenticate.

USAGE
-----
    python fetch_google_forms.py <FORM_ID> --structure
    python fetch_google_forms.py <FORM_ID> --responses
    python fetch_google_forms.py <FORM_ID> --structure --responses
    python fetch_google_forms.py <FORM_ID> --responses --out responses.json

The FORM_ID is the long string in the form's edit URL, e.g.:
    https://docs.google.com/forms/d/1AbCdEfGhIjKlmNoPQrsTuVwxYZ/edit
                                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^ <- this part
"""

import argparse
import json
import os
import re
import sys

from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

SCOPES = [
    # The Apps Script template is created outside this OAuth client. The
    # master therefore needs full Drive access to copy it into the study
    # folders; keep the inspection helper on the same scope set so one token
    # works for both verification and the live study master.
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/forms.body",
    "https://www.googleapis.com/auth/forms.responses.readonly",
]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CREDENTIALS_PATH = os.path.join(SCRIPT_DIR, "credentials.json")
TOKEN_PATH = os.path.join(SCRIPT_DIR, "token.json")


def get_service():
    """
    Authenticate with Google and return a ready-to-use Forms API service object.

    Uses a cached OAuth token (token.json) if one exists and is still valid.
    Otherwise refreshes an expired token, or runs the full interactive
    OAuth flow (opening a browser window) using credentials.json and caches
    the resulting token for next time.

    Returns
    -------
    googleapiclient.discovery.Resource
        An authorized Forms API (v1) service object.

    Raises
    ------
    SystemExit
        If credentials.json is missing, since authentication cannot proceed
        without it.
    """
    creds = None

    if os.path.exists(TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(TOKEN_PATH, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_PATH):
                sys.exit(
                    f"ERROR: could not find {CREDENTIALS_PATH}\n"
                    "Download your OAuth client JSON from Google Cloud Console "
                    "and save it as 'credentials.json' next to this script."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(TOKEN_PATH, "w") as token_file:
            token_file.write(creds.to_json())

    return build("forms", "v1", credentials=creds)


def extract_form_id(raw_id_or_url):
    """
    Accept either a bare Google Form ID or a full Forms URL and return the ID.

    Handles URLs like:
        https://docs.google.com/forms/d/<FORM_ID>/edit
        https://docs.google.com/forms/d/<FORM_ID>/viewform
        https://docs.google.com/forms/d/e/<FORM_ID>/viewform

    Parameters
    ----------
    raw_id_or_url : str
        Either a bare form ID or a full Google Forms URL.

    Returns
    -------
    str
        The extracted form ID.
    """
    if "docs.google.com" not in raw_id_or_url:
        return raw_id_or_url

    match = re.search(r"/forms/d/(?:e/)?([a-zA-Z0-9_-]+)", raw_id_or_url)
    if not match:
        sys.exit(f"ERROR: could not extract a form ID from URL: {raw_id_or_url}")
    return match.group(1)


def fetch_structure(service, form_id):
    """
    Fetch a form's structure (title, description, and all items/questions).

    Parameters
    ----------
    service : googleapiclient.discovery.Resource
        An authorized Forms API service object, as returned by get_service().
    form_id : str
        The Google Form ID (not the full URL).

    Returns
    -------
    dict
        The raw form resource as returned by the Forms API, e.g. containing
        "info" (title/description) and "items" (the list of questions).
    """
    return service.forms().get(formId=form_id).execute()


def fetch_responses(service, form_id):
    """
    Fetch all submitted responses for a form, automatically paging through
    results if there are more than fit in a single API page.

    Parameters
    ----------
    service : googleapiclient.discovery.Resource
        An authorized Forms API service object, as returned by get_service().
    form_id : str
        The Google Form ID (not the full URL).

    Returns
    -------
    list[dict]
        A list of response resources, one per submission. Each contains
        a "responseId", timestamps, and an "answers" dict keyed by
        question ID.
    """
    all_responses = []
    page_token = None

    while True:
        req = service.forms().responses().list(formId=form_id, pageToken=page_token)
        result = req.execute()
        all_responses.extend(result.get("responses", []))
        page_token = result.get("nextPageToken")
        if not page_token:
            break

    return all_responses


def summarize_structure(form_resource):
    """
    Print a human-readable list of a form's questions to the console.

    Parameters
    ----------
    form_resource : dict
        A form resource as returned by fetch_structure().

    Returns
    -------
    None
    """
    title = form_resource.get("info", {}).get("title", "(untitled)")
    print(f"\nForm: {title}")
    print("-" * (len(title) + 6))
    for item in form_resource.get("items", []):
        q_title = item.get("title", "(no title)")
        item_id = item.get("itemId", "?")
        q_type = "unknown"
        if "questionItem" in item:
            q = item["questionItem"]["question"]
            for key in q:
                if key.endswith("Question"):
                    q_type = key
        print(f"  [{item_id}] ({q_type}) {q_title}")
    print()


def summarize_responses(responses):
    """
    Print the number of fetched responses to the console.

    Parameters
    ----------
    responses : list[dict]
        A list of response resources, as returned by fetch_responses().

    Returns
    -------
    None
    """
    print(f"\nFetched {len(responses)} response(s).\n")


def main():
    """
    Parse command-line arguments, authenticate, fetch the requested data
    (structure and/or responses) for a Google Form, print a readable
    summary to the console, and optionally save the raw JSON to disk.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description="Fetch a Google Form's structure and/or responses.")
    parser.add_argument("form_id", help="The Google Form ID, or a full Google Forms URL.")
    parser.add_argument("--structure", action="store_true", help="Fetch the form's questions/structure.")
    parser.add_argument("--responses", action="store_true", help="Fetch submitted responses.")
    parser.add_argument("--out", help="Optional path to save raw JSON output.")
    args = parser.parse_args()

    if not args.structure and not args.responses:
        # default: fetch both if neither flag given
        args.structure = True
        args.responses = True

    form_id = extract_form_id(args.form_id)
    service = get_service()
    output = {}

    if args.structure:
        structure = fetch_structure(service, form_id)
        summarize_structure(structure)
        output["structure"] = structure

    if args.responses:
        responses = fetch_responses(service, form_id)
        summarize_responses(responses)
        output["responses"] = responses

    if args.out:
        with open(args.out, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Saved raw JSON to {args.out}")


if __name__ == "__main__":
    main()
