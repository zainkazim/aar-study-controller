"""
STUDY CONTROLLER, PRE-TEST. Renamed from
demo_motu_m4lat_mushroom_cycle_G1PRETEST.py on 2026-09-16. It runs one
participant of the pre-test.

The comparison controller it descends from,
binsim_rs/Py_Scripts/demo_motu_m4lat_mushroom_cycle.py, is UNTOUCHED and still
runs the demo with its EQ comparison keys. Those comparison choices are
deliberately not part of a study session: the headphone EQ is fixed by the
participant's group for the whole session.

What study mode does:
  * reads the APPROVED order file, orders_P0001-P0036.csv. Its P0001-P0030
    prefix is frozen; it never generates an order during a session
  * translates the order file's codes: C1 to C6 into database condition ids, S1
    and S2 into the virtual signals, distractor on into the real drum loop
  * takes the headphone group from the order file, G1 Mushroom and G2 DT770, and
    selects that EQ slot by name. The operator is told which headphone to fit
  * keeps production, mock and practice sessions in separate log folders
  * runs the two familiarization examples before trial 1: the same excerpt,
    first the 0.4 s condition, then the 1.8 s condition
  * gives every playback its own ATTEMPT ID, keeps interrupted attempts with
    their status and reason, and records which attempt the operator confirmed as
    the one the participant rated
  * a trial is armed, started, stopped and confirmed explicitly:
    a arms, Space starts, s stops, c confirms the rated attempt
  * the 2 s lead is machine timed. The drums start at the cue, the virtual
    signal starts TRIAL_LEAD_S later, and both stop in one action
  * both sources restart from sample 0 at every trial start
Everything outside study mode is as it was in the comparison controller.

Final isolated controller: one virtual BinSim source (headphones) and one real
loudspeaker source (dry), both routed through the connected MOTU M-series
interface. The virtual and real paths use separate output channels on that
interface; no Scarlett/Realtek split is part of the active chain.

Run the renderer first (Windows default playback device must be the
MOTU M4 so binsim_rs.exe renders there):
  cd binsim_rs
  .\\binsim_rs.exe config_all\\base_fixed_initial\\config_mat_rt_Sem_line_front_FIXED_nominal_base_20260630.txt

Fixed SeminarRoom front test database name:
  filters_rt_Sem_line_front_FIXED_nominal_base_20260630.mat

Then run this script in another PowerShell window:
  ..\\aarbinsim_env\\Scripts\\python.exe .\\Py_Scripts\\demo_motu_m4.py

Controls:
  1  virtual source play/pause through BinSim/headphones (MOTU M4)
  2  switch virtual stimulus
  4  real loudspeaker source play/pause through MOTU M4 output
  5  switch real stimulus
  c/v  next/previous RT condition for the virtual source
  a/d  manual rotation fallback
  f/g  real loudspeaker volume down/up
  t/y  virtual headphone volume down/up
  n    headphone filter: identity / no compensation (slot 0)
  e    headphone filter: DT770, the CLOSED device, its one approved EQ
  m    headphone filter: cycle the MUSHROOM EQs, open device (12k -> 16k -> MR_Nr4 -> MR_Nr4_20k)
  x    mark a heard click without pausing audio (numbered and saved)
  -/+  select previous/next saved click marker after pausing
  w    start/stop the loopback recording into the run folder
  z    runtime yaw/front zero only; does not change measured-line position calibration
  p    runtime position/line recalibration fallback at TRACKER_LINE_CALIBRATION_DISTANCE_CM
  i    VERIFY GROUND TRUTH for selected click (exact stored BRIR; condition 1 also checks source SOFA)
  b    NEIGHBOURS plot around selected click angle; current angle if none marked
  s    SPATIAL SCAN all 90 stored angles at selected click distance/condition
  l    RUN TIMELINE for the current tracked run
  h/u/j/o remain advanced engineering diagnostics and are intentionally hidden from the normal QA flow
  q    quit

HpEQ slots for the 2026-09-10 PRE-TEST database, the two final HWDs:
  0  identity                no compensation
  1  DT770_LE_16ohm          CLOSED device, existing frozen EQ, NOT redesigned
  2  Mushroom_12k            OPEN device, the PRE-TEST DEFAULT
  3  Mushroom_16k            OPEN device, our previous version
  4  Mushroom_MR_Nr4         OPEN device, supervisor reference
  5  Mushroom_MR_Nr4_20k     OPEN device, supervisor reference

The slots are located BY NAME from the _hpmap.json sidecar, not by number, so
this controller also still runs against hpeq_Mushroom_3filter_test_20260907.mat,
where it falls back to the old hard coded 1/2/3 Mushroom cycle.

During the run:
  n  identity, slot 0
  e  DT770, the closed device
  m  cycles the Mushroom EQs: 12k -> 16k -> MR_Nr4 -> MR_Nr4_20k
The active slot and its device are printed in a banner on every change, so
there is no ambiguity during supervisor listening. Startup selects Mushroom_12k
when the database offers it.

The rejected 10 kHz Mushroom variant is deliberately NOT in this set.


Edit the CONFIG block below for MOTU M4 device/channel choices.
"""
import argparse
import csv
import hashlib
import json
import msvcrt
import os
import platform
import queue
import re
import socket
import subprocess
import math
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

 
import numpy as np
import scipy.io
import sounddevice as sd
import soundfile as sf
from scipy.spatial.transform import Rotation
from osc4py3 import oscbuildparse
from osc4py3.as_eventloop import (
    osc_process, osc_send, osc_startup, osc_terminate, osc_udp_client,
)

try:
    import pyaudiowpatch
except ImportError:
    pyaudiowpatch = None



# ----------------------------------------------------------------------------- CONFIG
HERE = Path(__file__).resolve().parent


def _resolve_stack_root(start):
    """Find binsim_rs from wherever this copy happens to sit.

    The demo controller lives in binsim_rs/Py_Scripts, so its stack root is
    simply the parent. This copy lives in the study folder while it is being
    tested, so the root is found by looking upwards for the folder that holds
    both signals/ and generatedDB/. AAR_STACK_ROOT overrides everything.
    """
    forced = os.environ.get("AAR_STACK_ROOT")
    if forced:
        return Path(forced).resolve()
    for candidate in [start] + list(start.parents):
        if (candidate / "signals").is_dir() and (candidate / "generatedDB").is_dir():
            return candidate
    return start.parent


STACK_ROOT = _resolve_stack_root(HERE)
SIGNALS_DIR = STACK_ROOT / "signals"
LOG_DIR = STACK_ROOT / "logs"
HEADPOSE_LOG_DIR = LOG_DIR / "headposes"
FILTER_DB_DIR = STACK_ROOT / "generatedDB"

# Isolated final STUDY_v2 database used by both the demo fallback and the
# official master handoff. The launchers pass this path explicitly; keeping the
# same value as the direct-controller fallback prevents a standalone demo from
# silently loading an obsolete database.
FINAL_STUDY_FILTER_MAT = (
    HERE.parents[1] / "rt_database" / "bs" / "generated_databases" / "mat"
    / "STUDY_v2" / "filters_rt_Sem_line_front_STUDY_v2_HPEQ.mat"
)

# Database selector. The matching renderer config is:
#   rt_database/bs/lrv/generatedDB/config/fixed/
#   config_mat_rt_Sem_line_front_STUDY_v2_HPEQ.txt
# The older candidate list below is retained only as historical documentation.
# Do not use those files for the isolated final run.
#
# The three historical HpEQ demo candidates, all on the same FIXED base RT anchor:
#   filters_rt_Sem_line_front_FIXED_nominal_base_20260630_HpEQ_all.mat
#     -> Stage 6 ORIGINAL (kept to know where the redesign started, not a candidate)
#   filters_rt_Sem_line_front_FIXED_nominal_base_20260630_HpEQ_stage6_revised_all.mat
#     -> Stage 6 REVISED (candidate)
#   filters_rt_Sem_line_front_FIXED_nominal_base_20260630_HpEQ_stage14_minphase_biquad_all.mat
#     -> Stage 14 (candidate)
#   filters_rt_Sem_line_front_FIXED_nominal_base_20260630_HpEQ_stage14b_level_matched_eval_all.mat
#     -> Stage 14b (candidate)
#
# RT-only anchors (no HpEQ, identity/bypass headphone filter only), fixed base RT:
#   filters_rt_Sem_line_front_FIXED_nominal_base_20260630.mat
#     -> current-room / front source
#   filters_rt_Sem_line_side_FIXED_nominal_base_20260707.mat
#     -> current-room / side source
#   filters_rt_ListeningLab_line_front_FIXED_nominal_base_20260702.mat
#     -> wrong-room / front anchor
# CURRENT DEFAULT, set 2026-08-18: the built six-condition RTCORR database.
# It is a MULTI-PART relative path, so it resolves against STACK_ROOT
# (binsim_rs/) by the branch below, NOT against generated_databases/mat/.
# 8108 filter_database entries = 8100 DS + 8 HP. The final 8 headphone filter
# entries are runtime slot 0 = identity and runtime slots 1 to 7 = the seven
# HpEQ filters, and every headphone filter is 4096 samples x 2 channels.
# The associated _hpmap.json holds the runtime slot to name mapping. If no
# _hpmatch.json exists, the controller uses identity slot 0 as the reference
# for n and the startup selected HpEQ slot for m.
# Override without editing this file:  set AAR_FILTER_MAT=<path>
# The previous default, kept for reference, was
#   filters_rt_Sem_line_front_FIXED_nominal_base_20260630_HpEQ_stage14b_level_matched_eval_all.mat
# Previous isolated-path default, kept as history:
# DEMO_FILTER_MAT = "late_reverb_validation_20260807/generatedDB/filters_rt_Sem_line_front_RTCORR_20260815.mat"
DEMO_FILTER_MAT = str(FINAL_STUDY_FILTER_MAT)
DEFAULT_FILTER_MAT = DEMO_FILTER_MAT
_filter_env = os.environ.get("AAR_FILTER_MAT", DEFAULT_FILTER_MAT)
_filter_path = Path(_filter_env)
if _filter_path.is_absolute():
    FILTER_MAT = _filter_path
elif len(_filter_path.parts) > 1:
    FILTER_MAT = STACK_ROOT / _filter_path
else:
    FILTER_MAT = FILTER_DB_DIR / _filter_path
# The generator is read only to LABEL the conditions, never to build anything.
# Two families exist and they live in different folders:
#   late_reverb_validation_20260807/production/  the _RTCORR generators, six
#       conditions named in SECONDS. This is the current chain.
#   late_reverb_synthesis/                       the older generators, five
#       conditions named as RT ratios.
# Pick by the database name, then look in both folders, production first.
if "hpeq_Mushroom_3filter_test" in FILTER_MAT.name:
    DEFAULT_GENERATOR = "generate_rt_filters_Sem_line_front_RTCORR.m"
elif "RTCORR_EXT" in FILTER_MAT.name:
    DEFAULT_GENERATOR = "generate_rt_filters_Sem_line_front_RTCORR_EXT.m"
elif "RTCORR" in FILTER_MAT.name:
    DEFAULT_GENERATOR = "generate_rt_filters_Sem_line_front_RTCORR.m"
elif FILTER_MAT.name == "filters_rt_Sem_line_front.mat":
    DEFAULT_GENERATOR = "generate_rt_filters_Sem_line_front.m"
else:
    DEFAULT_GENERATOR = "generate_rt_filters.m"

_GENERATOR_NAME = os.environ.get("AAR_GENERATOR", DEFAULT_GENERATOR)
# Previous generator search roots, kept as history:
# _GENERATOR_DIRS = [
#     STACK_ROOT / "late_reverb_validation_20260807" / "production",
#     STACK_ROOT / "late_reverb_synthesis",
# ]
# GENERATOR = STACK_ROOT / "late_reverb_synthesis" / _GENERATOR_NAME
_GENERATOR_DIRS = [
    STACK_ROOT / "production",
]
GENERATOR = STACK_ROOT / "production" / _GENERATOR_NAME
for _d in _GENERATOR_DIRS:
    if (_d / _GENERATOR_NAME).exists():
        GENERATOR = _d / _GENERATOR_NAME
        break


def load_hp_map():
    hp_map_path = FILTER_MAT.with_name(f"{FILTER_MAT.stem}_hpmap.json")
    if hp_map_path.exists():
        names = json.loads(hp_map_path.read_text(encoding="utf-8"))
        if not STUDY_QUIET:
            print(f"[hp] {len(names)} HP slots from {hp_map_path.name}: {names}")
        return names
    print("[hp] no _hpmap.json sidecar; using original 2-slot behaviour (0/1)")
    return ["hp_filter_0", "hp_filter_1"]


def load_hp_match_map():
    match_path = FILTER_MAT.with_name(f"{FILTER_MAT.stem}_hpmatch.json")
    if not match_path.exists():
        return {}
    payload = json.loads(match_path.read_text(encoding="utf-8"))
    raw = payload.get("eq_to_identity", payload)
    match = {int(k): int(v) for k, v in raw.items()}
    print(f"[hp] paired identity map from {match_path.name}: {match}")
    return match


def slugify_log_part(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_")
    return cleaned or fallback


def choose_hp_target(hp_map, hp_match_map=None, forced=None):
    hp_match_map = hp_match_map or {}
    if forced is None:
        env_forced = os.environ.get("AAR_TARGET_HP", "").strip()
        forced = env_forced if env_forced else None
    if forced is not None:
        try:
            hp_id = int(forced)
        except ValueError:
            print(f"[hp] invalid forced target '{forced}', using identity id 0")
            return 0
        if hp_id < 0 or hp_id >= len(hp_map):
            print(f"[hp] forced target id {hp_id} outside 0..{len(hp_map)-1}, using identity id 0")
            return 0
        if hp_match_map and hp_id not in hp_match_map:
            print(f"[hp] forced target id {hp_id} has no paired identity; using identity id 0")
            return 0
        return hp_id
    if len(hp_map) <= 1:
        return 0
    if hp_match_map:
        print("\nAvailable paired headphone EQ targets:")
        for i, name in enumerate(hp_map):
            if i not in hp_match_map:
                continue
            ident_id = hp_match_map[i]
            ident_name = hp_map[ident_id] if ident_id < len(hp_map) else str(ident_id)
            print(f"  {i}: {name}  | n/reference -> {ident_id}: {ident_name}")
    else:
        print("\nAvailable headphone EQ targets:")
        for i, name in enumerate(hp_map):
            print(f"  {i}: {name}")
    raw = input("Target headphone EQ id for m key [0=bypass]: ").strip()
    if not raw:
        return 0
    try:
        hp_id = int(raw)
    except ValueError:
        print(f"[hp] invalid target '{raw}', using identity id 0")
        return 0
    if hp_id < 0 or hp_id >= len(hp_map):
        print(f"[hp] target id {hp_id} outside 0..{len(hp_map)-1}, using identity id 0")
        return 0
    if hp_match_map and hp_id not in hp_match_map:
        print(f"[hp] target id {hp_id} has no paired identity; using identity id 0")
        return 0
    return hp_id

def hp_device_of(name):
    """Which physical HWD a slot name belongs to.

    Added 2026-09-10 for the pre-test. The two devices are the OPEN Mushroom
    and the CLOSED DT770, and during supervisor listening it must never be
    ambiguous which one the active slot belongs to.
    """
    low = str(name).lower()
    if low.startswith("mushroom"):
        return "MUSHROOM  (open / transparent HWD)"
    if "dt770" in low:
        return "DT770  (closed HWD)"
    if low == "identity":
        return "IDENTITY  (no compensation at all)"
    return "unclassified slot"


def print_hp_banner(hp_id, hp_map, default_hp_id=None):
    """Say loudly what is playing. Called at startup and on every EQ change."""
    name = hp_map[hp_id] if hp_id < len(hp_map) else str(hp_id)
    tag = "   <<< PRE-TEST DEFAULT" if hp_id == default_hp_id else ""
    print("")
    print("=" * 68)
    print(f"  ACTIVE EQ   slot {hp_id}   {name}{tag}")
    print(f"  DEVICE      {hp_device_of(name)}")
    print("=" * 68)


def find_hp_slots(hp_map):
    """Locate the pre-test slots BY NAME, so the slot numbers are not hard coded.

    Returns (mushroom_ids, dt770_id). Falls back to the old hard coded 1/2/3
    Mushroom cycle when no slot name matches, so this controller still runs
    against the older hpeq_Mushroom_3filter_test database.
    """
    mushroom, dt770 = [], None
    for i, name in enumerate(hp_map):
        low = str(name).lower()
        if low.startswith("mushroom"):
            mushroom.append(i)
        elif "dt770" in low and dt770 is None:
            dt770 = i
    if not mushroom:
        mushroom = [i for i in (1, 2, 3) if i < len(hp_map)]
        if mushroom:
            print("[hp] no slot names matched; falling back to the hard coded 1/2/3 cycle")
    return mushroom, dt770


OSC_ADDRESS, OSC_PORT, OSC_CLIENT_NAME = "127.0.0.1", 10666, "X"
N_ANGLES = 90
ANGLE_DEG_PER_STEP = 360.0 / N_ANGLES

PARTICIPANT_ID = "DEMO"
HWD_DEVICE = "demo_hwd"

STIMULI = [
    ("speech", SIGNALS_DIR / "SherlockHolmesCUT48kHz_mono.wav"),
    ("sax", SIGNALS_DIR / "Sax48_mono.wav"),
    ("drums", SIGNALS_DIR / "drums.wav"),
    ("sparse_tap_5s", SIGNALS_DIR / "preview_sparse_real_object_tap_5s.wav"),
    # Familiarization only. Never one of the 24 rated trials. The 16 bit copy
    # of the 80 s excerpt, same format as speech, sax and drums. A missing file
    # is reported at study setup rather than here.
    ("flamenco_practice", SIGNALS_DIR / "Flamenco2_U89_practice_80s_16bit.wav"),
]

# ----------------------------------------------------------------- STUDY MODE
# Off unless --participant is given. Nothing below changes any demo behaviour.
#
# The sequence file is the permanent record of what each participant heard, so
# the controller never invents an order, it only follows this file.
#
# THE APPROVED ORDER FILE, P0001 to P0036, made by rand_2block.py on 2026-10-04.
# Its P0001 to P0030 rows are byte-for-byte the frozen earlier order file,
# which stays beside it. This controller READS it and never generates an order.
# Override with --orders or AAR_STUDY_ORDERS.
STUDY_ORDERS_DEFAULT = (
    HERE / "Testdiscussion" / "orders_2block" / "orders_P0001-P0036.csv"
)
STUDY_LOG_DIR = LOG_DIR / "study"
STUDY_RUNS_PER_PARTICIPANT = 24
# Two parts of twelve, settled 2026-09-17: part A without the distractor,
# part B with it. Both signals are spread inside a part, so a part is not one
# signal any more.
TRIALS_PER_STUDY_BLOCK = 12

# Production, mock and practice never share a folder, so a rehearsal cannot end
# up in the real analysis. The session type is also written into every log row.
STUDY_SESSION_TYPES = ("production", "mock", "practice")
STUDY_LOG_DIRS = {t: STUDY_LOG_DIR / t for t in STUDY_SESSION_TYPES}

# The order file speaks in codes. These three maps are the only place where a
# code becomes something this machine can render, and the load-time guard checks
# every one of them against the database that is actually loaded.
STUDY_CONDITION_DB_ID = {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "C5": 5, "C6": 6}
# STUDY_v2 set, 2026-09-24: RT_2.0 dropped, RT_1.4 added, ids in ascending RT
# order with measured first and direct last. The order file speaks only in the
# codes C1 to C6, so its balance is untouched; only what C4 and C5 play changed.
# The database's _keys.mat carries the generator's cond_labels, and
# load_db_addresses refuses a database whose labels do not match this table.
STUDY_CONDITION_NAME = {
    "C1": "measured", "C2": "RT_0.4", "C3": "RT_0.6",
    "C4": "RT_1.4", "C5": "RT_1.8", "C6": "direct",
}
STUDY_STIMULUS_ID = {"S1": "speech", "S2": "sax"}

STUDY_DISTRACTOR_SOURCE = "drums"

# Group to physical headphone, settled 2026-09-16. The order file assigns the
# group, so the operator is TOLD which headphone to fit and never chooses it.
STUDY_GROUP_DEVICE = {"G1": "mushroom", "G2": "dt770"}

# Head-worn Vive Tracker 3.0 serial used by the official controller. There is
# currently one known-working tracker. The operator physically mounts it on the
# headphone being tested; the group must not select the broken tracker by ID.
# Runtime device indices are deliberately not used: SteamVR may assign a
# different index after reconnecting or restarting.
STUDY_GROUP_TRACKER_SERIAL = {
    "G1": "LHR-EBD2DF7B",  # working tracker, mounted on Mushroom when G1 runs
    "G2": "LHR-EBD2DF7B",  # same working tracker, move it to DT770 before G2
}

# Familiarization, settled 2026-09-16. The same excerpt through the frontal
# virtual source, first the 0.4 s condition, then the 1.8 s condition. Practice
# never counts towards the 24 trials and never reaches the study data.
PRACTICE_SIGNAL_NAME = "flamenco_practice"
PRACTICE_SIGNAL_FILE = (
    SIGNALS_DIR / "Flamenco2_U89_practice_80s_16bit.wav"
)
# ONE FIXED GAIN PER SIGNAL, the same for both headphones, frozen before
# production. The files' own levels carry no real-world meaning (sax is
# normalized to -0.43 dBFS peak, speech peaks at -5.2), so their 9 dB gap
# would be an unintended cue and would change the drum-to-signal balance
# between speech and sax trials. Starting values align each signal to speech
# in integrated loudness (dry files, K-weighted, BS.1770 gated, 2026-09-23):
#   speech -24.94 LUFS (target, 0 dB), sax -15.88 (-9.06 dB),
#   flamenco practice -28.39 (+3.45 dB, a familiarization setting).
# Per ITU-R BS.1116-3 (programme material), the final relative levels are
# agreed by ear by skilled listeners at the study position, then frozen here.
# The drums are not in this table: they use the fixed real-speaker baseline.
# The signal offsets below are shared by both HWD groups. The headphone-specific
# virtual base is applied separately below (Mushroom 0.300; DT770 -1.93 dB).
PRACTICE_GAIN_DB = 3.45
SIGNAL_GAIN_DB = {
    "speech": 0.0,
    "sax": -9.06,
    PRACTICE_SIGNAL_NAME: PRACTICE_GAIN_DB,
}


def presentation_gain(state, signal):
    """Gain sent to BinSim for one signal: the headphone gain times the fixed
    gain of that signal. Used everywhere the virtual player is started, so a
    signal sounds the same in trials, diagnosis and the demo."""
    gain = state["virtual_gain"] * 10.0 ** (SIGNAL_GAIN_DB.get(signal, 0.0) / 20.0)
    return float(np.clip(gain, 0.0, 1.0))
PRACTICE_EXAMPLES = [
    {"example": 1, "condition_code": "C2", "note": "shorter reverberation"},
    # C5 = RT_1.8, the same sound the familiarization always used (C4 is RT_1.4
    # since the STUDY_v2 set).
    {"example": 2, "condition_code": "C5", "note": "longer reverberation"},
]

# The lead between the operator's "Start" cue and the virtual signal. It is the
# same in every trial, with and without the distractor, so the only difference
# between the two distractor states is whether the drums sound. The drum loop
# restarts at sample 0 at the cue, so the virtual onset always meets it at the
# same point (2.0 s into the 4.98 s loop). Shortened from 3 s so the
# participant waits less. Timed by the main loop, which polls every
# TRACKER_POLL_S, so the lead is accurate to about one poll period.
TRIAL_LEAD_S = 2.0

# Which block is which, for the experimenter's plan only. Never shown to the
# participant. The official design has two blocks: no distractor, then drums.
STUDY_BLOCK_NOTE = {
    "1": "no distractor",
    "2": "DRUMS from the real loudspeaker",
}

# Device group -> the HpEQ slot name to select once, at fitting. Resolved by
# name against the database's own _hpmap.json, never by slot number.
STUDY_DEVICE_HP_NAMES = {
    "mushroom": ("mushroom_12k", "mushroom_lp12k"),
    "dt770": ("dt770_le_16ohm", "dt770"),
}

# Virtual source rendered by BinSim to headphones, now via the MOTU M4 (Windows
# default playback device must be set to the M4 so binsim_rs.exe renders there).
START_VIRTUAL_STIMULUS = 0
VIRTUAL_PLAYER_NAME = "VirtualVoice"
VIRTUAL_CHANNEL = 0
# Final experimental listening level, frozen for both HWD groups.
VIRTUAL_GAIN = 0.30
# The HpEQ filters remain headphone-specific. The approved broadband headphone
# correction lowers the closed DT770 by 1.93 dB relative to the Mushroom.
# Keep this correction active in the controller, not documentation-only.
DT770_FILTER_OFFSET_DB = -1.93
STUDY_DEVICE_VIRTUAL_GAIN = {
    "mushroom": VIRTUAL_GAIN,
    "dt770": VIRTUAL_GAIN * 10.0 ** (DT770_FILTER_OFFSET_DB / 20.0),
}


def study_virtual_gain(device):
    """Return the locked virtual gain for a headphone group."""
    return float(STUDY_DEVICE_VIRTUAL_GAIN.get(device, VIRTUAL_GAIN))


def demo_virtual_device_for_hp(hp_id, hp_map, dt770_hp_id):
    """Map the demo's selected HpEQ slot to its frozen base level."""
    if dt770_hp_id is not None and hp_id == dt770_hp_id:
        return "dt770"
    return "mushroom"
# Real dry source, routed through the SAME MOTU M4 interface as the virtual
# source, but on its own dedicated output pair -- unlike the earlier Scarlett
# Solo + onboard Realtek split, which needed two separate physical devices
# because the Solo's headphone jack just mirrors its main bus.
#
# CONFIRMED by physical sweep test (2026-07-27): the M4 exposes two independent
# stereo output pairs to Windows once the MOTU M-Series driver is installed
# (winget id MOTU.MSeries): "Out 1-2" (front-panel headphone jack / Monitor
# bus -- already Windows' default playback device, so binsim_rs.exe renders
# the virtual/binaural signal there with no extra config) and "Out 3-4" (rear
# Line Out jacks, RCA or 1/4" TRS, same signal on both connector types -- the
# real/dry speaker is physically plugged in here). A 440 Hz tone test on each
# pair confirmed Out 1-2 -> headphones, Out 3-4 -> speaker, with no crosstalk.
# Previous real-speaker channel map, kept as history:
# REAL_OUTPUT_CHANNELS = [1, 2]
#
# Current separation on the laptop MOTU:
#   Computer 1/2 -> virtual headphone path
#   Computer 3   -> real loudspeaker on Analog 3
# Keep the real source on its own hardware output so it does not collapse onto
# the same channels as the BinSim virtual path.
REAL_OUTPUT_CHANNELS = [3]

# Looked up by NAME at runtime, not a hardcoded index: device indices shift
# whenever devices connect/disconnect (confirmed on the Scarlett setup -- the
# same jack-sensing/enumeration behavior applies here), so a fixed number
# would silently point at the wrong device with no error. This raises clearly
# instead if the expected device isn't found. Matches specifically on
# "Out 3-4" (not just "MOTU"), since "MOTU M Series" is shared by several
# device entries (Out 1-2, In 1-2, Loopback, etc.) that are NOT the real
# speaker output.
# Previous device selector, kept as history:
# MOTU_REAL_DEVICE_NAME_PART = "Out 3-4"
#
# Current laptop MOTU routing, confirmed on August 19, 2026:
#   Computer 1 -> Main L / Analog 1
#   Computer 2 -> Main R / Analog 2
#   Computer 3 -> Analog 3
# The audible loudspeaker test succeeded on Analog 3. So the correct multichannel
# endpoint here is the 24-channel MOTU Pro Audio output, with the real source on
# Computer channel 3 instead of 1/2.
MOTU_REAL_DEVICE_NAME_PART = "Out 1-24"
# WDM-KS FIRST, deliberately (2026-08-19). WDM-KS sits below the Windows audio
# engine, so the real path does NOT pass the system tray volume or the per-app
# volume. That removes the one stage of the chain no script can read and whose
# position was different every session. Measured here: WDM-KS 40.0 ms against
# WASAPI shared 23.5 ms and WASAPI exclusive 682.7 ms. WDM-KS supports only the
# CALLBACK api ("Blocking API not supported yet"), which is what RealSourcePlayer
# already uses. WASAPI is kept next in line as the fallback if the pin is busy.
# Previous preference, kept as history:
# MOTU_HOSTAPI_PREFERENCE = ("Windows WDM-KS", "Windows WASAPI", "Windows DirectSound", "MME")
#
# Use WASAPI first for this laptop because that is the endpoint that produced the
# audible Analog 1/2 speaker tests in the current routing state.
MOTU_HOSTAPI_PREFERENCE = ("Windows WASAPI", "Windows WDM-KS", "Windows DirectSound", "MME")

# Refuse to run on a host api that passes the Windows mixer. The whole point of
# WDM-KS is that the system tray volume cannot touch the real source; falling back
# to WASAPI silently would put it back in the chain and quietly invalidate
# REAL_TRIM_DB. Set this False only if you deliberately want the mixer back.
# Previous strict bypass requirement, kept as history:
# REQUIRE_MIXER_BYPASS = True
#
# Practical demo setting for the current device/routing. The real-path loudspeaker
# test that succeeded used the WASAPI 24-channel endpoint.
#
# 2026-09-03. Kept False ON PURPOSE, and the reason is scheduling, not doubt:
# turning it on can stop the controller from starting, and the demo on this
# machine must not be interrupted.
#
# What it costs while it stays False: the real loudspeaker path passes the
# Windows audio engine, so the tray volume and the per app volume sit in the
# chain, and no script can read either one. That matters because REAL_GAIN is
# not set by hand, it is DERIVED from VIRTUAL_GAIN through
# LOUDSPEAKER_DRUM_GAIN_RATIO.
# A slider moved between sessions therefore breaks the real to virtual ratio
# silently while the log still records a match. The virtual path is not
# affected either way, it leaves the renderer over ASIO to a device chosen in
# the renderer's own UI, so it is already outside the mixer. The asymmetry is
# the whole issue.
#
# Precedent, from the note above: WDM-KS was the setting here on 2026-08-19 and
# was measured on this interface at 40.0 ms. WASAPI was chosen later for a
# routing reason, not because WDM-KS failed, so the test below is likely to
# pass.
#
# The test, to be run when nothing is scheduled: set MOTU_HOSTAPI_PREFERENCE
# back to WDM-KS first and set this to True, then launch. If it starts, keep
# both, the real path is out of the mixer. If it raises, work the three fixes
# in that error message once (the MOTU must not be the Windows default playback
# or default communication device, nothing else may be playing on it, no stray
# python from a crashed run may still hold the stream). If WDM-KS still cannot
# take the pin, restore WASAPI and False and record that the real path runs
# through the mixer, because any at ear level measured in that state is only
# valid until someone moves a slider.
REQUIRE_MIXER_BYPASS = False


def find_motu_device():
    def norm_name(text):
        text = str(text).lower()
        text = re.sub(r"[\u2010-\u2015]", "-", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    required_channels = max(REAL_OUTPUT_CHANNELS) if REAL_OUTPUT_CHANNELS else 1
    wanted = norm_name(MOTU_REAL_DEVICE_NAME_PART)
    exact_matches = []
    fallback_matches = []
    motu_outputs = []
    generic_outputs = []
    for i, dev in enumerate(sd.query_devices()):
        chans = int(dev["max_output_channels"])
        if chans <= 0:
            continue
        name = str(dev["name"])
        api = sd.query_hostapis()[dev["hostapi"]]["name"]
        normalized = norm_name(name)
        if chans >= required_channels:
            generic_outputs.append((i, name, api, chans))
        is_motu_output = "motu" in normalized and chans >= required_channels
        if is_motu_output:
            motu_outputs.append((i, name, api, chans))
        if wanted and wanted in normalized:
            exact_matches.append((i, name, api, chans))
        elif is_motu_output:
            fallback_matches.append((i, name, api, chans))
    matches = exact_matches or fallback_matches or generic_outputs
    if not matches:
        visible_motu = "\n".join(
            f"  idx={i} api={api} chans={chans} name={name!r}"
            for i, name, api, chans in motu_outputs
        ) or "  (no MOTU output devices visible)"
        visible_any = "\n".join(
            f"  idx={i} api={api} chans={chans} name={name!r}"
            for i, name, api, chans in generic_outputs
        ) or "  (no output devices with enough channels visible)"
        raise RuntimeError(
            f"Could not find an output device matching {MOTU_REAL_DEVICE_NAME_PART!r}. "
            "Run sounddevice.query_devices() and update MOTU_REAL_DEVICE_NAME_PART "
            "(and confirm the MOTU M-Series driver is installed and the M4 is powered on).\n"
            "Visible MOTU-capable output devices:\n"
            f"{visible_motu}\n"
            "Visible output devices with enough channels:\n"
            f"{visible_any}"
        )
    for preferred_api in MOTU_HOSTAPI_PREFERENCE:
        for i, name, api, chans in matches:
            if api == preferred_api:
                if REQUIRE_MIXER_BYPASS and api != "Windows WDM-KS":
                    raise RuntimeError(
                        f"REQUIRE_MIXER_BYPASS is True but the real output resolved to {api!r}, "
                        "which passes the Windows mixer. WDM-KS could not take the pin. Fix, in order: "
                        "(1) the MOTU must NOT be the Windows default playback device or the default "
                        "communication device -- set both to the Realtek output, since the audio engine "
                        "holds the endpoint open; (2) close anything else playing on it (browser, Teams, "
                        "Spotify) and turn off system sounds for that device; (3) make sure no stray "
                        "python.exe from a crashed run still holds the stream."
                    )
                if (i, name, api, chans) in exact_matches:
                    match_kind = "exact"
                elif (i, name, api, chans) in fallback_matches:
                    match_kind = "motu fallback"
                else:
                    match_kind = "generic fallback"
                print(
                    f"[audio] using MOTU real-speaker device {i} "
                    f"({name!r}, {api}, {chans} ch, {match_kind} match)"
                )
                return i, chans
    i, name, api, chans = matches[0]
    if REQUIRE_MIXER_BYPASS and api != "Windows WDM-KS":
        raise RuntimeError(
            f"REQUIRE_MIXER_BYPASS is True but the only available real output is {api!r}, "
            "which passes the Windows mixer. See the note above MOTU_HOSTAPI_PREFERENCE."
        )
    if (i, name, api, chans) in exact_matches:
        match_kind = "exact"
    elif (i, name, api, chans) in fallback_matches:
        match_kind = "motu fallback"
    else:
        match_kind = "generic fallback"
    print(
        f"[audio] using MOTU real-speaker device {i} "
        f"({name!r}, {api}, {chans} ch, {match_kind} match) -- fallback host API"
    )
    return i, chans


# ----------------------------------------------------------------------------- RECORDING
# 2026-08-30. One diagnostic capture of what the M4 is actually playing, so a
# click heard during a walk can be matched to the marks in the run CSV.
#
# Windows exposes the MOTU output endpoint as a WASAPI loopback capture device
# through pyaudiowpatch, even though sounddevice does not list it as a normal
# input. This lets w record the output stream without a physical cable.
#
# ALIGNMENT, which is the whole point: the recording_start row and every
# click_mark row carry t_mono_s from the same monotonic clock, so
# (click_mark.t_mono_s - recording_start.t_mono_s) * RECORD_SAMPLERATE is the
# sample offset of that mark inside the wav. Punching an audible gap with x is
# therefore not needed to line the two up.
RECORD_DEVICE_NAME_PART = "Out 1-24"
RECORD_HOSTAPI_NAME = "Windows WASAPI"
RECORD_SAMPLERATE = 48000
RECORD_BLOCKSIZE = 1024
# 32 bit float, so a loud transient cannot clip the evidence. About 384 kB per
# second of capture.
RECORD_SUBTYPE = "FLOAT"


def find_record_device():
    if pyaudiowpatch is None:
        raise RuntimeError(
            "pyaudiowpatch is not installed in the controller Python environment; "
            "cannot use Windows/MOTU output-loopback recording."
        )
    wanted = RECORD_DEVICE_NAME_PART.lower()
    pa = pyaudiowpatch.PyAudio()
    try:
        matches, visible = [], []
        for i in range(pa.get_device_count()):
            dev = pa.get_device_info_by_index(i)
            name = str(dev.get("name", ""))
            api = pa.get_host_api_info_by_index(dev["hostApi"])["name"]
            chans = int(dev.get("maxInputChannels", 0))
            if chans <= 0:
                continue
            if "loopback" in name.lower():
                visible.append(f"  idx={i} api={api} chans={chans} name={name!r}")
            if api != RECORD_HOSTAPI_NAME:
                continue
            low = name.lower()
            if wanted not in low or "loopback" not in low:
                continue
            matches.append((i, name, api, chans))
        if not matches:
            raise RuntimeError(
                f"No WASAPI output-loopback device matching {RECORD_DEVICE_NAME_PART!r}.\n"
                "Visible loopback devices:\n" + "\n".join(visible)
            )
        return sorted(matches, key=lambda item: -item[3])[0]
    finally:
        pa.terminate()


class LoopbackRecorder:
    """One wav of the interface output, written beside the run CSV.

    The audio callback only hands blocks to a queue and a writer thread does the
    file I/O, so a slow disk write cannot stall the capture and drop samples.
    """

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.recording = False
        self.path = None
        self.pa = None
        self.stream = None
        self.file = None
        self.q = queue.Queue()
        self.writer = None
        self.frames = 0
        self.dropouts = 0
        self.record_channels = 0

    def _callback(self, in_data, frame_count, time_info, status):
        del time_info
        if status:
            self.dropouts += 1
        block = np.frombuffer(in_data, dtype=np.float32).reshape(-1, self.record_channels)
        if len(block) != frame_count:
            self.dropouts += 1
        self.q.put(block.copy())
        return (None, pyaudiowpatch.paContinue)

    def _drain(self):
        while True:
            block = self.q.get()
            if block is None:
                break
            self.file.write(block)
            self.frames += len(block)

    def start(self):
        if self.recording:
            return self.path
        device, name, api, channels = find_record_device()
        stamp = datetime.now().strftime("%H%M%S")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / f"loopback_{PARTICIPANT_ID}_{stamp}.wav"
        self.file = sf.SoundFile(
            self.path, mode="w", samplerate=RECORD_SAMPLERATE,
            channels=channels, subtype=RECORD_SUBTYPE,
        )
        self.q = queue.Queue()
        self.frames = 0
        self.dropouts = 0
        self.record_channels = int(channels)
        self.writer = threading.Thread(target=self._drain, daemon=True)
        self.writer.start()
        self.pa = pyaudiowpatch.PyAudio()
        self.stream = self.pa.open(
            format=pyaudiowpatch.paFloat32,
            channels=channels,
            rate=RECORD_SAMPLERATE,
            input=True,
            input_device_index=device,
            frames_per_buffer=RECORD_BLOCKSIZE,
            stream_callback=self._callback,
        )
        self.stream.start_stream()
        self.recording = True
        print(f"[record] capturing {name!r} ({api}, {channels} ch) -> {self.path}")
        return self.path

    def stop(self):
        if not self.recording:
            return None
        self.recording = False
        try:
            self.stream.stop_stream()
            self.stream.close()
        finally:
            self.stream = None
            if self.pa is not None:
                self.pa.terminate()
                self.pa = None
        self.q.put(None)
        if self.writer is not None:
            self.writer.join(timeout=10.0)
        self.file.close()
        self.file = None
        seconds = self.frames / float(RECORD_SAMPLERATE)
        note = f" | {self.dropouts} callbacks reported over/underflow" if self.dropouts else ""
        print(f"[record] {self.frames} frames, {seconds:.1f} s -> {self.path}{note}")
        self._print_routing_check()
        return self.path

    def _print_routing_check(self):
        if self.path is None:
            return
        try:
            info = sf.info(str(self.path))
            frames = int(info.frames)
            if frames <= 0:
                print("[record-check] empty wav; no routing verdict")
                return
            start = max(0, frames - int(RECORD_SAMPLERATE * 10))
            data, _sr = sf.read(str(self.path), start=start, frames=frames - start, dtype="float32", always_2d=True)
            if data.size == 0:
                print("[record-check] empty wav segment; no routing verdict")
                return
            peaks = np.max(np.abs(data), axis=0)
            front_peak = float(np.max(peaks[:2])) if len(peaks) >= 2 else 0.0
            real_peak = float(peaks[2]) if len(peaks) >= 3 else 0.0
            active = [str(i + 1) for i, peak in enumerate(peaks) if peak > 1e-5]
            active_text = ",".join(active) if active else "none"
            print(
                f"[record-check] last 10s active channels={active_text} | "
                f"front/headphone ch1-2 peak={front_peak:.6f} | real ch3 peak={real_peak:.6f}"
            )
            if front_peak <= 1e-5 and real_peak > 1e-5:
                print("[record-check] NOT rendered-virtual evidence: captured real/WASAPI ch3 but not BinSim front/headphone ch1-2.")
            elif front_peak > 1e-5:
                print("[record-check] front/headphone ch1-2 present: this recording includes the rendered-output channels.")
            else:
                print("[record-check] no clear MOTU output signal in the checked segment.")
        except BaseException as exc:
            print(f"[record-check] could not inspect wav routing: {type(exc).__name__}: {exc}")


START_REAL_STIMULUS = 1
REAL_OUTPUT_DEVICE = None
REAL_DEVICE_CHANNEL_COUNT = None
# The real-speaker baseline is derived from the fixed 0.50 calibration reference,
# not from the current HWD virtual base. The measured interface ratio came from
# calibrate_real_gain.py (2026-09-24, connected MOTU Pro Audio loopback, speech,
# identity HpEQ slot 0, angle=1/distance=125cm/condition=1):
#   VIRTUAL_GAIN=0.50 -> suggested REAL_GAIN 0.2405 -> ratio 0.4810
#   VIRTUAL_GAIN=0.30 -> suggested REAL_GAIN 0.1443 -> ratio 0.4810
# The two points agree within rounding, so this is the interface ratio for the
# current MOTU routing. It is electrical/digital matching only, not acoustic SPL.
# Re-measure if the interface, renderer route, condition, distance or reference
# HpEQ changes.
LOUDSPEAKER_DRUM_GAIN_RATIO = (0.2405 / 0.50 + 0.1443 / 0.30) / 2
# HWD selection must not move the physical loudspeaker baseline. This is the
# reference point for both Mushroom and DT770. During listening checks, t/y and
# f/g are independent manual controls so the two paths can be matched by ear.
# Keep the real-speaker baseline at the previously approved drum value even
# though the final virtual experimental base is now 0.30.
LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN = 0.50
# Legacy engineering override on top of the tracked MOTU ratio, retained only for
# controlled diagnosis. The normal reset path restores the calibrated ratio.
REAL_GAIN_TRIM = 0.0

# ACOUSTIC trim, in dB, applied on top of everything above. This is the one
# number to change when the real loudspeaker sounds louder or quieter than the
# headphones AT YOUR EARS. LOUDSPEAKER_DRUM_GAIN_RATIO already matches the two paths
# DIGITALLY (it was measured through the MOTU loopback), so do not touch it;
# what it cannot know is loudspeaker sensitivity, headphone driver sensitivity,
# and the Windows mixer.
#
# THE FORMULA, and it is the only one needed:
#     REAL_TRIM_DB = -(measured_real_dB - measured_virtual_dB)
# Measure both at the listening position with an SPL meter, same stimulus.
# If the loudspeaker reads 4 dB louder, set REAL_TRIM_DB = -4.0.
# Amplitude and dB are related by 10**(dB/20), which is what is applied below.
#
# LOCK THESE BEFORE MEASURING or the number will not survive the session:
# Windows OS master volume, the per-app volume for python.exe (100%), and the
# MOTU knobs. The REAL path leaves over WASAPI SHARED and therefore passes
# through the Windows mixer; the VIRTUAL path leaves binsim_rs.exe over ASIO
# and does NOT. That asymmetry is why the loudspeaker drifts between sessions,
# and it is invisible to this script: nothing here can read the OS volume.
# Back to 0.0 on 2026-09-23, the digitally matched point the demos ran at
# (P0002 ran at -4.0). The fixed HWD-independent baseline gives the loudspeaker
# 0.2405 linear (-12.38 dB); t/y and f/g can temporarily move the paths
# independently for an at-ear listening match. This is an operational level
# choice, not an SPL calibration.
REAL_TRIM_DB = 0.0


def compute_real_gain(virtual_gain, trim, reference_gain=None):
    # By default, scale the real speaker from the supplied reference. HWD
    # selection, startup, and r pass the fixed reference explicitly.
    ratio_reference = virtual_gain if reference_gain is None else reference_gain
    matched = ratio_reference * LOUDSPEAKER_DRUM_GAIN_RATIO + trim
    # At REAL_TRIM_DB = 0 the factor is 10**0 = 1.
    return float(np.clip(matched * (10.0 ** (REAL_TRIM_DB / 20.0)), 0.0, 1.0))


def state_real_reference_gain(state):
    """Return the active baseline for real-only trim keys."""
    if state.get("real_gain_reference_mode") == "dynamic":
        return state["virtual_gain"]
    return LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN


def fmt_gain(x):
    """A digital gain with both units, e.g. '0.500 linear (-6.02 dB)'."""
    x = float(x)
    db = f"{20.0 * math.log10(x):+.2f} dB" if x > 0 else "-inf dB"
    return f"{x:.3f} linear ({db})"


def level_table(state):
    """What BinSim and the loudspeaker get right now, per signal, both units."""
    actual_ratio = (
        state["real_gain"] / state["virtual_gain"]
        if state["virtual_gain"] > 0 else float("inf")
    )
    actual_ratio_db = (
        20.0 * math.log10(actual_ratio) if actual_ratio > 0 else float("-inf")
    )
    return "\n".join([
        f"  speech    {fmt_gain(presentation_gain(state, 'speech'))}",
        f"  sax       {fmt_gain(presentation_gain(state, 'sax'))}",
        f"  practice  {fmt_gain(presentation_gain(state, PRACTICE_SIGNAL_NAME))}",
        f"  drums     {fmt_gain(state['real_gain'])}   (loudspeaker)",
        f"  real/base {actual_ratio:.4f} linear ({actual_ratio_db:+.2f} dB)"
        f"   real speaker to current virtual base, acoustic trim {REAL_TRIM_DB:+.2f} dB",
    ])


def level_line(state):
    """One line: the headphone signal now selected and the drums, both units."""
    sig = state["virtual_stimulus"]
    return (f"headphone {sig} {fmt_gain(presentation_gain(state, sig))} | "
            f"speaker {state['real_stimulus']} {fmt_gain(state['real_gain'])}")

# Vive tracking. The demo should use the head-worn Vive Generic Tracker.
# Controller fallback is off by default because the white floor controllers
# define the room/line frame; they are not the head tracker.
USE_TRACKER = True
TRACKER_ALLOW_CONTROLLER_FALLBACK = False
TRACKER_UNIVERSE_NAME = "standing"  # this room's SteamVR seated origin isn't calibrated; standing pose is valid and the tracker's own zero-on-Enter logic makes the seated/standing choice irrelevant to the demo.
TRACKER_YAW_SIGN = 1
TRACKER_POLL_S = 0.02
TRACKER_LOG_INTERVAL_S = 0.25
TRACKER_TERMINAL_STATUS_INTERVAL_S = 0.0  # 0 disables periodic pose spam in the terminal.
PRINT_LIVE_ADDRESS_CHANGES = False  # keep terminal readable; x markers still remember transitions.
TRACKER_POSITION_LOG_THRESHOLD_M = 0.02
TRACKER_VALID_POSE_TIMEOUT_S = 20.0

# Optional translation-to-BRIR switching for measured-line databases. The current
# filters_rt.mat only has distance 0, so this stays inactive until a multi-position
# database is loaded. Nearest-distance selection gives 12.5 cm midpoint switches
# when the database positions are spaced by 25 cm.
TRACKER_ENABLE_POSITION_SWITCHING = True
TRACKER_LINE_CALIBRATION_DISTANCE_CM = 125.0
# Unit direction of the physical measured line from 125 cm toward the far mark in
# tracker-relative coordinates, for THIS room (differs from the seminar-room line,
# which ran diagonally). Averaged from two independent tracker_probe walks that
# agreed closely on direction:
#   2026-07-24 13:39 walk: far displacement x=1.5904 m, z=0.1230 m (unit x=0.997, z=0.0771)
#   2026-07-24 14:23 walk: far displacement x=1.6936 m, z=0.0754 m (unit x=0.999, z=0.0445)
TRACKER_LINE_VECTOR = {"x": 0.998, "y": 0.0, "z": 0.061}

START_CONDITION = 1
# The pre-test default is the Mushroom 12k slot when the database provides it.
# Resolved by name at startup below, so this stays 0 for older databases.
START_HP_FILTER = 0
REFUSE_ON_ADDRESS_GAP = True
PRINT_AUDIO_DEVICES = False
# Set in main() for a study session: engineering prints that are only useful in
# the demo stay off, so the operator screen shows the trial flow only.
STUDY_QUIET = False

STUDY_KEY_CARD = """KEYS  a arm | Space start | s stop | c confirm after form
      r repeat | f flag | b back | z front | p 125 cm | * status/angle
  d diagnosis | Esc quit       FLOW: a > Space > walk > s > form > c > a
      * also writes a status_check row to the current run log"""

DIAGNOSIS_KEY_CARD = """DIAGNOSIS KEYS (no forms, nothing rated)
  a next trial | Space play | s stop | 1-2 jump to part
  q/w next/previous condition
  n EQ off | h group EQ | m Mushroom EQs | e DT770 EQ
  t/y headphone -/+ | j/k speaker -/+ | l speaker reset
  r BOTH levels back to the frozen session values
  7 virtual on/off | 8 virtual signal | 9 speaker on/off | 0 speaker signal
  i u o x - + earlier demo tools
  z front/yaw | p 125 cm | * keys + angle now (saved as status_check)
  d back to study (EQ restored, LEVELS KEPT) | Esc quit"""

# In diagnosis these keys run their earlier demo controller action unchanged.
DIAGNOSIS_DEMO_KEYS = {"t", "y", "n", "m", "e", "i", "u", "o", "x", "-", "+"}


# Only one read-only plotting subprocess may run at a time.
_DIAGNOSTIC_PROCESS = None


# ----------------------------------------------------------------------------- helpers
def send_osc(path, args=None):
    osc_send(oscbuildparse.OSCMessage(path, None, [] if args is None else args), OSC_CLIENT_NAME)
    try:
        osc_process()
    except KeyboardInterrupt:
        raise
    except BaseException:
        pass


def launch_plot_diagnostic(
    mode, state, run_dir, headpose_log=None, snapshot_override=None,
    click_marker_id=None,
):
    """Launch a read-only probe using a frozen snapshot of the live address.

    Database plots are refused while either source is playing. Pause playback
    first and stand still. The tracker may keep running after launch because
    the child receives the exact angle/distance/condition snapshot printed here.
    """
    global _DIAGNOSTIC_PROCESS
    if state["virtual_playing"] or state["real_playing"]:
        print("[diagnostic] REFUSED while audio is playing. Pause virtual (1) "
              "and real (4), stand still, then press the diagnostic key again.")
        return False
    if _DIAGNOSTIC_PROCESS is not None and _DIAGNOSTIC_PROCESS.poll() is None:
        print("[diagnostic] another plot is still being generated; wait for it to finish")
        return False

    probe_script = HERE / "aar_plot_probe.py"
    if not probe_script.is_file():
        print(f"[diagnostic] missing plotting script: {probe_script}")
        return False

    snapshot = {
        "angle": int(state["angle"]),
        "distance": int(state["distance"]),
        "condition": int(state["condition"]),
        "gain": float(state["virtual_gain"]),
    }
    if snapshot_override:
        snapshot.update({
            key: snapshot_override[key]
            for key in ("angle", "distance", "condition")
            if key in snapshot_override
        })
    if mode == "rt-xfade-ab" and snapshot["condition"] == 1:
        print("[diagnostic] RT crossfade is not present in measured condition 1. "
              "Select one of the synthesized RT conditions 2..5 with c/v, then press o again.")
        return False
    output_dir = Path(run_dir) / "diagnostic_plots"
    if click_marker_id is not None:
        output_dir = output_dir / f"click_{int(click_marker_id):03d}"
    command = [
        sys.executable, str(probe_script),
        "--mode", str(mode),
        "--db", str(FILTER_MAT),
        "--out-dir", str(output_dir),
        "--gain", str(snapshot["gain"]),
        "--open",
    ]
    if mode == "run":
        if headpose_log is None:
            print("[diagnostic] no headpose log is available")
            return False
        command.extend(["--log", str(headpose_log)])
    else:
        command.extend([
            "--angle", str(snapshot["angle"]),
            "--distance", str(snapshot["distance"]),
            "--condition", str(snapshot["condition"]),
        ])

    marker_note = (
        f" for CLICK {int(click_marker_id):03d}"
        if click_marker_id is not None else ""
    )
    print(
        f"[diagnostic] launching {mode}{marker_note} with frozen snapshot "
        f"angle={snapshot['angle']} distance={snapshot['distance']} "
        f"condition={snapshot['condition']} gain={snapshot['gain']:.2f}"
    )
    print("[diagnostic] any later tracker movement cannot change this labelled plot")
    _DIAGNOSTIC_PROCESS = subprocess.Popen(command, cwd=str(HERE))
    return True


def first(v):
    a = np.atleast_1d(np.array(v).squeeze())
    return int(a[0]) if a.size else 0


def load_db_addresses():
    if not FILTER_MAT.exists():
        raise FileNotFoundError(f"RT filter database not found: {FILTER_MAT}")
    valid, conds, dists = set(), set(), set()
    try:
        m = scipy.io.loadmat(FILTER_MAT, squeeze_me=True, struct_as_record=False)
        db = np.atleast_1d(m["filter_database"])
        for e in db:
            if str(getattr(e, "type", "")) != "DS":
                continue
            angle = first(getattr(e, "ListenerOrientation", []))
            dist = first(getattr(e, "ListenerPosition", []))
            cond = first(getattr(e, "custom", []))
            valid.add((angle, dist, cond))
            conds.add(cond)
            dists.add(dist)
    except NotImplementedError:
        key_mat = FILTER_MAT.with_name(f"{FILTER_MAT.stem}_keys.mat")
        if not key_mat.exists():
            raise RuntimeError(
                f"{FILTER_MAT.name} is a MATLAB v7.3 file and cannot be read by scipy. "
                f"Missing guard sidecar: {key_mat.name}"
            )
        km = scipy.io.loadmat(key_mat, squeeze_me=True, struct_as_record=False)
        keys = np.atleast_2d(np.asarray(km["address_keys"], dtype=int))
        for angle, dist, cond in keys:
            valid.add((int(angle), int(dist), int(cond)))
            conds.add(int(cond))
            dists.add(int(dist))
        if not STUDY_QUIET:
            print(f"[guard] using address sidecar {key_mat.name}")
        # The generator writes its cond_labels into the sidecar. Every study code
        # must point at the condition it is named after, or nothing starts.
        if "cond_labels" in km:
            labels = [str(x).strip() for x in np.atleast_1d(km["cond_labels"])]
            wrong = [f"{code} -> id {db_id} is {labels[db_id - 1] if db_id <= len(labels) else 'missing'}, "
                     f"expected {STUDY_CONDITION_NAME[code]}"
                     for code, db_id in STUDY_CONDITION_DB_ID.items()
                     if db_id > len(labels) or labels[db_id - 1] != STUDY_CONDITION_NAME[code]]
            if wrong:
                raise SystemExit("[guard] the database's condition labels do not match "
                                 "the study: " + "; ".join(wrong))
            print(f"[guard] condition labels verified: " + ", ".join(
                f"{c}={STUDY_CONDITION_NAME[c]}" for c in STUDY_CONDITION_DB_ID))
        else:
            print("[guard] WARNING: this database carries no condition labels, so the "
                  "names of C1 to C6 cannot be verified against it")
    conditions = sorted(conds)
    distances = sorted(dists)
    active_ids = sorted(STUDY_CONDITION_DB_ID.values())
    unused_ids = sorted(set(conditions) - set(active_ids))
    if STUDY_QUIET:
        print(f"[db] {FILTER_MAT.name} | database IDs {conditions} | "
              f"active study: six IDs {active_ids} | "
              f"unused database IDs: {unused_ids or 'none'}")
    else:
        print(f"[guard] loaded {len(valid)} keys from {FILTER_MAT.name}")
        print(f"[guard] database IDs={conditions} | active study IDs={active_ids} | "
              f"unused database IDs={unused_ids or 'none'} | distances={distances}")
    missing = [(a, d, c) for c in conditions for d in distances
               for a in range(1, N_ANGLES + 1) if (a, d, c) not in valid]
    if missing:
        print(f"[guard] COVERAGE GAP: first missing keys {missing[:5]}")
        if REFUSE_ON_ADDRESS_GAP:
            raise RuntimeError("Filter database coverage gap. Regenerate filters before demo.")
    else:
        if not STUDY_QUIET:
            print("[guard] coverage OK")
    return valid, conditions, distances


def parse_condition_factors():
    if not GENERATOR.exists():
        return {}
    text = "\n".join(
        line for line in GENERATOR.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not line.lstrip().startswith("%")
    )
    m = re.search(r"factors\s*=\s*\[([^\]]+)\]", text)
    if not m:
        return {}
    vals = [float(x) for x in re.split(r"[,\s]+", m.group(1).strip()) if x]
    return {i + 1: v for i, v in enumerate(vals)}


def parse_condition_labels():
    """Condition id -> label as written by the generator, e.g. "RT_0.8".

    The locked conditions are named by TARGET REVERBERATION TIME IN SECONDS,
    which is how Schneiderwind et al. 2026 names them. Returns {} for the older
    generators, which have no cond_labels line; the caller then falls back to
    the factor form.
    """
    if not GENERATOR.exists():
        return {}
    text = "\n".join(
        line for line in GENERATOR.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not line.lstrip().startswith("%")
    )
    m = re.search(r"cond_labels\s*=\s*\{([^}]+)\}", text)
    if not m:
        return {}
    vals = re.findall(r"'([^']+)'", m.group(1))
    return {i + 1: v for i, v in enumerate(vals)}


def condition_label(condition, factor_map, label_map=None):
    """Human label for a condition id.

    Prefers the SECONDS label. A factor cannot identify a condition on its own:
    in the locked six-condition set, id 1 (the measured BRIR, bypassed) and
    id 4 (the synthesized unity reconstruction) are BOTH at factor 1.0 and are
    different signals, so "RT x1.00" is ambiguous between them.
    """
    label_map = label_map or {}
    if condition in label_map:
        return f"cond {condition} / {label_map[condition]}"
    id_names = {db_id: STUDY_CONDITION_NAME[code]
                for code, db_id in STUDY_CONDITION_DB_ID.items()}
    if condition in id_names:
        return f"cond {condition} / {id_names[condition]}"
    if condition in factor_map:
        return f"cond {condition} / RT x{factor_map[condition]:.2f}"
    return f"cond {condition}"


def condition_seconds_summary(condition, label_map=None):
    """Short startup label for the locked RTCORR condition sets."""
    label_map = label_map or {}
    named = label_map.get(condition, "")
    achieved_by_label = {
        # STUDY_v2 build: achieved T30 at the anchor m = 361 from the
        # 2026-09-24 calibration on the build chain (RT_TARGETS_STUDY_v2.txt).
        "measured": "measured anchor (~1.1276 s)",
        "RT_0.4": "RT_0.4 (~0.3980 s)",
        "RT_0.6": "RT_0.6 (~0.6021 s)",
        "RT_0.8": "RT_0.8 (~0.8015 s)",
        "RT_1.0": "RT_1.0 (1.0005 s)",
        "RT_1.1": "RT_1.1 synthesized unity (~1.1257 s)",
        "RT_1.4": "RT_1.4 (~1.4000 s)",
        "RT_1.6": "RT_1.6 (~1.5992 s)",
        "RT_1.8": "RT_1.8 (~1.8002 s)",
    }
    if named in achieved_by_label:
        return f"cond {condition}: {achieved_by_label[named]}"
    return f"cond {condition}"


def angle_from_yaw(yaw_deg):
    yaw = (TRACKER_YAW_SIGN * yaw_deg) % 360.0
    return int(round(yaw / ANGLE_DEG_PER_STEP)) % N_ANGLES + 1


def angle_index_to_azimuth(angle_index):
    return ((int(angle_index) - 1) * ANGLE_DEG_PER_STEP) % 360.0


def measurement_index(angle_index, distance_cm, distances):
    """Return the SOFA measurement number for the 90-angle listener line."""
    ordered = sorted(int(d) for d in distances if int(d) != 0)
    try:
        position_index = ordered.index(int(distance_cm))
    except ValueError:
        return None
    return position_index * N_ANGLES + int(angle_index)


def address_snapshot(state):
    return (
        int(state["angle"]),
        int(state["distance"]),
        int(state["condition"]),
    )


def format_address(address, distances, include_measurement=False):
    angle, distance, condition = address
    azimuth = angle_index_to_azimuth(angle)
    measurement = measurement_index(angle, distance, distances)
    measurement_text = (
        f" | m{measurement}" if include_measurement and measurement is not None
        else ""
    )
    return (
        f"a{angle:02d} ({azimuth:.0f} deg) | {distance} cm | "
        f"condition {condition}{measurement_text}"
    )


def print_demo_flow():
    """Print the short supervisor-facing QA workflow, not every engineering tool."""
    print("\n=== DEMO / CLICK QA FLOW ===")
    print("STARTUP: stand at 125 cm + face speaker + Enter/Space = full yaw + position calibration")
    print("DEMO-ONLY keys: 1 virtual | 2 stimulus | 4 real | 5 stimulus | c/v RT | t/y level")
    print("RECOVERY: z front/yaw only | p 125-cm position only | a/d manual angle fallback")
    print("CLICK QA: w record MOTU output-loopback -> x mark click (repeat 2-3x) -> pause -> i -> b -> s -> l")
    print("  i = VERIFY GROUND TRUTH: exact saved BRIR/address; condition 1 also checks source SOFA")
    print("  b = NEIGHBOURS: previous/current/next BRIR around the marked click angle")
    print("  s = SPATIAL SCAN: all 90 stored angles at the marked distance/condition")
    print("  l = RUN TIMELINE: where the marked event happened in the tracked run")
    print("  r = restore selected headphone base level + common real-speaker baseline")
    print("  t/y = virtual only | f/g = real only")
    print("Advanced RTCORR diagnostics remain available but are intentionally hidden from this main flow.\n")


def print_click_next(marker, recorder_running):
    """One short next-step prompt after a heard-problem marker is saved/selected."""
    rec = "recording ON" if recorder_running else "WARNING: recording is OFF"
    print(f"[NEXT] {rec}. Reproduce/mark the region 2-3 times if possible; then pause audio and press i.")
    print("[WHY] i checks the exact saved database address/BRIR first, before we blame synthesis or switching.")


def selected_click_marker(click_markers, selected_click_index):
    if not click_markers or selected_click_index is None:
        return None
    if not (0 <= int(selected_click_index) < len(click_markers)):
        return None
    return click_markers[int(selected_click_index)]


def adjacent_base_angle(from_angle, to_angle):
    """Base angle expected by the existing current-versus-next diagnostic."""
    from_angle = int(from_angle)
    to_angle = int(to_angle)
    if (from_angle % N_ANGLES) + 1 == to_angle:
        return from_angle
    if (to_angle % N_ANGLES) + 1 == from_angle:
        return to_angle
    return None


def wrap_angle_deg(angle):
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def wrap_angles_deg(angles):
    return np.array([wrap_angle_deg(float(a)) for a in angles], dtype=float)


def tracker_distance_from_line(tracker_data, distances):
    usable = [int(d) for d in distances if int(d) != 0]
    if not TRACKER_ENABLE_POSITION_SWITCHING or not usable:
        return None
    line_vec = np.array([
        float(TRACKER_LINE_VECTOR.get("x", 0.0)),
        float(TRACKER_LINE_VECTOR.get("y", 0.0)),
        float(TRACKER_LINE_VECTOR.get("z", 0.0)),
    ], dtype=float)
    norm = float(np.linalg.norm(line_vec))
    if norm <= 0:
        raise ValueError("TRACKER_LINE_VECTOR must not be zero")
    line_vec = line_vec / norm
    tracker_pos = np.array([
        float(tracker_data["x"]),
        float(tracker_data["y"]),
        float(tracker_data["z"]),
    ], dtype=float)
    line_progress_m = float(np.dot(tracker_pos, line_vec))
    line_pos_cm = (
        float(TRACKER_LINE_CALIBRATION_DISTANCE_CM)
        + line_progress_m * 100.0
    )
    return min(usable, key=lambda d: abs(float(d) - line_pos_cm))


def send_ds_filter(channel, angle, distance, condition, valid):
    if (angle, distance, condition) not in valid:
        print(f"[guard] BLOCKED invalid address angle={angle} distance={distance} condition={condition}")
        return False, False
    args = [channel, angle, 0, 0, distance, 0, 0, 0, 0, 0, 0, 0, 0, condition, 0, 0]
    send_osc("/pyBinSim_ds_Filter", args)

    # ---- PLOT PROBE. Uncomment ONE line to save a PNG of this pose to the
    # Desktop (~/Desktop/aar_plots/). This is the only place in the file that
    # knows the full address, so it is the right hook.
    # NOTE the renderer is closed, so its output cannot be tapped; the probe
    # reads the SAME filter row it was just told to use and, given a stimulus,
    # convolves it, which reconstructs what you hear from both inputs.
    # Reading the database takes about a second, so do NOT leave this on
    # during a tracked run: it fires on every orientation change.
    # Previous always-on debug probe, kept as history:
    # from aar_plot_probe import peek; peek(angle, distance, condition, gain=VIRTUAL_GAIN)
    # from aar_plot_probe import probe; probe(angle, distance, condition)
    # from aar_plot_probe import probe; probe(angle, distance, condition, stim=SIGNALS_DIR / "SherlockHolmesCUT48kHz_mono.wav", seconds=6)

    return True, True


def register_virtual_player(signal_path, state="pause", gain=VIRTUAL_GAIN):
    send_osc("/pyBinSimPlay", [
        str(signal_path), VIRTUAL_CHANNEL, "loop",
        VIRTUAL_PLAYER_NAME, float(gain), state,
    ])


def start_virtual_from_zero(signal_path, gain=VIRTUAL_GAIN):
    """Start the virtual signal at its first sample, not where it was paused.

    Study mode only. Every trial must begin with the same material, so the
    player is stopped and registered again rather than resumed. Verify once on
    the lab PC that the first trial and a later trial really do begin with the
    same words: that is what this call exists to guarantee.
    """
    send_osc("/pyBinSimPlayerControl", [VIRTUAL_PLAYER_NAME, "stop"])
    send_osc("/pyBinSimStopAllPlayers")
    register_virtual_player(signal_path, state="play", gain=gain)


def stop_virtual():
    """Silence the virtual signal between trials. Study mode only."""
    send_osc("/pyBinSimPlayerControl", [VIRTUAL_PLAYER_NAME, "pause"])
    send_osc("/pyBinSimStopAllPlayers")


# ----------------------------------------------------------------------------- real speaker
class RealSpeakerPlayer:
    def __init__(self, wav_path, device, output_channels, device_channels, gain):
        if not wav_path.exists():
            raise FileNotFoundError(f"real source signal not found: {wav_path}")
        data, fs = sf.read(wav_path, dtype="float32", always_2d=True)
        self.signal = np.asarray(data.mean(axis=1), dtype=np.float32)
        self.gain = float(gain)
        self.fs = int(fs)
        self.device = device
        self.output_channels = [ch - 1 for ch in output_channels]
        self.device_channels = int(device_channels)
        self.cursor = 0
        self.playing = False
        self.lock = threading.Lock()
        self.stream = sd.OutputStream(
            device=self.device,
            samplerate=self.fs,
            channels=self.device_channels,
            dtype="float32",
            blocksize=1024,
            callback=self.callback,
        )

    def load_signal(self, wav_path):
        if not wav_path.exists():
            raise FileNotFoundError(f"real source signal not found: {wav_path}")
        data, fs = sf.read(wav_path, dtype="float32", always_2d=True)
        if int(fs) != self.fs:
            raise ValueError(f"sample-rate mismatch for {wav_path.name}: {fs} != {self.fs}")
        with self.lock:
            self.signal = np.asarray(data.mean(axis=1), dtype=np.float32)
            self.cursor = 0

    def callback(self, outdata, frames, time_info, status):
        del time_info
        if status:
            print(f"[real] stream status: {status}")
        outdata.fill(0)
        with self.lock:
            if not self.playing:
                return
            idx = (np.arange(frames) + self.cursor) % len(self.signal)
            block = self.signal[idx] * self.gain
            self.cursor = int((self.cursor + frames) % len(self.signal))
        for ch in self.output_channels:
            if 0 <= ch < self.device_channels:
                outdata[:, ch] = block

    def start_stream(self):
        self.stream.start()
        print(
            f"[real] stream ready -> device {self.device}, output ch {REAL_OUTPUT_CHANNELS} "
            "(current laptop MOTU Out 1-24 endpoint -> routed to Analog 1/2 in MOTU Pro Audio Control)"
        )

    def toggle(self):
        with self.lock:
            self.playing = not self.playing
            state = self.playing
        if not STUDY_QUIET:
            print(f"[real] {'PLAY' if state else 'PAUSE'}")
        return state

    def start_from_zero(self):
        """Play from the first sample of the loop. Study mode only.

        toggle() resumes from wherever the cursor was left, which would put the
        drum loop at an arbitrary phase at the start of a trial. The study needs
        the loop to meet the virtual onset at the same point every time.
        """
        with self.lock:
            self.cursor = 0
            self.playing = True
        if not STUDY_QUIET:
            print("[real] PLAY from sample 0")
        return True

    def stop_now(self):
        """Stop and rewind. Study mode only."""
        with self.lock:
            self.playing = False
            self.cursor = 0
        if not STUDY_QUIET:
            print("[real] STOP")
        return False

    def adjust_gain(self, step):
        with self.lock:
            self.gain = float(np.clip(self.gain + step, 0.0, 1.0))
            gain = self.gain
        print(f"[real] gain={fmt_gain(gain)}")
        return gain

    def set_gain(self, value):
        with self.lock:
            self.gain = float(np.clip(value, 0.0, 1.0))
            gain = self.gain
        return gain

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except BaseException:
            pass


# ----------------------------------------------------------------------------- tracking
class OpenVRYawTracker:
    CLASS_NAMES = {
        1: "HMD",
        2: "Controller",
        3: "GenericTracker",
        4: "TrackingReference",
        5: "DisplayRedirect",
    }

    def __init__(self, required_serial=None):
        import openvr

        os.environ.setdefault("VR_LOG_PATH", str(STACK_ROOT / "openvr_logs"))
        Path(os.environ["VR_LOG_PATH"]).mkdir(exist_ok=True)
        self.openvr = openvr
        self.required_serial = str(required_serial or "").strip()
        self.vr = openvr.init(openvr.VRApplication_Other)
        self.tracking_universe = self.get_tracking_universe()
        self.device_index, self.device_class = self.find_device()
        if self.device_index is None:
            msg = "SteamVR is running, but no Vive Generic Tracker was found."
            if not TRACKER_ALLOW_CONTROLLER_FALLBACK:
                msg += " Controller fallback is disabled because the floor controllers are not the head tracker."
            raise RuntimeError(msg)

        print(
            f"[tracker] using SteamVR device {self.device_index} "
            f"({self.CLASS_NAMES.get(self.device_class, self.device_class)}) "
            f"serial={self.device_serial}"
            + (f" (required={self.required_serial})" if self.required_serial else "")
        )
        self.wait_for_initial_calibration_pose()
        zero = self.wait_for_valid_pose()
        self.zero_orientation = np.array(
            [zero["pitch"], zero["roll"], zero["yaw"]], dtype=float
        )
        self.position_reference = np.array([zero["x"], zero["y"], zero["z"]], dtype=float)
        if STUDY_QUIET:
            print("[tracker] calibrated: front + 125 cm")
        else:
            print(
                "[tracker] initial yaw + line calibration: "
                f"x={zero['x']:.3f} y={zero['y']:.3f} z={zero['z']:.3f} m | "
                f"pitch={zero['pitch']:.1f} roll={zero['roll']:.1f} yaw={zero['yaw']:.1f} deg | "
                f"line distance={TRACKER_LINE_CALIBRATION_DISTANCE_CM:.0f} cm"
            )

    def get_tracking_universe(self):
        if TRACKER_UNIVERSE_NAME.lower() == "seated":
            return self.openvr.TrackingUniverseSeated
        if TRACKER_UNIVERSE_NAME.lower() == "standing":
            return self.openvr.TrackingUniverseStanding
        raise ValueError(f"unknown TRACKER_UNIVERSE_NAME={TRACKER_UNIVERSE_NAME!r}")

    def find_device(self):
        poses = self.vr.getDeviceToAbsoluteTrackingPose(
            self.tracking_universe, 0,
            self.openvr.k_unMaxTrackedDeviceCount,
        )
        candidates = []
        connected_trackers = []
        for idx, pose in enumerate(poses):
            if not pose.bDeviceIsConnected:
                continue
            device_class = self.vr.getTrackedDeviceClass(idx)
            if device_class == self.openvr.TrackedDeviceClass_GenericTracker:
                serial = self.vr.getStringTrackedDeviceProperty(
                    idx, self.openvr.Prop_SerialNumber_String
                ).strip()
                connected_trackers.append((idx, serial))
                if self.required_serial and serial != self.required_serial:
                    continue
                candidates.append((0, idx, device_class, serial))
            elif TRACKER_ALLOW_CONTROLLER_FALLBACK and device_class == self.openvr.TrackedDeviceClass_Controller:
                serial = self.vr.getStringTrackedDeviceProperty(
                    idx, self.openvr.Prop_SerialNumber_String
                ).strip()
                if self.required_serial and serial != self.required_serial:
                    continue
                candidates.append((1, idx, device_class, serial))
        if self.required_serial and not candidates:
            found = ", ".join(
                f"{serial or '<no serial>'} (index {idx})"
                for idx, serial in connected_trackers
            ) or "none"
            raise RuntimeError(
                f"required head tracker {self.required_serial!r} is not connected; "
                f"connected Generic Trackers: {found}"
            )
        if not self.required_serial and len(connected_trackers) > 1:
            found = ", ".join(
                f"{serial or '<no serial>'} (index {idx})"
                for idx, serial in connected_trackers
            )
            raise RuntimeError(
                "more than one Generic Tracker is connected and no headset group "
                f"or --tracker-serial was supplied: {found}"
            )
        if not candidates:
            return None, None
        _, idx, device_class, serial = sorted(candidates)[0]
        self.device_serial = serial
        return idx, device_class

    def wait_for_initial_calibration_pose(self):
        print(f"[tracker] CALIBRATE: stand on {TRACKER_LINE_CALIBRATION_DISTANCE_CM:.0f} cm mark, "
              "face the speaker, press Enter")
        while True:
            if msvcrt.kbhit() and msvcrt.getch().lower() in (b"\r", b"\n", b" "):
                return
            sleep(0.02)

    @staticmethod
    def pose_to_matrix(pose):
        mat = np.zeros((3, 4), dtype=float)
        for r in range(3):
            for c in range(4):
                mat[r, c] = pose[r][c]
        return mat

    @staticmethod
    def convert_orientation(pose_mat):
        conv = np.zeros(pose_mat.shape, dtype=float)
        conv[:, 0] = pose_mat[:, 0]
        conv[:, 1] = -pose_mat[:, 2]
        conv[:, 2] = pose_mat[:, 1]
        conv[:, 3] = pose_mat[:, 3]
        return conv

    def read_pose(self):
        poses = self.vr.getDeviceToAbsoluteTrackingPose(
            self.tracking_universe, 0,
            self.openvr.k_unMaxTrackedDeviceCount,
        )
        pose = poses[self.device_index]
        if not pose.bPoseIsValid:
            raise RuntimeError("SteamVR pose is not valid yet")
        mat = self.pose_to_matrix(pose.mDeviceToAbsoluteTracking)
        mat = self.convert_orientation(mat)
        rot = mat[:, :3]
        if not np.isfinite(rot).all() or abs(np.linalg.det(rot)) < 0.1:
            raise RuntimeError("SteamVR pose is not valid yet")
        orientation = Rotation.from_matrix(rot).as_euler("xzy", degrees=True)
        return {
            "x": float(mat[0, 3]),
            "y": float(mat[1, 3]),
            "z": float(mat[2, 3]),
            "pitch": float(orientation[0]),
            "roll": float(orientation[1]),
            "yaw": float(orientation[2]),
        }

    def wait_for_valid_pose(self):
        start_t = monotonic()
        warned = False
        while True:
            try:
                return self.read_pose()
            except BaseException as exc:
                if not warned:
                    print(f"[tracker] waiting for valid tracker pose: {exc}")
                    warned = True
                if monotonic() - start_t > TRACKER_VALID_POSE_TIMEOUT_S:
                    raise RuntimeError(
                        f"No valid SteamVR pose from device {self.device_index} "
                        f"serial={self.device_serial} after "
                        f"{TRACKER_VALID_POSE_TIMEOUT_S:.0f}s. "
                        "Wake the tracker, confirm it is the working tracker, "
                        "and confirm it is mounted on the selected headphone."
                    )
                sleep(0.05)

    def get_tracking_data_single(self):
        pose = self.read_pose()
        orientation = np.array([pose["pitch"], pose["roll"], pose["yaw"]], dtype=float)
        orientation = wrap_angles_deg(orientation - self.zero_orientation)
        position = np.array([pose["x"], pose["y"], pose["z"]], dtype=float) - self.position_reference
        return {
            "x": float(position[0]),
            "y": float(position[1]),
            "z": float(position[2]),
            "pitch": float(orientation[0]),
            "roll": float(orientation[1]),
            "yaw": float(orientation[2]),
        }

    def close(self):
        try:
            self.openvr.shutdown()
        except BaseException:
            pass


def openvr_available(timeout_s=6.0):
    vr_log_path = str(STACK_ROOT / "openvr_logs")
    Path(vr_log_path).mkdir(exist_ok=True)
    universe_attr = (
        "TrackingUniverseSeated"
        if TRACKER_UNIVERSE_NAME.lower() == "seated"
        else "TrackingUniverseStanding"
    )
    code = (
        "import openvr;"
        "vr=openvr.init(openvr.VRApplication_Other);"
        f"poses=vr.getDeviceToAbsoluteTrackingPose(openvr.{universe_attr},0,openvr.k_unMaxTrackedDeviceCount);"
        "devices=[];"
        "\nfor i,p in enumerate(poses):\n"
        "    if p.bDeviceIsConnected:\n"
        "        devices.append((i,int(vr.getTrackedDeviceClass(i)),bool(p.bPoseIsValid)))\n"
        "print(devices);"
        "openvr.shutdown()"
    )
    env = dict(os.environ)
    env["VR_LOG_PATH"] = vr_log_path
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"OpenVR init timed out after {timeout_s:.0f}s while contacting SteamVR"
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "unknown OpenVR failure").strip().splitlines()[-1]
        return False, err
    return True, result.stdout.strip()


# ----------------------------------------------------------------------------- logging
def log_filter_tag() -> str:
    stem = FILTER_MAT.stem
    match = re.search(r"(safeMB\d+)", stem, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    if stem.endswith("_HpEQ_all"):
        return "HpEQ_all"
    return re.sub(r"[^A-Za-z0-9]+", "_", stem)[-40:].strip("_") or "filter"


def study_signal_file(signal_id):
    """The wav that a trial's signal code actually plays."""
    for sid, path in STIMULI:
        if sid == signal_id:
            return Path(path).name
    return ""


def study_nominal_rt(condition_name):
    """The RT the condition was BUILT for, in seconds.

    Only the synthesized conditions have one. "measured" and "direct" have no
    nominal value, and the achieved reverberation time is not stored here: it is
    a measurement on the database, made separately, never inferred by this file.
    """
    found = re.match(r"RT_([0-9.]+)$", str(condition_name))
    return found.group(1) if found else ""


class DemoLogger:
    FIELDS = [
        "timestamp_iso", "t_mono_s", "event", "virtual_rt_condition_id",
        "virtual_rt_factor", "real_source_role", "distance",
        "angle_index", "yaw_deg", "tracker_active", "virtual_playing",
        "real_playing", "real_gain", "virtual_gain", "hp_filter_id",
        "virtual_stimulus", "real_stimulus", "tracker_x_m", "tracker_y_m",
        "tracker_z_m", "tracker_pitch_deg", "tracker_roll_deg",
        "tracker_device_index", "tracker_device_serial", "tracker_device_class",
        "address_ok", "osc_sent_ok",
    ]
    HEADPOSE_FIELDS = [
        "timestamp_iso", "t_mono_s", "event", "yaw_deg", "angle_index",
        "distance", "virtual_rt_condition_id", "tracker_x_m", "tracker_y_m",
        "tracker_z_m", "tracker_pitch_deg", "tracker_roll_deg",
        "tracker_device_index", "tracker_device_serial", "tracker_device_class",
        "address_ok", "osc_sent_ok",
    ]
    CLICK_FIELDS = [
        "click_id", "timestamp_iso", "t_mono_s", "reaction_ms",
        "from_angle_index", "from_azimuth_deg", "from_distance_cm",
        "from_condition", "from_measurement",
        "to_angle_index", "to_azimuth_deg", "to_distance_cm",
        "to_condition", "to_measurement", "yaw_deg",
        "virtual_stimulus", "hp_filter_id",
    ]

    def __init__(self, run_dir: Path, run_name: str, run_reason: str):
        run_dir.mkdir(parents=True, exist_ok=True)
        headpose_dir = run_dir / "headposes"
        headpose_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = log_filter_tag()
        self.path = run_dir / f"demo_scene_{PARTICIPANT_ID}_{tag}_{stamp}.csv"
        self.meta_path = self.path.with_suffix(".meta.json")
        self.headpose_path = headpose_dir / f"headpose_{PARTICIPANT_ID}_{tag}_{stamp}.csv"
        self.click_path = run_dir / f"click_markers_{PARTICIPANT_ID}_{tag}_{stamp}.csv"
        self.run_name = run_name
        self.run_reason = run_reason
        self.f = open(self.path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()
        self.f.flush()
        self.headpose_f = open(self.headpose_path, "w", newline="", encoding="utf-8")
        self.headpose_w = csv.DictWriter(self.headpose_f, fieldnames=self.HEADPOSE_FIELDS)
        self.headpose_w.writeheader()
        self.headpose_f.flush()
        self.click_f = open(self.click_path, "w", newline="", encoding="utf-8")
        self.click_w = csv.DictWriter(self.click_f, fieldnames=self.CLICK_FIELDS)
        self.click_w.writeheader()
        self.click_f.flush()
        print(f"[log] writing -> {self.path}")
        print(f"[log] headposes -> {self.headpose_path}")
        print(f"[log] click markers -> {self.click_path}")

    def meta(self, conditions, distances, tracker_active, hp_map, target_hp_id, reference_hp_id, hp_match_map,
             tracker_serial="", tracker_required_serial=""):
        payload = {
            "participant_id": PARTICIPANT_ID,
            "hwd_device": HWD_DEVICE,
            "run_name": self.run_name,
            "run_reason": self.run_reason,
            "script": Path(__file__).name,
            "filter_database": FILTER_MAT.name,
            "conditions": conditions,
            "distances": distances,
            "hp_filter_map": hp_map,
            "hp_filter_match_map": hp_match_map,
            "target_hp_filter_id": target_hp_id,
            "target_hp_filter_name": hp_map[target_hp_id] if target_hp_id < len(hp_map) else str(target_hp_id),
            "reference_hp_filter_id_for_n": reference_hp_id,
            "reference_hp_filter_name_for_n": hp_map[reference_hp_id] if reference_hp_id < len(hp_map) else str(reference_hp_id),
            "stimuli": [{"id": sid, "file": path.name} for sid, path in STIMULI],
            "start_virtual_stimulus": STIMULI[START_VIRTUAL_STIMULUS][0],
            "start_real_stimulus": STIMULI[START_REAL_STIMULUS][0],
            "real_output_device": REAL_OUTPUT_DEVICE,
            "real_output_channels": REAL_OUTPUT_CHANNELS,
            "loudspeaker_drum_gain_ratio": LOUDSPEAKER_DRUM_GAIN_RATIO,
            "real_gain_trim": REAL_GAIN_TRIM,
            "real_trim_db": REAL_TRIM_DB,
            "real_output_hostapi": (None if REAL_OUTPUT_DEVICE is None else sd.query_hostapis(sd.query_devices(REAL_OUTPUT_DEVICE)["hostapi"])["name"]),
            "real_output_device_name": (None if REAL_OUTPUT_DEVICE is None else sd.query_devices(REAL_OUTPUT_DEVICE)["name"]),
            "tracker_active": tracker_active,
            "tracker_serial": tracker_serial,
            "tracker_required_serial": tracker_required_serial,
            "tracker_universe": TRACKER_UNIVERSE_NAME,
            "tracker_allow_controller_fallback": TRACKER_ALLOW_CONTROLLER_FALLBACK,
            "tracker_line_vector": TRACKER_LINE_VECTOR,
            "tracker_line_calibration_distance_cm": TRACKER_LINE_CALIBRATION_DISTANCE_CM,
            "tracker_position_switching": TRACKER_ENABLE_POSITION_SWITCHING,
            "tracker_controls": {
                "initial_calibration": (
                    "Enter/Space at tracker_line_calibration_distance_cm while facing front; sets yaw and line position"
                ),
                "z": "yaw/front zero only",
                "p": "position-only fallback at tracker_line_calibration_distance_cm; not part of normal protocol",
                "*": "print and save the current angle/distance status",
                "x": "append a numbered heard-click marker without pausing audio",
                "-": "select previous heard-click marker",
                "+": "select next heard-click marker",
                "b": "plot neighbours around selected click angle; current angle when no marker exists",
                "w": "start/stop MOTU output-loopback recording into the run folder",
            },
            "headpose_log": str(self.headpose_path),
            "click_marker_log": str(self.click_path),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        self.meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[log] meta -> {self.meta_path}")

    def row(self, event, state, factor_map=None, address_ok=True, osc_sent_ok=True):
        factor_map = factor_map or {}
        self.w.writerow({
            "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
            "t_mono_s": f"{monotonic():.3f}",
            "event": event,
            "virtual_rt_condition_id": state["condition"],
            "virtual_rt_factor": factor_map.get(state["condition"], ""),
            "real_source_role": "dry_reference_no_rt_condition",
            "distance": state["distance"],
            "angle_index": state["angle"],
            "yaw_deg": f"{state['yaw']:.1f}",
            "tracker_active": state["tracker_active"],
            "virtual_playing": state["virtual_playing"],
            "real_playing": state["real_playing"],
            "real_gain": f"{state['real_gain']:.2f}",
            "virtual_gain": f"{state['virtual_gain']:.2f}",
            "hp_filter_id": state["hp"],
            "virtual_stimulus": state["virtual_stimulus"],
            "real_stimulus": state["real_stimulus"],
            "tracker_x_m": f"{state['tracker_x']:.3f}",
            "tracker_y_m": f"{state['tracker_y']:.3f}",
            "tracker_z_m": f"{state['tracker_z']:.3f}",
            "tracker_pitch_deg": f"{state['tracker_pitch']:.1f}",
            "tracker_roll_deg": f"{state['tracker_roll']:.1f}",
            "tracker_device_index": state["tracker_device_index"],
            "tracker_device_serial": state["tracker_device_serial"],
            "tracker_device_class": state["tracker_device_class"],
            "address_ok": address_ok,
            "osc_sent_ok": osc_sent_ok,
        })
        self.f.flush()

    def headpose_row(self, event, state, address_ok=True, osc_sent_ok=True):
        self.headpose_w.writerow({
            "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
            "t_mono_s": f"{monotonic():.3f}",
            "event": event,
            "yaw_deg": f"{state['yaw']:.1f}",
            "angle_index": state["angle"],
            "distance": state["distance"],
            "virtual_rt_condition_id": state["condition"],
            "tracker_x_m": f"{state['tracker_x']:.3f}",
            "tracker_y_m": f"{state['tracker_y']:.3f}",
            "tracker_z_m": f"{state['tracker_z']:.3f}",
            "tracker_pitch_deg": f"{state['tracker_pitch']:.1f}",
            "tracker_roll_deg": f"{state['tracker_roll']:.1f}",
            "tracker_device_index": state["tracker_device_index"],
            "tracker_device_serial": state["tracker_device_serial"],
            "tracker_device_class": state["tracker_device_class"],
            "address_ok": address_ok,
            "osc_sent_ok": osc_sent_ok,
        })
        self.headpose_f.flush()

    def click_marker(self, marker, state, distances):
        from_address = marker["from"]
        to_address = marker["to"]
        self.click_w.writerow({
            "click_id": marker["id"],
            "timestamp_iso": marker["timestamp_iso"],
            "t_mono_s": f"{marker['marked_t']:.3f}",
            "reaction_ms": f"{marker['reaction_s'] * 1000.0:.1f}",
            "from_angle_index": from_address[0],
            "from_azimuth_deg": f"{angle_index_to_azimuth(from_address[0]):.0f}",
            "from_distance_cm": from_address[1],
            "from_condition": from_address[2],
            "from_measurement": measurement_index(from_address[0], from_address[1], distances),
            "to_angle_index": to_address[0],
            "to_azimuth_deg": f"{angle_index_to_azimuth(to_address[0]):.0f}",
            "to_distance_cm": to_address[1],
            "to_condition": to_address[2],
            "to_measurement": measurement_index(to_address[0], to_address[1], distances),
            "yaw_deg": f"{state['yaw']:.1f}",
            "virtual_stimulus": state["virtual_stimulus"],
            "hp_filter_id": state["hp"],
        })
        self.click_f.flush()

    def close(self):
        self.f.close()
        self.headpose_f.close()
        self.click_f.close()


class StudyRunner:
    """Follows one participant's stored trial order. Study mode only.

    It owns no rendering of its own. It sets the same state the demo keys set,
    then the normal loop sends it. Every trial event is appended to a per
    participant CSV, so a restart resumes where the log stopped and the trial
    identity cannot drift.

    One trial is one walk of the whole line with one condition, one virtual
    signal and the distractor either off or on. Its state machine:

        armed    condition and both signals set, everything silent
        lead     the cue was given. In a distractor trial the drums are running.
                 The virtual signal is due at t_cue + TRIAL_LEAD_S
        running  the virtual signal sounds, with the drums if this trial has them
        stopped  both silenced in the same action, the participant rates

    The lead is identical with and without the distractor, so the only thing
    that differs between the two states is whether the drums sound.
    """

    FIELDS = [
        "timestamp_iso", "t_mono_s", "event",
        "participant", "session_id", "session_type", "group", "device",
        "trial", "block", "position_in_block",
        "attempt", "attempt_id", "attempt_status", "repeat_reason",
        "rated_attempt_id",
        "planned_signal", "planned_distractor", "planned_real_source",
        "planned_condition_code", "planned_condition", "planned_condition_db_id",
        "rendered_condition_id", "rendered_virtual_signal",
        "rendered_virtual_playing", "rendered_real_playing",
        "rendered_real_stimulus",
        "lead_s", "t_cue_mono_s", "t_virtual_onset_mono_s", "measured_lead_s",
        "hp_filter_id", "hp_filter_name", "orders_file",
        # What was actually set at the moment of the event. The head angle is
        # the one the renderer was addressed with, not a nominal value.
        "yaw_deg", "angle_index", "azimuth_deg", "distance_cm",
        "tracker_active", "virtual_gain", "real_gain",
        "signal_file", "nominal_rt_s", "recalibration",
    ]

    def __init__(self, participant, sequence_path, conditions, hp_map,
                 session_type, session_id=None, start_trial=None):
        self.participant = participant
        self.session_type = str(session_type).strip().lower()
        if self.session_type not in STUDY_SESSION_TYPES:
            raise SystemExit(
                f"[study] unknown session type {self.session_type!r}. "
                f"Known types: {list(STUDY_SESSION_TYPES)}."
            )
        self.sequence_path = Path(sequence_path)
        self.group = None                      # set by _load, from the order file
        self.rows = self._load(conditions)
        self.device = STUDY_GROUP_DEVICE[self.group]
        self.signal_order = ("speech_first" if self.rows[0]["signal"] == "speech"
                             else "sax_first")
        self.hp_id = self._resolve_hp(hp_map)
        self.hp_name = hp_map[self.hp_id] if self.hp_id < len(hp_map) else str(self.hp_id)
        self.n_blocks = len({r["block"] for r in self.rows})
        self.index = 0
        self.started = False
        self.phase = "idle"
        self.pending_onset_t = None
        self.t_cue = None

        # Every playback of a trial is an attempt with its own id. The rated one
        # is the attempt the operator confirms; nothing is inferred from a stop.
        self.session_id = session_id or (
            f"{participant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        self.attempt = 0                       # attempt number within this trial
        self.attempt_id = ""
        self.attempt_status = ""
        self.repeat_reason = ""
        self.attempts = {}                     # trial number -> attempts so far
        self.rated = {}                        # trial number -> confirmed attempt id
        self.flagged = {}                      # trial number -> why it needs review
        # Diagnosis: free listening for the supervisor. Nothing played in it is an
        # attempt, so no form opens and the merge never sees it.
        self.diagnosis = False
        self._saved_position = (0, False)
        # The last recalibration, carried on every row until the next one, so a
        # row can never be read without knowing which reference it was under.
        self.last_recalibration = ""

        log_dir = STUDY_LOG_DIRS[self.session_type]
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"study_{participant}.csv"
        is_new = not self.log_path.exists()
        self.f = open(self.log_path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if is_new:
            self.w.writeheader()
            self.f.flush()

        self._write_manifest()

        resume_at = self._resume_point()
        if start_trial is not None:
            resume_at = int(start_trial)
        if resume_at > 1:
            # resume_at may be len(rows) + 1, which means the participant is done.
            self.index = min(resume_at - 1, len(self.rows))
            if self.finished:
                print(f"[study] {participant} already done ({len(self.rows)} trials). Esc = quit")
            else:
                print(f"[study] RESUME at trial {self.index + 1}/{len(self.rows)}")

    def _write_manifest(self):
        """What this session was run WITH, written once, beside the log.

        A later change to the database, the order file or this script cannot
        silently change how an existing session is read, because the size, the
        time and the fingerprint of each of them are recorded here. The database
        itself is fingerprinted by path, size and modification time rather than
        by a hash: it is several gigabytes and hashing it would delay a session.
        """
        def stamp(path, with_hash=False):
            path = Path(path)
            if not path.exists():
                return {"path": str(path), "exists": False}
            out = {"path": str(path), "exists": True,
                   "bytes": path.stat().st_size,
                   "modified": datetime.fromtimestamp(
                       path.stat().st_mtime).isoformat(timespec="seconds")}
            if with_hash:
                digest = hashlib.sha256()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(chunk)
                out["sha256"] = digest.hexdigest()
            return out

        manifest = {
            "participant": self.participant,
            "session_id": self.session_id,
            "session_type": self.session_type,
            "group": self.group,
            "device": self.device,
            "written": datetime.now().isoformat(timespec="seconds"),
            "trial_lead_s": TRIAL_LEAD_S,
            "controller": stamp(Path(__file__), with_hash=True),
            "orders_file": stamp(self.sequence_path, with_hash=True),
            "database": stamp(globals().get("FILTER_MAT", "")),
            "headphone_filter": {"id": self.hp_id, "name": self.hp_name},
            "conditions": {
                r["condition_db_id"]: {
                    "code": r["condition_code"],
                    "name": r["condition"],
                    "nominal_rt_s": study_nominal_rt(r["condition"]),
                } for r in self.rows},
            "signals": {sid: stamp(path, with_hash=True)
                        for sid, path in STIMULI
                        if sid in {r["signal"] for r in self.rows}
                        or sid == STUDY_DISTRACTOR_SOURCE},
            "gains": {"virtual_gain": study_virtual_gain(self.device),
                      "real_gain_trim": REAL_GAIN_TRIM,
                      "real_trim_db": REAL_TRIM_DB,
                      "signal_gain_db": dict(SIGNAL_GAIN_DB)},
            "achieved_rt": "not stored here. It is measured on the database "
                           "itself and reported with the database, never "
                           "inferred by the controller.",
        }
        self.manifest_path = self.log_path.with_name(
            f"session_{self.session_id}.manifest.json")
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[study] manifest -> {self.manifest_path.name}")

    def recalibrated(self, state, real, kind, before, after):
        """Record a recalibration, and never let it slip into a rated attempt.

        A reference that moves while a trial is playing makes that playback
        unrepeatable, so the attempt is aborted with its reason and has to be
        repeated as a new attempt. A confirmed trial is never touched.
        """
        aborted = False
        if self.phase in ("lead", "running"):
            self.stop(state, real, aborted=True,
                      reason=f"{kind} recalibrated during playback")
            aborted = True
        self.last_recalibration = (
            f"{kind} at {datetime.now().isoformat(timespec='seconds')}: "
            f"{before} -> {after}")
        r = self.current
        if r is not None:
            self._write("recalibrated", state, r)
        print(f"[study] RECALIBRATED {kind}: {before} -> {after}")
        if aborted:
            print("[study] the attempt that was playing is aborted. r = repeat it")
        return "study_recalibrated"

    # ---------------------------------------------------------------- loading
    def _load(self, conditions):
        """Read the approved order file and translate its codes.

        The file is the frozen record of what this participant is assigned. It
        holds codes, not machine addresses: C1 to C6, S1 and S2, on and off. This
        is the only place those become a database condition id and a signal file,
        and every translated row is checked against the loaded database before a
        participant sits down.
        """
        with self.sequence_path.open(newline="", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
        expected_columns = {"participant_id", "group", "trial", "block",
                            "stimulus", "distractor", "condition"}
        missing = expected_columns.difference(all_rows[0] if all_rows else {})
        if missing:
            raise SystemExit(
                f"[study] {self.sequence_path} is missing the columns "
                f"{sorted(missing)}. This is not the approved order file."
            )
        raw = [r for r in all_rows
               if r["participant_id"].strip().upper() == self.participant]
        if not raw:
            raise SystemExit(
                f"[study] participant {self.participant!r} is not in "
                f"{self.sequence_path}. Available: "
                + ", ".join(sorted({r["participant_id"] for r in all_rows})[:8]) + " ..."
            )
        raw.sort(key=lambda r: int(r["trial"]))
        if len(raw) != STUDY_RUNS_PER_PARTICIPANT:
            raise SystemExit(
                f"[study] {self.participant} has {len(raw)} trials, expected "
                f"{STUDY_RUNS_PER_PARTICIPANT}. Refusing to run a broken order file."
            )
        if [int(r["trial"]) for r in raw] != list(range(1, len(raw) + 1)):
            raise SystemExit(
                f"[study] {self.participant} trial numbers are not 1..{len(raw)}. "
                "Refusing to run a broken order file."
            )

        groups = {r["group"].strip().upper() for r in raw}
        if len(groups) != 1:
            raise SystemExit(
                f"[study] {self.participant} has more than one group in the order "
                f"file: {sorted(groups)}."
            )
        self.group = groups.pop()
        if self.group not in STUDY_GROUP_DEVICE:
            raise SystemExit(
                f"[study] group {self.group!r} has no headphone. "
                f"Known groups: {sorted(STUDY_GROUP_DEVICE)}."
            )

        # A practice session uses the order file only for the group, because the
        # headphone must be the one this participant will wear. What it plays is
        # the fixed familiarization sequence, never a rated trial.
        if self.session_type == "practice":
            return self._practice_rows(conditions)

        stim_ids = {sid for sid, _ in STIMULI}
        rows = []
        for r in raw:
            trial = int(r["trial"])
            block = int(r["block"])
            code = r["condition"].strip().upper()
            stimulus_code = r["stimulus"].strip().upper()
            distractor = r["distractor"].strip().lower()

            if code not in STUDY_CONDITION_DB_ID:
                raise SystemExit(
                    f"[study] trial {trial} has condition code {code!r}, which is "
                    f"not one of {sorted(STUDY_CONDITION_DB_ID)}."
                )
            if stimulus_code not in STUDY_STIMULUS_ID:
                raise SystemExit(
                    f"[study] trial {trial} has stimulus code {stimulus_code!r}, "
                    f"which is not one of {sorted(STUDY_STIMULUS_ID)}."
                )
            if distractor not in ("on", "off"):
                raise SystemExit(
                    f"[study] trial {trial} has distractor {distractor!r}, "
                    "expected on or off."
                )
            want_on = block == 2
            if (distractor == "on") != want_on:
                raise SystemExit(
                    f"[study] trial {trial} is in part {block} with distractor "
                    f"{distractor}. The settled design has the distractor off in "
                    "part 1 and on in part 2."
                )

            db_id = STUDY_CONDITION_DB_ID[code]
            if db_id not in conditions:
                raise SystemExit(
                    f"[study] trial {trial} wants condition {db_id} "
                    f"({code} {STUDY_CONDITION_NAME[code]}), which this database "
                    f"does not have. Database has {conditions}."
                )
            signal = STUDY_STIMULUS_ID[stimulus_code]
            if signal not in stim_ids:
                raise SystemExit(
                    f"[study] trial {trial} wants virtual signal {signal!r}, "
                    f"which is not in STIMULI {sorted(stim_ids)}."
                )
            real_source = STUDY_DISTRACTOR_SOURCE if distractor == "on" else "none"
            if distractor == "on" and real_source not in stim_ids:
                raise SystemExit(
                    f"[study] the distractor source {real_source!r} is not in "
                    f"STIMULI {sorted(stim_ids)}."
                )

            rows.append({
                "trial": str(trial),
                "block": str(block),
                "position_in_block": str((trial - 1) % TRIALS_PER_STUDY_BLOCK + 1),
                "group": self.group,
                "signal": signal,
                "stimulus_code": stimulus_code,
                "distractor": distractor,
                "real_source": real_source,
                "condition_code": code,
                "condition": STUDY_CONDITION_NAME[code],
                "condition_db_id": str(db_id),
            })
        return rows

    def _practice_rows(self, conditions):
        """The two familiarization examples, settled 2026-09-16.

        Same excerpt both times, through the frontal virtual source, first the
        0.4 s condition and then the 1.8 s condition. No distractor, no rated
        trial, and nothing here reaches the study data.
        """
        stim_ids = {sid for sid, _ in STIMULI}
        if PRACTICE_SIGNAL_NAME not in stim_ids:
            raise SystemExit(
                f"[study] the practice signal {PRACTICE_SIGNAL_NAME!r} is not in "
                f"STIMULI {sorted(stim_ids)}."
            )
        if not PRACTICE_SIGNAL_FILE.exists():
            print(f"[study] MISSING practice file: {PRACTICE_SIGNAL_FILE}")
        rows = []
        for i, ex in enumerate(PRACTICE_EXAMPLES, start=1):
            code = ex["condition_code"]
            db_id = STUDY_CONDITION_DB_ID[code]
            if db_id not in conditions:
                raise SystemExit(
                    f"[study] practice example {ex['example']} wants condition "
                    f"{db_id} ({code} {STUDY_CONDITION_NAME[code]}), which this "
                    f"database does not have. Database has {conditions}."
                )
            rows.append({
                "trial": str(i),
                "block": "0",
                "position_in_block": str(i),
                "group": self.group,
                "signal": PRACTICE_SIGNAL_NAME,
                "stimulus_code": "PRACTICE",
                "distractor": "off",
                "real_source": "none",
                "condition_code": code,
                "condition": STUDY_CONDITION_NAME[code],
                "condition_db_id": str(db_id),
                "note": ex["note"],
            })
        return rows

    def _resolve_hp(self, hp_map):
        wanted = STUDY_DEVICE_HP_NAMES.get(self.device)
        if not wanted:
            raise SystemExit(
                f"[study] unknown device group {self.device!r}. "
                f"Known groups: {sorted(STUDY_DEVICE_HP_NAMES)}"
            )
        lowered = [str(n).strip().lower() for n in hp_map]
        for name in wanted:
            if name in lowered:
                return lowered.index(name)
        for name in wanted:                      # prefix fallback, e.g. dt770_le_16ohm_v2
            for i, n in enumerate(lowered):
                if n.startswith(name):
                    return i
        raise SystemExit(
            f"[study] no HpEQ slot for device {self.device!r} in this database. "
            f"Looked for {wanted}, found {list(hp_map)}."
        )

    def _resume_point(self):
        """Trial to start at, from the existing log. 1 if there is none.

        A trial counts as done only when the operator CONFIRMED which attempt the
        participant rated. Reaching stop is not enough: an interrupted or
        unconfirmed trial is presented again rather than skipped. Confirmed
        attempts are also read back here, so a resumed session knows what is
        already rated.
        """
        if not self.log_path.exists():
            return 1
        try:
            with self.log_path.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("participant", "").strip().upper() != self.participant:
                        continue
                    if self.session_id and r.get("session_id") != self.session_id:
                        continue
                    if r.get("event") != "trial_rated_confirmed":
                        continue
                    self.rated[int(r["trial"])] = r.get("rated_attempt_id", "")
        except BaseException as exc:
            print(f"[study] log unreadable, start at trial 1: {exc}")
            self.rated = {}
            return 1
        return (max(self.rated) + 1) if self.rated else 1

    # ---------------------------------------------------------------- running
    @property
    def current(self):
        return self.rows[self.index] if 0 <= self.index < len(self.rows) else None

    @property
    def finished(self):
        return self.index >= len(self.rows)

    def angle_line(self, state):
        if not state:
            return ""
        angle = int(state.get("angle", 1))
        yaw = float(state.get("yaw", 0.0))
        azimuth = angle_index_to_azimuth(angle)
        distance = int(state.get("distance", 0))
        return f"a{angle:02d} {azimuth:.0f} deg (yaw {yaw:+.1f}), {distance} cm"

    def status_line(self, state=None):
        """Operator status for the current trial."""
        if self.finished:
            return (f"[study] all {len(self.rows)} trials done, "
                    f"{len(self.rated)} confirmed. Esc = quit")
        r = self.current
        return (f"[study] T{r['trial']}/{len(self.rows)} | P{r['block']} "
                f"{r['position_in_block']}/{TRIALS_PER_STUDY_BLOCK} | {r['signal']} | "
                f"drums {r['distractor']} | cond {r['condition_db_id']} {r['condition']} | "
                f"att {self.attempt} | {self.phase}"
                + (" | DIAGNOSIS" if self.diagnosis else ""))

    def detail_line(self):
        """Experimenter only. Never show this while a participant can see it."""
        r = self.current
        if r is None:
            return "[study] no current trial"
        rated = self.rated.get(int(r["trial"]), "not confirmed")
        return (f"[study detail] condition {r['condition_db_id']} "
                f"{r['condition_code']} {r['condition']} | virtual {r['signal']} | "
                f"real {r['real_source']} ({r['distractor']}) | "
                f"attempt {self.attempt_id or 'none'} | rated {rated}")

    def apply(self, state, real, event="trial_armed"):
        """Arm the current trial: set everything, sound nothing.

        Returns (virtual_stim_idx, real_stim_idx) so the caller keeps its own
        indices in step with the 2 and 5 keys.
        """
        r = self.current
        if r is None:
            return None
        if self.phase in ("lead", "running"):
            print("[study] a trial is running. Press s to stop it first.")
            return None

        # A new presentation of this trial. Every presentation is an attempt with
        # its own id, and the id is what a form answer is matched to later.
        trial_no = int(r["trial"])
        if not self.diagnosis:
            self.attempts[trial_no] = self.attempts.get(trial_no, 0) + 1
            self.attempt = self.attempts[trial_no]
            self.attempt_id = f"{self.session_id}_t{trial_no}_a{self.attempt}"
            self.attempt_status = "armed"

        state["condition"] = int(r["condition_db_id"])

        # Arming is silent. Both sources are stopped and rewound here, so the
        # trial can only begin at the cue, with both signals at sample 0.
        stop_virtual()
        state["virtual_playing"] = False
        state["real_playing"] = real.stop_now()

        v_idx = [sid for sid, _ in STIMULI].index(r["signal"])
        state["virtual_stimulus"] = STIMULI[v_idx][0]
        register_virtual_player(
            STIMULI[v_idx][1],
            state="pause",
            gain=presentation_gain(state, r["signal"]),
        )

        r_idx = None
        if r["distractor"] == "on":
            r_idx = [sid for sid, _ in STIMULI].index(r["real_source"])
            state["real_stimulus"] = STIMULI[r_idx][0]
            real.load_signal(STIMULI[r_idx][1])

        self.started = True
        self.phase = "armed"
        self.pending_onset_t = None
        self.t_cue = None
        self._write(event, state, r)
        if (event == "trial_armed" and self.session_type != "practice"
                and not self.diagnosis
                and str(r.get("block")) == "2"
                and str(r.get("position_in_block")) == "1" and self.attempt == 1):
            print("=" * 60)
            print("  BREAK ~3 min. Read the drum sentence. Then Space.")
            print("=" * 60)
        print(self.status_line(state))
        print(f"[study levels] {level_line(state)}")
        print('[study] ARMED, silent. Participant on start mark, say "Start" -> Space')
        return v_idx, r_idx

    def cue(self, state, real):
        """Begin the trial: drums now, virtual signal after the lead."""
        r = self.current
        if r is None:
            print(self.status_line(state))
            return None
        if self.phase != "armed":
            if self.phase in ("lead", "running"):
                print("[study] already playing. s = stop")
            else:
                print("[study] nothing armed. a = arm")
            return None

        self.t_cue = monotonic()
        self.pending_onset_t = self.t_cue + TRIAL_LEAD_S
        self.phase = "lead"
        self.attempt_status = "lead"
        if r["distractor"] == "on":
            state["real_playing"] = real.start_from_zero()
        self._write("trial_cue", state, r)
        print(f"[study] START T{r['trial']} | cond {r['condition_db_id']} {r['condition']} | "
              f"{self.angle_line(state)} | virtual in {TRIAL_LEAD_S:.0f} s"
              + (" (drums on)" if r["distractor"] == "on" else ""))
        print(f"[study levels] {level_line(state)}")
        return True

    def service(self, state):
        """Called every loop pass. Starts the virtual signal when the lead ends.

        Returns an event name when something happened, otherwise None. The main
        loop polls every TRACKER_POLL_S, so the lead is accurate to about one
        poll period and the achieved value is logged as measured_lead_s.
        """
        if self.pending_onset_t is None or self.phase != "lead":
            return None
        now = monotonic()
        if now < self.pending_onset_t:
            return None
        r = self.current
        v_idx = [sid for sid, _ in STIMULI].index(r["signal"])
        start_virtual_from_zero(STIMULI[v_idx][1], gain=presentation_gain(state, r["signal"]))
        state["virtual_playing"] = True
        self.phase = "running"
        self.attempt_status = "running"
        self.pending_onset_t = None
        self._write("trial_virtual_onset", state, r, t_onset=now)
        print(f"[study] VIRTUAL ON (lead {now - self.t_cue:.2f} s). Walk. End of walk -> s")
        print(f"[study levels] {level_line(state)}")
        return "study_trial_virtual_onset"

    def stop(self, state, real, aborted=False, reason=""):
        """End the trial. Both sources stop in the same action.

        A stop is NOT a rating. It only ends a playback: the attempt becomes
        completed if the virtual signal had started and the walk was finished, or
        aborted if it was cut short. Which attempt the participant actually rated
        is settled by confirm_rated, never here.
        """
        r = self.current
        if r is None:
            return None
        if self.phase not in ("lead", "running"):
            print("[study] nothing playing.")
            return None
        was_running = self.phase == "running"
        stop_virtual()
        state["virtual_playing"] = False
        state["real_playing"] = real.stop_now()
        self.phase = "stopped"
        self.pending_onset_t = None
        if aborted or not was_running:
            self.attempt_status = "aborted"
            self.repeat_reason = reason or ("stopped during the lead"
                                            if not was_running else "aborted by the operator")
        else:
            self.attempt_status = "completed"
        self._write("trial_stop", state, r)
        if self.diagnosis:
            print(f"[study] STOPPED T{r['trial']} (diagnosis, no form)")
        elif self.attempt_status == "completed":
            print(f"[study] STOPPED T{r['trial']} att {self.attempt}. "
                  f"Tablet page 'Trial {r['trial']}' -> c")
        else:
            print(f"[study] ABORTED T{r['trial']} att {self.attempt} ({self.repeat_reason})"
                  + ("" if reason == "diagnosis started" else ". r = repeat"))
        return "study_trial_stop"

    def confirm_rated(self, state, note=""):
        """The operator states which attempt the participant rated.

        This is the only thing that closes a trial. It is refused unless the
        attempt actually completed, so an interrupted playback can never become
        the rated presentation.
        """
        r = self.current
        if r is None:
            print("[study] no trial to confirm.")
            return None
        if self.phase in ("lead", "running"):
            print("[study] still playing. s = stop first")
            return None
        if self.attempt_status != "completed":
            print(f"[study] T{r['trial']} att {self.attempt} is "
                  f"{self.attempt_status or 'not played'}, cannot confirm. "
                  "Space = play | r = repeat")
            return None
        trial_no = int(r["trial"])
        already = self.rated.get(trial_no)
        if already:
            print(f"[study] T{trial_no} was confirmed before; replaced by "
                  f"{self.attempt_id} (merge flags it)")
        self.rated[trial_no] = self.attempt_id
        self.attempt_status = "rated"
        self.repeat_reason = note
        self._write("trial_rated_confirmed", state, r)
        print(f"[study] CONFIRMED T{trial_no} ({self.attempt_id}). a = next")
        return "study_trial_rated_confirmed"

    def flag_unclear(self, state, reason="operator flagged, rated attempt unclear"):
        """Mark this trial for review instead of guessing which attempt was rated."""
        r = self.current
        if r is None:
            return None
        if self.phase in ("lead", "running"):
            print("[study] still playing. s = stop first")
            return None
        self.flagged[int(r["trial"])] = reason
        self.repeat_reason = reason
        self._write("trial_flagged_for_review", state, r)
        print(f"[study] FLAGGED T{r['trial']}: {reason}. a = next")
        return "study_trial_flagged"

    def next_trial(self, state, real):
        if self.phase in ("lead", "running"):
            print("[study] still playing. s = stop first")
            return None
        if self.started and self.current is not None and not self.diagnosis:
            trial_no = int(self.current["trial"])
            if trial_no not in self.rated and trial_no not in self.flagged:
                print(f"[study] T{trial_no} not closed. c confirm | r repeat | f flag")
                return None
        if self.started:
            self.index += 1
        if self.finished:
            self.phase = "idle"
            print(self.status_line(state))
            return None
        return self.apply(state, real, event="trial_armed")

    def previous_trial(self, state, real):
        """Step back one trial WITHOUT inventing a new trial identity."""
        if self.phase in ("lead", "running"):
            print("[study] still playing. s = stop first")
            return None
        if self.index == 0:
            print("[study] already at trial 1")
            return None
        self.index -= 1
        print("[study] BACK one trial (new attempt, merge flags it)")
        return self.apply(state, real, event="trial_back")

    def repeat_trial(self, state, real, reason=""):
        """Present this trial again. The reason is kept with the new attempt."""
        self.repeat_reason = reason or "repeated by the operator"
        return self.apply(state, real, event="trial_repeat")

    def jump_to_block(self, state, real, block):
        """Jump to the first trial of a block for operator recovery/testing."""
        if self.phase in ("lead", "running"):
            print("[study] still playing. s = stop first")
            return None
        # A trial that is only armed was never heard, so leaving it is safe. A
        # trial that was played must be confirmed, repeated or flagged first.
        if (self.started and self.current is not None and self.phase != "armed"
                and not self.diagnosis):
            trial_no = int(self.current["trial"])
            if trial_no not in self.rated and trial_no not in self.flagged:
                print(f"[study] T{trial_no} not closed. c confirm | r repeat | f flag, then jump")
                return None
        for idx, row in enumerate(self.rows):
            if str(row["block"]) == str(block):
                self.index = idx
                self.phase = "idle"
                applied = self.apply(state, real, event=f"trial_jump_block_{block}")
                if applied is not None:
                    print(f"[study] JUMPED to block {block} (T{row['trial']})")
                return applied
        print(f"[study] no block {block} in this session")
        return None

    def enter_diagnosis(self, state, real):
        """Leave the rated flow for free listening. A playing trial is aborted."""
        if self.phase in ("lead", "running"):
            self.stop(state, real, aborted=True, reason="diagnosis started")
        self._saved_position = (self.index, self.started)
        self.diagnosis = True
        r = self.current or (self.rows[-1] if self.rows else None)
        if r is not None:
            self._write("diagnosis_start", state, r)
        at = f"T{r['trial']}" if r is not None else "end"
        print("=" * 60)
        print(f"  DIAGNOSIS ON (study paused at {at}). No forms. d = back")
        print("=" * 60)

    def exit_diagnosis(self, state, real):
        """Back to the rated flow at the trial where it was left.

        Anything that was playing stops. A trial that was not closed is armed
        again as a new attempt; a closed trial stays closed and a moves on.
        """
        stop_virtual()
        state["virtual_playing"] = False
        state["real_playing"] = real.stop_now()
        r = self.current or (self.rows[-1] if self.rows else None)
        if r is not None:
            self._write("diagnosis_end", state, r)
        self.diagnosis = False
        self.index, self.started = self._saved_position
        self.pending_onset_t = None
        self.t_cue = None
        self.phase = "idle"
        print("=" * 60)
        print("  DIAGNOSIS OFF, back to study")
        print("=" * 60)
        r = self.current
        if r is None or not self.started:
            print(self.status_line(state))
            if r is not None:
                print("[study] a = arm")
            return None
        trial_no = int(r["trial"])
        if trial_no in self.rated or trial_no in self.flagged:
            self.attempt_status = "rated" if trial_no in self.rated else "flagged"
            print(self.status_line(state))
            print(f"[study] T{trial_no} already closed. a = next")
            return None
        self.repeat_reason = "armed again after diagnosis"
        return self.apply(state, real, event="trial_rearmed_after_diagnosis")

    def _write(self, event, state, r, t_onset=None):
        diag = self.diagnosis
        if diag and not event.startswith("diagnosis"):
            event = "diagnosis_" + event
        self.w.writerow({
            "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
            "t_mono_s": f"{monotonic():.3f}",
            "event": event,
            "participant": self.participant,
            "session_id": self.session_id,
            "session_type": self.session_type,
            "group": self.group,
            "device": self.device,
            "trial": r["trial"],
            "block": r["block"],
            "position_in_block": r["position_in_block"],
            "attempt": "" if diag else self.attempt,
            "attempt_id": "" if diag else self.attempt_id,
            "attempt_status": "diagnosis" if diag else self.attempt_status,
            "repeat_reason": "" if diag else self.repeat_reason,
            "rated_attempt_id": self.rated.get(int(r["trial"]), ""),
            "planned_signal": r["signal"],
            "planned_distractor": r["distractor"],
            "planned_real_source": r["real_source"],
            "planned_condition_code": r["condition_code"],
            "planned_condition": r["condition"],
            "planned_condition_db_id": r["condition_db_id"],
            "orders_file": self.sequence_path.name,
            "rendered_condition_id": state["condition"],
            "rendered_virtual_signal": state["virtual_stimulus"],
            "rendered_virtual_playing": state["virtual_playing"],
            "rendered_real_playing": state["real_playing"],
            "rendered_real_stimulus": state["real_stimulus"],
            "lead_s": f"{TRIAL_LEAD_S:.3f}",
            "t_cue_mono_s": f"{self.t_cue:.3f}" if self.t_cue is not None else "",
            "t_virtual_onset_mono_s": f"{t_onset:.3f}" if t_onset is not None else "",
            "measured_lead_s": (f"{t_onset - self.t_cue:.3f}"
                                if t_onset is not None and self.t_cue is not None else ""),
            "hp_filter_id": state["hp"],
            "hp_filter_name": self.hp_name,
            "yaw_deg": f"{float(state.get('yaw', 0.0)):+.1f}",
            "angle_index": int(state.get("angle", 1)),
            "azimuth_deg": f"{angle_index_to_azimuth(int(state.get('angle', 1))):.1f}",
            "distance_cm": int(state.get("distance", 0)),
            "tracker_active": bool(state.get("tracker_active", False)),
            "virtual_gain": f"{float(state.get('virtual_gain', 0.0)):.3f}",
            "real_gain": f"{float(state.get('real_gain', 0.0)):.3f}",
            "signal_file": study_signal_file(r["signal"]),
            "nominal_rt_s": study_nominal_rt(r["condition"]),
            "recalibration": self.last_recalibration,
        })
        self.f.flush()

    def close(self):
        try:
            self.f.close()
        except BaseException:
            pass


def study_participant_progress(participant, session_type):
    """How many trials of this participant have a CONFIRMED rated attempt.

    Stopped is not done. Only the operator's confirmation counts, so an
    interrupted or unconfirmed trial still shows as outstanding.
    """
    log = STUDY_LOG_DIRS[session_type] / f"study_{participant}.csv"
    if not log.exists():
        return 0
    try:
        with log.open(newline="", encoding="utf-8") as f:
            done = [
                int(r["trial"]) for r in csv.DictReader(f)
                if r.get("event") == "trial_rated_confirmed"
            ]
        return max(done) if done else 0
    except BaseException:
        return 0


def interactive_study_setup(sequence_path):
    """Ask, in order: session type, run reason, run name, participant.

    Returns (run_reason, run_name, participant, session_type). Nothing is
    rendered yet, so a wrong answer here costs nothing but a restart.

    The headphone is NOT asked for. The order file assigns the group, the group
    decides the headphone, and the operator is told which one to fit.
    """
    with sequence_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    roster = sorted({r["participant_id"] for r in rows})
    groups = {r["participant_id"]: r["group"] for r in rows}

    print("\n" + "=" * 72)
    print("PRE-TEST STUDY SETUP")
    print("=" * 72)
    print(f"order file: {sequence_path}")
    print(f"{len(roster)} approved participants, "
          f"{STUDY_RUNS_PER_PARTICIPANT} trials each")

    print("\n1. What kind of session is this?")
    for i, t in enumerate(STUDY_SESSION_TYPES, start=1):
        note = {
            "production": "a real participant of the study",
            "mock": "a rehearsal. Its data never enters the analysis",
            "practice": "familiarization only",
        }[t]
        print(f"   {i}. {t}  ({note})")
    while True:
        choice = input(f"   choose 1 to {len(STUDY_SESSION_TYPES)}: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(STUDY_SESSION_TYPES):
            session_type = STUDY_SESSION_TYPES[int(choice) - 1]
            break
        print("   not a valid choice")

    run_reason = input("\n2. Run reason: ").strip() or f"pretest_{session_type}"
    run_name = input("3. Run name: ").strip() or "session"

    print(f"\n4. Which participant?  ({session_type} session)")
    for pid in roster:
        done = study_participant_progress(pid, session_type)
        if done == 0:
            status = "not started"
        elif done >= STUDY_RUNS_PER_PARTICIPANT:
            status = "COMPLETE, do not reuse"
        else:
            status = (f"part done, {done} of {STUDY_RUNS_PER_PARTICIPANT} confirmed, "
                      f"would resume at trial {done + 1}")
        print(f"   {pid}  {groups[pid]}  {STUDY_GROUP_DEVICE[groups[pid]]:<9} {status}")
    while True:
        pid = input("   participant: ").strip().upper()
        if pid in roster:
            break
        print(f"   {pid!r} is not in the approved order file. "
              "A production session can only run an approved ID.")

    print("=" * 72)
    return run_reason, run_name, pid, session_type


def print_trial_plan(study):
    """The whole session, printed once, for the OPERATOR.

    It carries the condition names, so the operator can check that what the
    system plays is what the approved order assigns. The participant must not
    see this screen.
    """
    print("\n" + "=" * 60)
    print(f"PLAN {study.participant} | {study.session_type} | {study.group} {study.device} | "
          f"session {study.session_id}")
    print("OPERATOR ONLY, participant must not see")
    print(f"{'trial':>6} {'blk':>4} {'signal':<8} {'drums':<6} {'code':<5} {'condition':<9}")
    print("-" * 60)
    last_block = None
    for r in study.rows:
        if last_block is not None and r["block"] != last_block:
            print("-" * 60)
            if r["block"] == "2":
                print("  BREAK ~3 min, before drum block")
                print("-" * 60)
        last_block = r["block"]
        trial_no = int(r["trial"])
        if trial_no in study.rated:
            mark = "ok"
        elif trial_no in study.flagged:
            mark = "!!"
        elif trial_no == (study.index + 1):
            mark = ">>"
        else:
            mark = "  "
        print(f"{mark}{r['trial']:>4} {r['block']:>4} "
              f"{r['signal']:<8} {r['distractor']:<6} "
              f"{r['condition_code']:<5} {r['condition']:<9}")
    print("=" * 60)
    print(">> next | ok confirmed | !! flagged")
    print("=" * 60)


def resolve_study_sequence_path(explicit=None):
    """The approved order file. Explicit path, then AAR_STUDY_ORDERS, then the
    frozen default. There is no search and no silent second choice."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"[study] order file not found: {p}")
        return p
    forced = os.environ.get("AAR_STUDY_ORDERS", "").strip()
    if forced:
        p = Path(forced)
        if not p.exists():
            raise SystemExit(f"[study] AAR_STUDY_ORDERS points at a missing file: {p}")
        return p
    if STUDY_ORDERS_DEFAULT.exists():
        return STUDY_ORDERS_DEFAULT
    raise SystemExit(
        "[study] the approved order file was not found at\n  "
        + str(STUDY_ORDERS_DEFAULT)
        + "\nPass --sequences PATH."
    )


def init_tracker(required_serial=None):
    if not USE_TRACKER:
        return None
    try:
        available, detail = openvr_available()
        if not available:
            raise RuntimeError(detail)
        if not STUDY_QUIET:
            print(f"[tracker] OpenVR probe OK; connected devices={detail}")
            print("[tracker] starting SteamVR yaw tracker.")
        return OpenVRYawTracker(required_serial=required_serial)
    except BaseException as exc:
        if required_serial:
            print(
                f"[tracker] REQUIRED tracker {required_serial} could not be selected: "
                f"{type(exc).__name__}: {exc}"
            )
            print(
                "[tracker] startup cannot continue: wake the required Vive Tracker, "
                "confirm it is paired and visible in SteamVR as a Generic Tracker, "
                "then start a new session. Tracker fallback remains disabled."
            )
            raise
        if STUDY_QUIET:
            print(f"[tracker] NOT AVAILABLE ({type(exc).__name__}). Angle stays front.")
        else:
            print(f"[tracker] unavailable, using a/d manual rotation: {type(exc).__name__}: {exc!r}")
        return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the AAR MOTU M4 demo controller")
    parser.add_argument("--run-reason", default=None, help="non-interactive run reason")
    parser.add_argument("--run-name", default=None, help="non-interactive run name")
    parser.add_argument(
        "--no-tracker",
        action="store_true",
        help="deprecated: rejected because tracker-based testing is mandatory",
    )
    parser.add_argument(
        "--tracker-serial",
        default=None,
        help="select one head-worn Vive Tracker by persistent serial; official "
             "G1/G2 study sessions select this automatically",
    )
    parser.add_argument(
        "--study",
        action="store_true",
        help="STUDY RUN MODE with the interactive setup: run reason, run name, "
             "headphone group, participant. This is how a real session is started.",
    )
    parser.add_argument(
        "--participant",
        default=None,
        help="participant ID, e.g. P0007. Also enables study mode, skipping the "
             "interactive setup. Use it to resume an interrupted session. "
             "Needs --session-type as well, so a rehearsal can never be logged "
             "as a real participant.",
    )
    parser.add_argument(
        "--session-type",
        default=None,
        choices=list(STUDY_SESSION_TYPES),
        help="production, mock or practice. Required with --participant, asked "
             "for by the interactive setup otherwise. It decides which log "
             "folder the session is written to.",
    )
    parser.add_argument(
        "--orders",
        "--sequences",
        dest="orders",
        default=None,
        help="path to the approved order file. Study mode only. Defaults to the "
             "approved orders_P0001-P0036.csv, or AAR_STUDY_ORDERS.",
    )
    parser.add_argument(
        "--database",
        default=None,
        help="path to the official study filter database (.mat). REQUIRED for a "
             "production session; there is no fallback to an older database.",
    )
    parser.add_argument(
        "--start-trial",
        type=int,
        default=None,
        help="force the first trial number. Study mode only. Without it the trial "
             "after the last stopped one in the participant's study log is used.",
    )
    parser.add_argument(
        "--with-practice",
        action="store_true",
        help="mock or production only: run the two familiarization examples first, "
             "then ask before trial 1, in this same process (one tracker calibration).",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="session id to write into the study log. Study mode only. The master "
             "script passes its own id so it can match the log rows; without it "
             "the controller makes one from the participant and the clock.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    global REAL_OUTPUT_DEVICE, REAL_DEVICE_CHANNEL_COUNT, PARTICIPANT_ID, HWD_DEVICE
    global FILTER_MAT, STUDY_QUIET
    args = parse_args(argv)
    study_mode = args.study or args.participant is not None
    STUDY_QUIET = study_mode
    if args.no_tracker:
        raise SystemExit(
            "[tracker] --no-tracker is disabled: the tracker is mandatory for "
            "both demo and study runs."
        )
    if not study_mode and os.environ.get("AAR_QUIET_CONFIRMED") != "1":
        print("\nBEFORE THE DEMO")
        print("  In Windows Control Panel > Sound > Sounds, select Sound Scheme: No Sounds.")
        print("  Also disable notification banners / Do not disturb if they are enabled on this PC.")
        print("  Keep the MOTU study output itself at its calibrated, unmuted level.")
        input("  Press Enter only after checking this; otherwise close the run: ")
    study_sequence_path = resolve_study_sequence_path(args.orders) if study_mode else None
    study_setup = None
    study_session_type = None
    if args.study and args.participant is None:
        study_setup = interactive_study_setup(study_sequence_path)
        PARTICIPANT_ID = study_setup[2]
        study_session_type = study_setup[3]
    elif args.participant is not None:
        PARTICIPANT_ID = args.participant.strip().upper()
        if args.session_type is None:
            raise SystemExit(
                "[study] --participant needs --session-type as well, so a "
                "rehearsal can never be written into the production logs. "
                f"Choose one of {list(STUDY_SESSION_TYPES)}."
            )
        study_session_type = args.session_type

    # The database a participant hears must be named, never inherited from the
    # demo default and never guessed. A production session refuses to start
    # without one.
    if args.database:
        chosen_db = Path(args.database)
        if not chosen_db.exists():
            raise SystemExit(f"[study] --database not found: {chosen_db}")
        FILTER_MAT = chosen_db.resolve()
    elif study_session_type == "production":
        if not os.environ.get("AAR_FILTER_MAT", "").strip():
            raise SystemExit(
                "[study] a production session needs the official study database. "
                "Pass --database <path to the .mat>, or set AAR_FILTER_MAT. "
                "This controller will not fall back to the demo database "
                f"({DEFAULT_FILTER_MAT})."
            )
        print(f"[study] filter database from AAR_FILTER_MAT -> {FILTER_MAT}")
    elif study_mode:
        print(f"[study] no --database: demo database {FILTER_MAT.name}")
    if PRINT_AUDIO_DEVICES:
        print("[demo] audio devices visible to sounddevice:")
        print(sd.query_devices())
    try:
        REAL_OUTPUT_DEVICE, REAL_DEVICE_CHANNEL_COUNT = find_motu_device()
    except BaseException:
        print("[audio] sounddevice output devices visible right now:")
        for i, dev in enumerate(sd.query_devices()):
            chans = int(dev["max_output_channels"])
            if chans <= 0:
                continue
            api = sd.query_hostapis()[dev["hostapi"]]["name"]
            print(f"  idx={i} api={api} chans={chans} name={dev['name']!r}")
        raise
    if study_setup is not None:
        run_reason, run_name = study_setup[0], study_setup[1]
    elif study_mode:
        # Resuming non-interactively. No typing in front of a participant.
        run_reason = args.run_reason if args.run_reason is not None else "pretest_study"
        run_name = args.run_name if args.run_name is not None else PARTICIPANT_ID
    else:
        run_reason = args.run_reason if args.run_reason is not None else input("Run reason: ").strip()
        run_name = args.run_name if args.run_name is not None else input("Run name: ").strip()
    run_reason_slug = slugify_log_part(run_reason, "reason")
    run_name_slug = slugify_log_part(run_name, "run")
    day_dir = LOG_DIR / datetime.now().strftime("%Y%m%d")
    run_dir = day_dir / run_reason_slug / f"{run_name_slug}_{datetime.now().strftime('%H%M%S')}"
    valid, conditions, distances = load_db_addresses()
    factor_map = parse_condition_factors()
    label_map = parse_condition_labels()
    cond_idx = conditions.index(START_CONDITION) if START_CONDITION in conditions else 0
    hp_map = load_hp_map()
    hp_match_map = load_hp_match_map()
    mushroom_cycle_hp_ids, dt770_hp_id = find_hp_slots(hp_map)
    if study_mode:
        target_hp_id = mushroom_cycle_hp_ids[0] if mushroom_cycle_hp_ids else choose_hp_target(hp_map, hp_match_map)
    else:
        print("\n[hp] Select the headphone for this demo before audio starts:")
        if mushroom_cycle_hp_ids:
            print(f"  1 = Mushroom ({hp_map[mushroom_cycle_hp_ids[0]]})")
        else:
            print("  1 = Mushroom (not available in this database)")
        if dt770_hp_id is not None:
            print(f"  2 = DT770 ({hp_map[dt770_hp_id]})")
        else:
            print("  2 = DT770 (not available in this database)")
        while True:
            choice = input("  Enter 1 or 2: ").strip()
            if choice == "1" and mushroom_cycle_hp_ids:
                target_hp_id = mushroom_cycle_hp_ids[0]
                break
            if choice == "2" and dt770_hp_id is not None:
                target_hp_id = dt770_hp_id
                break
            print("  Invalid or unavailable choice; enter 1 or 2.")
        print(f"[hp] demo selection: slot {target_hp_id} -> {hp_map[target_hp_id]}")
    reference_hp_id = 0

    study = None
    # Familiarization first, in this process, when the master asks for it. The
    # study runner replaces the practice runner after the operator says ready.
    practice_first = (study_mode and args.with_practice
                      and study_session_type in ("mock", "production"))
    if study_mode:
        study = StudyRunner(
            PARTICIPANT_ID,
            study_sequence_path,
            conditions,
            hp_map,
            "practice" if practice_first else study_session_type,
            session_id=args.session_id,
            start_trial=None if practice_first else args.start_trial,
        )
        HWD_DEVICE = study.device
        # The group comes from the approved order file, so the headphone is not a
        # choice. Say loudly which one has to go on the participant's head.
        print("")
        print("=" * 60)
        print(f"  {PARTICIPANT_ID} | {study.session_type.upper()} | {len(study.rows)} trials")
        print(f"  FIT HEADPHONE: {study.device.upper()}  (group {study.group}, "
              f"EQ {study.hp_name})")
        print("=" * 60)
        print(f"[study] log {study.log_path}")
        target_hp_id = study.hp_id
    # The group's start gain in a session, VIRTUAL_GAIN in the demo. The real
    # speaker starts from the common Mushroom reference, independent of HWD.
    session_virtual_gain = (
        study_virtual_gain(study.device)
        if study is not None
        else study_virtual_gain(demo_virtual_device_for_hp(target_hp_id, hp_map, dt770_hp_id))
    )

    required_tracker_serial = args.tracker_serial
    if required_tracker_serial is None and study is not None:
        required_tracker_serial = STUDY_GROUP_TRACKER_SERIAL.get(study.group)
    if not study_mode:
        print(
            f"[tracker] demo tracker selection="
            f"{required_tracker_serial if required_tracker_serial else 'automatic (connected Generic Tracker)'}"
        )
    tracker = init_tracker(required_tracker_serial)
    tracker_active = tracker is not None
    if tracker is None:
        print(
            "[tracker] REQUIRED: no valid Generic Tracker is active; "
            "audio/testing cannot start."
        )
        raise RuntimeError(
            "Tracker is mandatory for both demo and study runs. "
            "Wake a valid Vive Generic Tracker in SteamVR and start again."
        )
    tracker_device_index = tracker.device_index if tracker is not None else ""
    tracker_device_serial = tracker.device_serial if tracker is not None else ""
    tracker_device_class = (
        tracker.CLASS_NAMES.get(tracker.device_class, tracker.device_class)
        if tracker is not None else ""
    )
    virtual_stim_idx = START_VIRTUAL_STIMULUS
    real_stim_idx = START_REAL_STIMULUS
    real = RealSpeakerPlayer(
        STIMULI[real_stim_idx][1], REAL_OUTPUT_DEVICE, REAL_OUTPUT_CHANNELS,
        REAL_DEVICE_CHANNEL_COUNT,
        compute_real_gain(session_virtual_gain, REAL_GAIN_TRIM,
                          LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN),
    )
    log = DemoLogger(run_dir, run_name, run_reason)
    recorder = LoopbackRecorder(run_dir)
    log.meta(
        conditions, distances, tracker_active, hp_map, target_hp_id,
        reference_hp_id, hp_match_map,
        tracker_serial=tracker_device_serial,
        tracker_required_serial=required_tracker_serial or "",
    )

    osc_startup()
    osc_udp_client(OSC_ADDRESS, OSC_PORT, OSC_CLIENT_NAME)
    register_virtual_player(
        STIMULI[virtual_stim_idx][1],
        gain=presentation_gain({"virtual_gain": session_virtual_gain}, STIMULI[virtual_stim_idx][0]),
    )
    real.start_stream()

    state = {
        "condition": conditions[cond_idx],
        "distance": distances[0],
        "angle": 1,
        "yaw": 0.0,
        "tracker_active": tracker_active,
        "tracker_x": 0.0,
        "tracker_y": 0.0,
        "tracker_z": 0.0,
        "tracker_pitch": 0.0,
        "tracker_roll": 0.0,
        "tracker_device_index": tracker_device_index,
        "tracker_device_serial": tracker_device_serial,
        "tracker_device_class": tracker_device_class,
        "virtual_playing": False,
        "real_playing": False,
        "real_gain": compute_real_gain(session_virtual_gain, REAL_GAIN_TRIM,
                                       LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN),
        "real_gain_trim": REAL_GAIN_TRIM,
        "real_gain_reference_mode": "baseline",
        "virtual_gain": session_virtual_gain,
        "virtual_stimulus": STIMULI[virtual_stim_idx][0],
        "real_stimulus": STIMULI[real_stim_idx][0],
        "hp": target_hp_id,
    }

    last_address = address_snapshot(state)
    recent_transitions = []
    click_markers = []
    selected_click_index = None
    pretest_default_hp_id = None
    mushroom_cycle_index = (
        mushroom_cycle_hp_ids.index(state["hp"])
        if state["hp"] in mushroom_cycle_hp_ids else -1
    )
    send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
    if not STUDY_QUIET:
        print(f"[hp] active demo filter: slot {state['hp']} -> {hp_map[state['hp']]}")

    def announce(runner):
        """Plan, keys and the first step, for familiarization and for the study."""
        print_trial_plan(runner)
        print(STUDY_KEY_CARD)
        print(f"[study] levels for {runner.device.upper()} (digital gain, not SPL):")
        print(level_table(state))
        if REAL_OUTPUT_DEVICE is None:
            print("[study] WARNING: no speaker output device")
        elif "WDM-KS" not in sd.query_hostapis(sd.query_devices(REAL_OUTPUT_DEVICE)["hostapi"])["name"]:
            print("[study] WARNING: speaker on WASAPI, Windows mixer in chain")
        what = "example" if runner.session_type == "practice" else "trial"
        print(f"[study] READY. a = arm {what} "
              f"{runner.index + 1 if not runner.finished else '-'}")
        print(f"[study] {what}: a > Space > walk > s > form page > c")

    if study is not None:
        if practice_first:
            print("\n[study] FAMILIARIZATION: 2 examples, then the study")
        announce(study)
    if study is None:
        print("\nAAR HpEQ demo ready.")
        print_demo_flow()
        print("Controls: r = restore HWD base + common real baseline | t/y = virtual only | f/g = real only | -/+ = select saved click | q = quit")
    if study is None:
        print(f"Virtual source: {condition_label(state['condition'], factor_map, label_map)}")
        print(f"Stimuli: virtual={state['virtual_stimulus']} | real={state['real_stimulus']}")
        reference_hp_name = hp_map[reference_hp_id] if reference_hp_id < len(hp_map) else str(reference_hp_id)
        print(f"HP filter: id {state['hp']} -> {hp_map[state['hp']] if state['hp'] < len(hp_map) else state['hp']}")
        print(f"Selected demo EQ: id {state['hp']} -> {hp_map[state['hp']]}")
        print("Press n for identity/reference id 0")
        print(f"Selected HP reference for n: id {reference_hp_id} -> {reference_hp_name}")
        print(f"Real speaker: dry H2505 reference, no RT condition | real_gain={fmt_gain(state['real_gain'])} | virtual_gain={fmt_gain(state['virtual_gain'])}")
        print("RT conditions:")
        condition_names = {
            db_id: f"{code} = {name}"
            for code, db_id in STUDY_CONDITION_DB_ID.items()
            for name in [STUDY_CONDITION_NAME[code]]
        }
        for cond in conditions:
            print(f"  {condition_names.get(cond, f'cond {cond} = unused database ID')}"
                  f" | {condition_seconds_summary(cond, label_map)}")
        # ONE-OFF level-match evidence block. Printed once at startup and never
        # again, so it cannot clutter the run. Everything here is computed from the
        # live constants, so it cannot go stale the way a comment can.
        if REAL_OUTPUT_DEVICE is None:
            _api, _dev = "none", "no real output device selected"
        else:
            _api = sd.query_hostapis(sd.query_devices(REAL_OUTPUT_DEVICE)["hostapi"])["name"]
            _dev = sd.query_devices(REAL_OUTPUT_DEVICE)["name"]
        _ratio_db = (20.0 * math.log10(LOUDSPEAKER_DRUM_GAIN_RATIO)
                     if LOUDSPEAKER_DRUM_GAIN_RATIO > 0 else float("-inf"))
        print("")
        print("LEVEL MATCH between the two sources, printed once:")
        print(f"  virtual reference VIRTUAL_GAIN = {fmt_gain(VIRTUAL_GAIN)}   -> binsim_rs.exe, MOTU Out 1-2 over ASIO (mixer bypassed)")
        print(f"  selected HWD virtual base = {fmt_gain(state['virtual_gain'])}"
              f" ({DT770_FILTER_OFFSET_DB:+.2f} dB correction for DT770)")
        print(f"  real     REAL_GAIN    = {fmt_gain(state['real_gain'])}   -> {_dev}, {_api}"
              + ("  (mixer bypassed)" if "WDM-KS" in _api else "  !! WASAPI fallback: the Windows mixer IS in the chain"))
        print(f"           = (LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN "
              f"{LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN:.3f} x "
              f"LOUDSPEAKER_DRUM_GAIN_RATIO {LOUDSPEAKER_DRUM_GAIN_RATIO:.4f} "
              f"+ trim {REAL_GAIN_TRIM:+.2f})"
              f" x 10^(REAL_TRIM_DB {REAL_TRIM_DB:+.1f} dB / 20)")
        print(f"  ratio    real/virtual = {LOUDSPEAKER_DRUM_GAIN_RATIO:.4f} "
              f"= {_ratio_db:+.2f} dB, measured through the MOTU loopback 2026-09-24")
        print(f"  trim     REAL_TRIM_DB = {REAL_TRIM_DB:+.1f} dB"
              + ("  (NOT yet calibrated: no at-ear measurement has been made)" if REAL_TRIM_DB == 0.0 else "  (from an at-ear measurement)"))
        print("  per signal, what BinSim and the loudspeaker get:")
        print(level_table(state))
        print("  HWD switching/r keeps the common real baseline; t / y change virtual only for ear matching.")
        print("  f / g change real only for ear matching; r restores both baselines.")
        if tracker_active:
            print(
                "[tracker] periodic head poses are written to the headpose CSV; "
                "terminal prints are limited to actions and errors."
            )
    log.row("session_start", state, factor_map=factor_map)

    try:
        running = True
        switch_to_study = False
        if study is not None and study.session_type == "practice" and study.finished:
            if practice_first:
                switch_to_study = True           # familiarization already done
            else:
                running = False                  # already done, nothing to present
        last_tracker_log_t = monotonic()
        last_tracker_print_t = monotonic()
        while running:
            changed = None
            tracker_changed = False
            if switch_to_study:
                # Same process, same tracker calibration, same headphone and EQ.
                switch_to_study = False
                practice_first = False
                study.close()
                study = StudyRunner(
                    PARTICIPANT_ID, study_sequence_path, conditions, hp_map,
                    study_session_type, session_id=args.session_id,
                    start_trial=args.start_trial,
                )
                first = study.index + 1 if not study.finished else "-"
                while True:
                    ready = input(
                        f"[study] Ready for the study? Begin trial {first} [y/n] "
                    ).strip().lower()
                    if ready == "y":
                        break
                    if ready == "n":
                        raise SystemExit(
                            "[study] study start cancelled by operator; "
                            "no study trials were started"
                        )
                    print("[study] enter y to begin or n to cancel")
                state["hp"] = study.hp_id
                send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
                # Tell the master before waiting for the operator's ready
                # answer, so it can open the detailed study Form first.
                log.row("study_start_after_familiarization", state,
                        factor_map=factor_map)
                changed = None
                announce(study)
            if study is not None:
                # The lead is timed here, not by the operator. This is the
                # only thing in the loop that can start the virtual signal.
                due = study.service(state)
                if due is not None:
                    changed = due
            if tracker is not None:
                try:
                    prev_angle = state["angle"]
                    prev_distance = state["distance"]
                    prev_pos = np.array(
                        [state["tracker_x"], state["tracker_y"], state["tracker_z"]],
                        dtype=float,
                    )
                    data = tracker.get_tracking_data_single()
                    state["yaw"] = float(data["yaw"])
                    state["tracker_x"] = float(data["x"])
                    state["tracker_y"] = float(data["y"])
                    state["tracker_z"] = float(data["z"])
                    state["tracker_pitch"] = float(data["pitch"])
                    state["tracker_roll"] = float(data["roll"])
                    state["angle"] = angle_from_yaw(state["yaw"])
                    tracked_distance = tracker_distance_from_line(data, distances)
                    if tracked_distance is not None:
                        state["distance"] = tracked_distance
                    pos = np.array(
                        [state["tracker_x"], state["tracker_y"], state["tracker_z"]],
                        dtype=float,
                    )
                    tracker_changed = (
                        state["angle"] != prev_angle
                        or state["distance"] != prev_distance
                        or np.linalg.norm(pos - prev_pos) >= TRACKER_POSITION_LOG_THRESHOLD_M
                    )
                except BaseException as exc:
                    print(f"[tracker] read failed, keeping last angle: {exc}")

            current_address = address_snapshot(state)
            if current_address != last_address:
                transition = {
                    "from": last_address,
                    "to": current_address,
                    "changed_t": monotonic(),
                }
                recent_transitions.append(transition)
                if len(recent_transitions) > 200:
                    del recent_transitions[:-200]
                if PRINT_LIVE_ADDRESS_CHANGES:
                    print(
                        f"[LIVE] {format_address(last_address, distances, True)} -> "
                        f"{format_address(current_address, distances, True)}"
                    )
                last_address = current_address

            if msvcrt.kbhit():
                raw = msvcrt.getch()
                if raw in (b"\x00", b"\xe0"):
                    # Arrow and function keys send two bytes. Drop both, so an
                    # arrow can never act as a letter key.
                    msvcrt.getch()
                    raw = b""
                ch = raw.decode(errors="ignore").lower()
                # In a session the controller has two key sets. STUDY: the rated
                # flow only. DIAGNOSIS (d): free listening, no forms; a few keys run
                # their earlier demo action unchanged (DIAGNOSIS_DEMO_KEYS).
                study_handles = (
                    study is not None and ch not in ("", "\r", "\n")
                    and not (study.diagnosis and ch in DIAGNOSIS_DEMO_KEYS)
                )
                if ch in ("", "\r", "\n"):
                    pass
                elif study_handles:
                    applied = None
                    if ch == "\x1b":
                        # Esc ends a session. q and w are the condition keys in
                        # diagnosis, so quitting has its own key.
                        running = False
                        changed = "session_stop"
                    elif ch == "d":
                        if not study.diagnosis:
                            study.enter_diagnosis(state, real)
                            print(DIAGNOSIS_KEY_CARD)
                            changed = "diagnosis_start"
                        else:
                            # Back to the study: the group EQ is restored, the LEVELS
                            # set in diagnosis are KEPT (his ruling 2026-09-24). Every
                            # later log row records virtual_gain and real_gain, so a
                            # changed level stays traceable. r in diagnosis resets them.
                            state["hp"] = study.hp_id
                            send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
                            register_virtual_player(STIMULI[virtual_stim_idx][1], state="pause",
                                                    gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]))
                            kept = (abs(state["virtual_gain"] - session_virtual_gain) > 1e-9
                                    or state["real_gain_trim"] != REAL_GAIN_TRIM)
                            print(f"[study] restored: EQ {study.hp_name} | levels "
                                  + ("KEPT FROM DIAGNOSIS, not the frozen values (d then r resets)"
                                     if kept else "at the frozen values"))
                            print(level_table(state))
                            applied = study.exit_diagnosis(state, real)
                            changed = "diagnosis_end"
                    elif ch == "*":
                        print(DIAGNOSIS_KEY_CARD if study.diagnosis else STUDY_KEY_CARD)
                        print(study.status_line(state))
                        print(f"[study] now: {study.angle_line(state)}")
                        changed = "status_check"
                    elif ch == "z":
                        before = study.angle_line(state)
                        if tracker is not None and hasattr(tracker, "wait_for_valid_pose"):
                            zero = tracker.wait_for_valid_pose()
                            tracker.zero_orientation = np.array(
                                [zero["pitch"], zero["roll"], zero["yaw"]], dtype=float
                            )
                            state["yaw"] = 0.0
                            state["tracker_pitch"] = 0.0
                            state["tracker_roll"] = 0.0
                            state["angle"] = 1
                            changed = study.recalibrated(state, real, "front (z)",
                                                         before, study.angle_line(state))
                        else:
                            state["angle"] = 1
                            state["yaw"] = 0.0
                            changed = study.recalibrated(
                                state, real, "front (z, no tracker)",
                                before, study.angle_line(state))
                    elif ch == "p":
                        before = study.angle_line(state)
                        if tracker is not None and hasattr(tracker, "wait_for_valid_pose"):
                            zero = tracker.wait_for_valid_pose()
                            tracker.position_reference = np.array(
                                [zero["x"], zero["y"], zero["z"]], dtype=float
                            )
                            state["tracker_x"] = 0.0
                            state["tracker_y"] = 0.0
                            state["tracker_z"] = 0.0
                            calibrated_distance = min(
                                [int(d) for d in distances if int(d) != 0],
                                key=lambda d: abs(float(d) - TRACKER_LINE_CALIBRATION_DISTANCE_CM),
                            )
                            state["distance"] = calibrated_distance
                            changed = study.recalibrated(
                                state, real, f"position (p, {calibrated_distance} cm)",
                                before, study.angle_line(state))
                        else:
                            print("[study] p: no tracker")
                            changed = "study_position_calibration_unavailable"
                    elif ch == "a":
                        applied = study.next_trial(state, real)
                        if applied is not None:
                            changed = f"study_trial_{study.current['trial']}_armed"
                    elif ch == " ":
                        if study.cue(state, real) is not None:
                            changed = f"study_trial_{study.current['trial']}_cue"
                    elif ch == "s":
                        if study.stop(state, real) is not None:
                            changed = f"study_trial_{study.current['trial']}_stop"
                    elif not study.diagnosis:
                        if ch == "c":
                            if study.confirm_rated(state) is not None:
                                changed = f"study_trial_{study.current['trial']}_rated_confirmed"
                                if (study.session_type == "practice"
                                        and len(study.rated) >= len(study.rows)):
                                    print("[study] FAMILIARIZATION COMPLETE")
                                    if practice_first:
                                        switch_to_study = True
                                    else:
                                        running = False
                        elif ch == "r":
                            if study.current is None or not study.started:
                                print(study.status_line(state))
                                print("[study] nothing to repeat. a = arm")
                            else:
                                reason = input("[study] repeat reason: ").strip()
                                applied = study.repeat_trial(state, real, reason=reason)
                                if applied is not None:
                                    changed = f"study_trial_{study.current['trial']}_repeat"
                        elif ch == "f":
                            reason = input("[study] flag reason: ").strip()
                            if study.flag_unclear(
                                    state, reason or "operator flagged, rated attempt unclear") is not None:
                                changed = f"study_trial_{study.current['trial']}_flagged"
                        elif ch == "b":
                            applied = study.previous_trial(state, real)
                            if applied is not None:
                                changed = f"study_trial_{study.current['trial']}_back"
                        else:
                            print(f"[study] '{ch}' is not a study key. * = keys | d = diagnosis")
                    else:
                        if ch in {"1", "2"}:
                            applied = study.jump_to_block(state, real, int(ch))
                            if applied is not None:
                                changed = f"diagnosis_jump_block_{ch}"
                        elif ch == "h":
                            state["hp"] = study.hp_id
                            send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
                            print(f"[study] h: group EQ ON ({study.hp_name})")
                            changed = f"diagnosis_group_hp_filter_{state['hp']}"
                        elif ch in {"j", "k", "l"}:
                            if ch == "j":
                                state["real_gain_trim"] -= 0.02
                                changed = "diagnosis_real_gain_down"
                            elif ch == "k":
                                state["real_gain_trim"] += 0.02
                                changed = "diagnosis_real_gain_up"
                            else:
                                state["real_gain_trim"] = REAL_GAIN_TRIM
                            changed = "diagnosis_level_match_reset"
                            state["real_gain"] = real.set_gain(compute_real_gain(
                                LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN,
                                state["real_gain_trim"]))
                            state["real_gain_reference_mode"] = "baseline"
                            print(f"[study] speaker {fmt_gain(state['real_gain'])}"
                                  + (" (matched)" if state["real_gain_trim"] == 0.0 else f" (trim {state['real_gain_trim']:+.2f}, l = reset)"))
                        elif ch in {"7", "8", "9", "0"}:
                            # The earlier controller's audio keys 1, 2, 4 and 5, here on
                            # 7, 8, 9 and 0 because 1 and 2 jump to blocks.
                            if ch == "7":
                                state["virtual_playing"] = not state["virtual_playing"]
                                register_virtual_player(
                                    STIMULI[virtual_stim_idx][1],
                                    state="play" if state["virtual_playing"] else "pause",
                                    gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                                )
                                changed = "diagnosis_virtual_play" if state["virtual_playing"] else "diagnosis_virtual_pause"
                            elif ch == "8":
                                virtual_stim_idx = (virtual_stim_idx + 1) % len(STIMULI)
                                state["virtual_stimulus"] = STIMULI[virtual_stim_idx][0]
                                register_virtual_player(
                                    STIMULI[virtual_stim_idx][1],
                                    state="play" if state["virtual_playing"] else "pause",
                                    gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                                )
                                changed = "diagnosis_virtual_stimulus_next"
                            elif ch == "9":
                                state["real_playing"] = real.toggle()
                                changed = "diagnosis_real_play" if state["real_playing"] else "diagnosis_real_pause"
                            else:
                                real_stim_idx = (real_stim_idx + 1) % len(STIMULI)
                                state["real_stimulus"] = STIMULI[real_stim_idx][0]
                                real.load_signal(STIMULI[real_stim_idx][1])
                                changed = "diagnosis_real_stimulus_next"
                            print(f"[study] virtual {'ON' if state['virtual_playing'] else 'off'} "
                                  f"{state['virtual_stimulus']} {fmt_gain(presentation_gain(state, state['virtual_stimulus']))} | "
                                  f"speaker {'ON' if state['real_playing'] else 'off'} "
                                  f"{state['real_stimulus']} {fmt_gain(state['real_gain'])}")
                        elif ch in {"q", "w"}:
                            # The earlier controller's c/v condition stepping.
                            cond_idx = (conditions.index(state["condition"])
                                        + (1 if ch == "q" else -1)) % len(conditions)
                            state["condition"] = conditions[cond_idx]
                            name = {v: STUDY_CONDITION_NAME[k] for k, v in STUDY_CONDITION_DB_ID.items()}
                            print(f"[study] cond {state['condition']} {name.get(state['condition'], '')}")
                            changed = f"diagnosis_condition_{state['condition']}"
                        elif ch == "r":
                            # Diagnosis only: restore the frozen virtual level and the
                            # calibrated real/virtual MOTU ratio. In the study itself r
                            # stays "repeat this trial".
                            state["virtual_gain"] = session_virtual_gain
                            state["real_gain_trim"] = REAL_GAIN_TRIM
                            state["real_gain"] = real.set_gain(compute_real_gain(
                                state["virtual_gain"], state["real_gain_trim"],
                                LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN))
                            state["real_gain_reference_mode"] = "baseline"
                            register_virtual_player(
                                STIMULI[virtual_stim_idx][1],
                                state="play" if state["virtual_playing"] else "pause",
                                gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                            )
                            print("[study] r: levels back to the frozen session values")
                            print(level_table(state))
                            changed = "diagnosis_levels_reset"
                        elif ch in {"c", "f", "b"}:
                            print("[study] c f b only in study. d = back to study")
                        else:
                            print(f"[study] '{ch}' is not a diagnosis key. * = keys | d = back")
                    if applied is not None:
                        v_idx, r_idx = applied
                        virtual_stim_idx = v_idx
                        if r_idx is not None:
                            real_stim_idx = r_idx
                        cond_idx = conditions.index(state["condition"])
                elif ch == "*":
                    print(f"[demo] now: {format_address(address_snapshot(state), distances, True)}")
                    changed = "status_check"
                elif ch == "1":
                    state["virtual_playing"] = not state["virtual_playing"]
                    register_virtual_player(
                        STIMULI[virtual_stim_idx][1],
                        state="play" if state["virtual_playing"] else "pause",
                        gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                    )
                    changed = "virtual_play" if state["virtual_playing"] else "virtual_pause"
                    if not state["virtual_playing"] and click_markers:
                        print("[QA] Virtual audio paused with a saved click. Pause the real source too if it is on; then press i.")
                elif ch == "2":
                    virtual_stim_idx = (virtual_stim_idx + 1) % len(STIMULI)
                    state["virtual_stimulus"] = STIMULI[virtual_stim_idx][0]
                    register_virtual_player(
                        STIMULI[virtual_stim_idx][1],
                        state="play" if state["virtual_playing"] else "pause",
                        gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                    )
                    changed = "virtual_stimulus_next"
                elif ch == "4":
                    state["real_playing"] = real.toggle()
                    changed = "real_play" if state["real_playing"] else "real_pause"
                    if not state["real_playing"] and click_markers:
                        print("[QA] Real source paused with a saved click. When both sources are paused, press i.")
                elif ch == "5":
                    real_stim_idx = (real_stim_idx + 1) % len(STIMULI)
                    state["real_stimulus"] = STIMULI[real_stim_idx][0]
                    real.load_signal(STIMULI[real_stim_idx][1])
                    changed = "real_stimulus_next"
                elif ch == "f":
                    # Independent real-only trim for the listening match.
                    state["real_gain_trim"] -= 0.02
                    state["real_gain"] = real.set_gain(compute_real_gain(
                        state_real_reference_gain(state), state["real_gain_trim"]))
                    changed = "real_gain_down"
                elif ch == "g":
                    state["real_gain_trim"] += 0.02
                    state["real_gain"] = real.set_gain(compute_real_gain(
                        state_real_reference_gain(state), state["real_gain_trim"]))
                    changed = "real_gain_up"
                elif ch == "r":
                    # Restore the calibrated MOTU real/virtual ratio without changing
                    # the selected device's frozen base relationship. This is deliberately
                    # not an acoustic real-trim control; it returns both paths to the
                    # measured broadband MOTU relationship.
                    if study is None:
                        state["virtual_gain"] = study_virtual_gain(
                            demo_virtual_device_for_hp(state["hp"], hp_map, dt770_hp_id)
                        )
                        register_virtual_player(
                            STIMULI[virtual_stim_idx][1],
                            state="play" if state["virtual_playing"] else "pause",
                            gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                        )
                    state["real_gain_trim"] = REAL_GAIN_TRIM
                    state["real_gain"] = real.set_gain(compute_real_gain(
                        state["virtual_gain"], state["real_gain_trim"],
                        LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN))
                    changed = "level_match_reset"
                elif ch == "t":
                    state["virtual_gain"] = float(np.clip(state["virtual_gain"] - 0.05, 0.0, 1.0))
                    register_virtual_player(
                        STIMULI[virtual_stim_idx][1],
                        state="play" if state["virtual_playing"] else "pause",
                        gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                    )
                    # t/y is deliberately virtual-only during the listening
                    # check; f/g provides the independent real-only control.
                    changed = "virtual_gain_down"
                elif ch == "y":
                    state["virtual_gain"] = float(np.clip(state["virtual_gain"] + 0.05, 0.0, 1.0))
                    register_virtual_player(
                        STIMULI[virtual_stim_idx][1],
                        state="play" if state["virtual_playing"] else "pause",
                        gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]),
                    )
                    # t/y is deliberately virtual-only during the listening
                    # check; f/g provides the independent real-only control.
                    changed = "virtual_gain_up"
                elif ch == "a":
                    state["angle"] = ((state["angle"] - 2) % N_ANGLES) + 1
                    state["yaw"] = (state["angle"] - 1) * ANGLE_DEG_PER_STEP
                    changed = "manual_rotate_left"
                elif ch == "d":
                    state["angle"] = (state["angle"] % N_ANGLES) + 1
                    state["yaw"] = (state["angle"] - 1) * ANGLE_DEG_PER_STEP
                    changed = "manual_rotate_right"
                elif ch == "c" and study is not None:
                    # In a study session c is the operator's confirmation of which
                    # attempt the participant rated. Stepping through conditions by
                    # hand is a comparison-mode action and has no place here.
                    if study.confirm_rated(state) is not None:
                        changed = f"study_trial_{study.current['trial']}_rated_confirmed"
                elif ch == "c":
                    cond_idx = (cond_idx + 1) % len(conditions)
                    state["condition"] = conditions[cond_idx]
                    changed = "condition_next"
                elif ch == "v" and study is not None:
                    print("[study] condition fixed by the order file")
                elif ch == "v":
                    cond_idx = (cond_idx - 1) % len(conditions)
                    state["condition"] = conditions[cond_idx]
                    changed = "condition_prev"
                elif ch in ("n", "m", "e") and study is not None and not study.diagnosis:
                    # The EQ is fixed by the participant's group for the whole
                    # session. Comparing EQs is a demo action, not a study one.
                    print(f"[study] the headphone EQ is fixed for this session: "
                          f"slot {study.hp_id} {study.hp_name} ({study.device}, "
                          f"group {study.group}). It cannot be changed here.")
                elif ch == "n":
                    state["hp"] = reference_hp_id
                    mushroom_cycle_index = -1
                    send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
                    hp_name = hp_map[state["hp"]] if state["hp"] < len(hp_map) else str(state["hp"])
                    print_hp_banner(state["hp"], hp_map, pretest_default_hp_id)
                    changed = f"hp_filter_{state['hp']}_{hp_name}"
                elif ch == "m":
                    if mushroom_cycle_hp_ids:
                        mushroom_cycle_index = (mushroom_cycle_index + 1) % len(mushroom_cycle_hp_ids)
                        state["hp"] = mushroom_cycle_hp_ids[mushroom_cycle_index]
                    else:
                        state["hp"] = target_hp_id
                    send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
                    hp_name = hp_map[state["hp"]] if state["hp"] < len(hp_map) else str(state["hp"])
                    print_hp_banner(state["hp"], hp_map, pretest_default_hp_id)
                    changed = f"hp_filter_{state['hp']}_{hp_name}"
                    if study is None:
                        # Demo only: the level follows the EQ, so the demo sounds
                        # exactly like the Mushroom group. Never in a session,
                        # where diagnosis levels are kept after d.
                        state["virtual_gain"] = study_virtual_gain("mushroom")
                        state["real_gain"] = real.set_gain(compute_real_gain(
                            state["virtual_gain"], state["real_gain_trim"],
                            LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN))
                        state["real_gain_reference_mode"] = "baseline"
                        register_virtual_player(STIMULI[virtual_stim_idx][1],
                                                state="play" if state["virtual_playing"] else "pause",
                                                gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]))
                        print(f"[demo] Mushroom level | {level_line(state)}")
                elif ch == "e":
                    # DT770, the closed device, its one approved EQ. Added
                    # 2026-09-10 for the pre-test. Uses the same OSC switch as
                    # n and m; nothing about the mechanism is new.
                    if dt770_hp_id is None:
                        print("[hp] no DT770 slot in this database")
                        changed = None
                    else:
                        state["hp"] = dt770_hp_id
                        mushroom_cycle_index = -1
                        send_osc("/pyBinSim_hp_Filter", [str(state["hp"])])
                        hp_name = hp_map[state["hp"]] if state["hp"] < len(hp_map) else str(state["hp"])
                        print_hp_banner(state["hp"], hp_map, pretest_default_hp_id)
                        changed = f"hp_filter_{state['hp']}_{hp_name}"
                        if study is None:
                            # Demo only, as for m: the DT770 group's level.
                            state["virtual_gain"] = study_virtual_gain("dt770")
                            state["real_gain"] = real.set_gain(compute_real_gain(
                                state["virtual_gain"], state["real_gain_trim"],
                                LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN))
                            state["real_gain_reference_mode"] = "baseline"
                            register_virtual_player(STIMULI[virtual_stim_idx][1],
                                                    state="play" if state["virtual_playing"] else "pause",
                                                    gain=presentation_gain(state, STIMULI[virtual_stim_idx][0]))
                            print(f"[demo] DT770 level | {level_line(state)}")
                elif ch == "w":
                    if recorder.recording:
                        recorder.stop()
                        print("[QA] Runtime-output recording stopped. Use the record-check line to decide whether the WAV captured BinSim front/headphone ch1-2.")
                        changed = "recording_stop"
                    else:
                        try:
                            recorder.start()
                            print("[QA] Recording actual runtime output. Now walk/rotate normally; press x immediately if you hear a click.")
                            changed = "recording_start"
                        except BaseException as exc:
                            print(f"[record] could not start: {type(exc).__name__}: {exc}")
                            changed = "recording_failed"
                elif ch == "x":
                    marked_t = monotonic()
                    if recent_transitions:
                        source_transition = recent_transitions[-1]
                    else:
                        current = address_snapshot(state)
                        source_transition = {
                            "from": current,
                            "to": current,
                            "changed_t": marked_t,
                        }
                    marker = {
                        "id": len(click_markers) + 1,
                        "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
                        "marked_t": marked_t,
                        "reaction_s": max(0.0, marked_t - source_transition["changed_t"]),
                        "from": tuple(source_transition["from"]),
                        "to": tuple(source_transition["to"]),
                    }
                    click_markers.append(marker)
                    selected_click_index = len(click_markers) - 1
                    log.click_marker(marker, state, distances)
                    print(
                        f"[CLICK {marker['id']:03d} SAVED] "
                        f"{format_address(marker['from'], distances, True)} -> "
                        f"{format_address(marker['to'], distances, True)} | "
                        f"marked {marker['reaction_s'] * 1000.0:.0f} ms after transition"
                    )
                    if marker["reaction_s"] > 1.0:
                        print(
                            "[CLICK] warning: the last address transition was over 1 s "
                            "before x; rotate slowly and mark immediately for precise localization"
                        )
                    print_click_next(marker, recorder.recording)
                    changed = f"click_{marker['id']:03d}_saved"
                elif ch in {"-", "+"}:
                    if not click_markers:
                        print("[CLICK] no saved markers yet; press x when you hear a click")
                        changed = "click_select_refused_no_markers"
                    else:
                        if selected_click_index is None:
                            selected_click_index = 0
                        elif ch == "+":
                            selected_click_index = (selected_click_index + 1) % len(click_markers)
                        else:
                            selected_click_index = (selected_click_index - 1) % len(click_markers)
                        marker = click_markers[selected_click_index]
                        print(
                            f"[CLICK {marker['id']:03d} SELECTED] "
                            f"{format_address(marker['from'], distances, True)} -> "
                            f"{format_address(marker['to'], distances, True)}"
                        )
                        print_click_next(marker, recorder.recording)
                        changed = f"click_{marker['id']:03d}_selected"
                elif ch == "z":
                    if tracker is not None and hasattr(tracker, "wait_for_valid_pose"):
                        zero = tracker.wait_for_valid_pose()
                        tracker.zero_orientation = np.array(
                            [zero["pitch"], zero["roll"], zero["yaw"]], dtype=float
                        )
                        state["yaw"] = 0.0
                        state["tracker_pitch"] = 0.0
                        state["tracker_roll"] = 0.0
                        state["angle"] = 1
                        changed = "tracker_yaw_zero"
                    else:
                        state["angle"] = 1
                        state["yaw"] = 0.0
                        changed = "manual_zero_front"
                elif ch == "p":
                    if tracker is not None and hasattr(tracker, "wait_for_valid_pose"):
                        zero = tracker.wait_for_valid_pose()
                        tracker.position_reference = np.array(
                            [zero["x"], zero["y"], zero["z"]], dtype=float
                        )
                        state["tracker_x"] = 0.0
                        state["tracker_y"] = 0.0
                        state["tracker_z"] = 0.0
                        calibrated_distance = min(
                            [int(d) for d in distances if int(d) != 0],
                            key=lambda d: abs(float(d) - TRACKER_LINE_CALIBRATION_DISTANCE_CM),
                        )
                        state["distance"] = calibrated_distance
                        changed = f"tracker_position_calibrated_{calibrated_distance}cm"
                    else:
                        changed = "position_calibration_unavailable"
                elif ch in {"i", "h", "b", "s", "u", "j", "o", "l"}:
                    # Main experimenter-facing QA keys are i -> b -> s -> l.
                    # h/u/j/o are kept callable for engineering recovery but hidden
                    # from the normal demo flow so they do not distract from the click branch.
                    diagnostic_modes = {
                        "i": "verify",
                        "h": "verify",
                        "b": "neighbours",
                        "s": "spatial",
                        "u": "verify",
                        "j": "verify",
                        "o": "neighbours",
                        "l": "run",
                    }
                    mode = diagnostic_modes[ch]
                    snapshot_override = None
                    click_marker_id = None
                    marker = selected_click_marker(click_markers, selected_click_index)

                    # i and s must follow the saved problem, not wherever the tracker
                    # happens to be after the listener pauses/moves. Use the TO address
                    # as the suspected BRIR after the marked transition.
                    if ch in {"i", "s"} and marker is not None:
                        to_address = marker["to"]
                        snapshot_override = {
                            "angle": to_address[0],
                            "distance": to_address[1],
                            "condition": to_address[2],
                        }
                        click_marker_id = marker["id"]
                        if ch == "i":
                            print(
                                f"[QA i | VERIFY GROUND TRUTH] CLICK {marker['id']:03d}: "
                                f"inspect saved target {format_address(to_address, distances, True)}"
                            )
                            print("[WHY] Prove the requested BRIR exists and is the row we think it is. In measured condition 1, the probe also compares it with the source SOFA.")
                        else:
                            print(
                                f"[QA s | SPATIAL SCAN] CLICK {marker['id']:03d}: "
                                f"scan all 90 stored transitions at {to_address[1]} cm / condition {to_address[2]}"
                            )
                            print("[WHY] Look for an isolated angular discontinuity around the marked region. This is stored-data evidence, not rendered-output evidence.")
                        launched = launch_plot_diagnostic(
                            mode, state, run_dir,
                            snapshot_override=snapshot_override,
                            click_marker_id=click_marker_id,
                        )

                    elif ch == "b" and marker is not None:
                        from_address = marker["from"]
                        to_address = marker["to"]
                        base_angle = adjacent_base_angle(from_address[0], to_address[0])
                        same_distance = from_address[1] == to_address[1]
                        same_condition = from_address[2] == to_address[2]
                        if base_angle is None or not same_distance or not same_condition:
                            print(
                                f"[CLICK {marker['id']:03d}] b requires one adjacent-angle "
                                "transition at one distance and condition. This marker was:"
                            )
                            print(
                                f"  {format_address(from_address, distances, True)} -> "
                                f"{format_address(to_address, distances, True)}"
                            )
                            print("[NEXT] Press l for the run history. If this was a distance/condition transition, investigate that transition separately.")
                            launched = False
                        else:
                            snapshot_override = {
                                "angle": base_angle,
                                "distance": from_address[1],
                                "condition": from_address[2],
                            }
                            click_marker_id = marker["id"]
                            print(
                                f"[QA b | NEIGHBOURS AROUND SAVED CLICK] CLICK {marker['id']:03d}: "
                                f"{format_address(from_address, distances, True)} -> "
                                f"{format_address(to_address, distances, True)}"
                            )
                            print("[WHY] Plot previous/current/next BRIRs around the marked angle to see whether stored data is locally abnormal.")
                            launched = launch_plot_diagnostic(
                                mode, state, run_dir,
                                snapshot_override=snapshot_override,
                                click_marker_id=click_marker_id,
                            )

                    else:
                        if ch == "i":
                            print("[QA i] No click selected: inspecting the current frozen BRIR. For click debugging, press x first.")
                        elif ch == "b":
                            print("[QA b] No click selected: plotting previous/current/next BRIRs around the current angle.")
                        elif ch == "s":
                            print("[QA s] No click selected: scanning all 90 transitions at the current distance/condition.")
                        elif ch == "l":
                            print("[QA l | RUN TIMELINE] Show the tracked run history. Use the saved click CSV + loopback WAV to localize what was actually heard.")
                        else:
                            print(f"[ADVANCED] {ch} is retained for engineering recovery; it is not part of the normal click-localization flow.")
                        launched = launch_plot_diagnostic(
                            mode, state, run_dir,
                            headpose_log=log.headpose_path if mode == "run" else None,
                        )

                    if launched:
                        if ch == "i":
                            print("[NEXT] After checking the ground-truth plot/output, press b to inspect the saved neighbouring transition.")
                        elif ch == "b":
                            print("[NEXT] After the neighbour plot, press s to scan the full angular region at this distance/condition.")
                        elif ch == "s":
                            print("[NEXT] If stored data looks clean but you still heard the click, press l and inspect the loopback WAV around the x marker: suspect runtime switching/rendering.")
                        elif ch == "l":
                            print("[DECIDE] Stored BRIR abnormal + WAV click = data branch. Stored BRIR smooth + WAV click = runtime switching/rendering branch.")

                    changed = (
                        (
                            f"click_{click_marker_id:03d}_diagnostic_{mode}_launched"
                            if launched and click_marker_id is not None
                            else f"diagnostic_{mode}_launched"
                        )
                        if launched else f"diagnostic_{mode}_refused"
                    )
                elif ch == "q":
                    running = False
                    changed = "session_stop"

                if changed and study is not None:
                    # Participant mode: the screen must not carry the condition,
                    # the RT value or anything that hints at the hypothesis.
                    if changed in ("virtual_gain_down", "virtual_gain_up"):
                        print(f"[study] {level_line(state)}")
                elif changed:
                    matched_reference = (
                        state["virtual_gain"]
                        if state.get("real_gain_reference_mode") == "dynamic"
                        else LOUDSPEAKER_REFERENCE_VIRTUAL_GAIN
                    )
                    matched_real_gain = compute_real_gain(matched_reference, 0.0)
                    trim_db = (
                        20 * np.log10(state["real_gain"] / matched_real_gain)
                        if state["real_gain_trim"] != 0.0 and matched_real_gain > 0
                        else 0.0
                    )
                    trim_note = (
                        f" | MOTU RATIO OVERRIDE: offset={state['real_gain_trim']:+.2f} ({trim_db:+.1f} dB vs matched) -- press r to restore"
                        if state["real_gain_trim"] != REAL_GAIN_TRIM else " | fixed real baseline (ear-match with t/y and f/g)"
                    )
                    print(
                        f"{changed} | virtual={condition_label(state['condition'], factor_map, label_map)} | "
                        f"real=dry reference | {format_address(address_snapshot(state), distances, study is None or study.diagnosis)} | "
                        f"real={'on' if state['real_playing'] else 'off'} "
                        f"{state['real_stimulus']} {fmt_gain(state['real_gain'])} | virtual={'on' if state['virtual_playing'] else 'off'} "
                        f"{state['virtual_stimulus']} {fmt_gain(presentation_gain(state, state['virtual_stimulus']))}{trim_note}"
                    )

            ok = send_ds_filter(
                VIRTUAL_CHANNEL, state["angle"], state["distance"],
                state["condition"], valid,
            )
            if changed:
                log.row(changed, state, factor_map=factor_map, address_ok=ok[0], osc_sent_ok=ok[1])
                if tracker is not None:
                    log.headpose_row(changed, state, address_ok=ok[0], osc_sent_ok=ok[1])
            elif tracker_changed and monotonic() - last_tracker_log_t >= TRACKER_LOG_INTERVAL_S:
                log.headpose_row("tracker_pose", state, address_ok=ok[0], osc_sent_ok=ok[1])
                last_tracker_log_t = monotonic()
            if (
                tracker is not None
                and TRACKER_TERMINAL_STATUS_INTERVAL_S > 0
                and monotonic() - last_tracker_print_t >= TRACKER_TERMINAL_STATUS_INTERVAL_S
            ):
                print(
                    f"[tracker] yaw={state['yaw']:+6.1f} deg -> angle={state['angle']:02d} | "
                    f"x={state['tracker_x']:+.3f} y={state['tracker_y']:+.3f} z={state['tracker_z']:+.3f} m | "
                    f"dist={state['distance']} cond={state['condition']} ok={ok[0]}"
                )
                last_tracker_print_t = monotonic()
            sleep(TRACKER_POLL_S)
    except KeyboardInterrupt:
        log.row("session_interrupt", state, factor_map=factor_map)
    except BaseException:
        log.row("session_crash", state, factor_map=factor_map)
        print("[demo] crash logged:\n" + traceback.format_exc())
        raise
    finally:
        try:
            send_osc("/pyBinSimPlayerControl", [VIRTUAL_PLAYER_NAME, "pause"])
            send_osc("/pyBinSimStopAllPlayers")
            osc_process()
        except BaseException:
            pass
        try:
            recorder.stop()
        except BaseException:
            pass
        real.close()
        if tracker is not None and hasattr(tracker, "close"):
            tracker.close()
        log.close()
        if study is not None:
            study.close()
            print(f"[study] run log closed -> {study.log_path}")
            if not study.finished:
                nxt = study.current["trial"] if study.current else "?"
                print(f"[study] {PARTICIPANT_ID} stopped before the end. Restarting "
                      f"with --participant {PARTICIPANT_ID} --session-type "
                      f"{study.session_type} resumes at trial {nxt}.")
        try:
            osc_terminate()
        except BaseException:
            pass
        print(f"[log] closed -> {log.path}")


if __name__ == "__main__":
    main()

