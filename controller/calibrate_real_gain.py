"""
Measures the real gain-mismatch between the virtual (binaural, via binsim_rs.exe)
and real (dry speaker) paths, and suggests a REAL_GAIN value that actually
level-matches them -- instead of assuming the two 0-1 numbers in
demo_motu_m4.py mean the same thing (they don't).

WHY THIS IS NEEDED (see the analysis this was built from): the real path is
just `stimulus * REAL_GAIN`, nothing else -- fully known analytically. The
virtual path sends VIRTUAL_GAIN into binsim_rs.exe, but before you hear it,
it also passes through the DS/BRIR convolution (a real measured room impulse
response, its own energy) and the current headphone's HpEQ filter (which has
its OWN calibrated gain baked in, different per headphone). That combined
effect is opaque from Python -- so this script measures it directly by
recording binsim_rs.exe's actual output via the connected MOTU interface's
Windows WASAPI loopback endpoint
capture device, rather than guessing.

CAVEAT (be honest about this): this measures ELECTRICAL/digital signal level,
not acoustic SPL at your ears. Headphone driver sensitivity and loudspeaker
sensitivity are physically different, so this gets you MUCH closer but the
final trim should still be done by ear with the f/g (real) and t/y (virtual)
keys in demo_motu_m4.py. Also: the virtual path's true gain depends on the
CURRENT headphone + RT condition + distance (different BRIR energy, different
HpEQ calibration per headphone) -- recalibrate if you change any of those.

Prerequisites:
  - binsim_rs.exe already running with the final STUDY_v2 config.
  - demo_motu_m4.py's virtual player NOT currently playing (this script
    starts/stops it itself).
  - Nothing else needs to be playing on the real speaker path during this --
    it is computed analytically, not recorded.

Usage (from this study folder, with the project-local interpreter):
  python Py_Scripts\\calibrate_real_gain.py
      -> uses the default stimulus (speech) and VIRTUAL_GAIN=0.50, REAL_GAIN=0.30
         (study2.py's current defaults), records 3s of loopback, prints
         the measured levels and the REAL_GAIN that would level-match them.
  python Py_Scripts\\calibrate_real_gain.py --virtual-gain 0.30 --real-gain 0.30
      -> calibrate at the exact gain values you intend to actually use.
  python Py_Scripts\\calibrate_real_gain.py --stimulus sax --duration 5
      -> use a different stimulus / longer recording window.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import sounddevice as sd
import pyaudiowpatch as pyaudio
from osc4py3 import oscbuildparse
from osc4py3.as_eventloop import (
    osc_process, osc_send, osc_startup, osc_terminate, osc_udp_client,
)

HERE = Path(__file__).resolve().parent
STACK_ROOT = HERE.parent
SIGNALS_DIR = STACK_ROOT / "signals"

OSC_ADDRESS, OSC_PORT, OSC_CLIENT_NAME = "127.0.0.1", 10666, "X"
VIRTUAL_PLAYER_NAME = "VirtualVoice"
VIRTUAL_CHANNEL = 0
REFERENCE_HP_FILTER = 0  # identity/bypass; required for interface-only matching
FS = 48000

STIMULI = {
    "speech": SIGNALS_DIR / "SherlockHolmesCUT48kHz_mono.wav",
    "sax": SIGNALS_DIR / "Sax48_mono.wav",
    "drums": SIGNALS_DIR / "drums.wav",
}

LOOPBACK_DEVICE_NAME_PART = "Loopback"


def find_loopback_device():
    """Find the actual Windows WASAPI loopback endpoint on the current MOTU.

    The M4 exposed a sounddevice input named Loopback.  This M-series device
    exposes loopback only through the PortAudio WASAPI extension, so the
    pyaudiowpatch device list is authoritative here.
    """
    pa = pyaudio.PyAudio()
    matches = []
    for i in range(pa.get_device_count()):
        dev = pa.get_device_info_by_index(i)
        name = str(dev.get("name", ""))
        if (dev.get("isLoopbackDevice") and "MOTU Pro Audio" in name
                and dev.get("maxInputChannels", 0) > 0):
            matches.append((i, name, int(dev["maxInputChannels"])))
    if not matches:
        pa.terminate()
        raise RuntimeError(
            "No MOTU WASAPI loopback endpoint was found. Check the MOTU M-Series "
            "driver and Windows playback endpoint."
        )
    # This is the same MOTU playback endpoint used by BinSim for headphones.
    preferred = [m for m in matches if "Lautsprecher (2-" in m[1]]
    return pa, (preferred[0] if preferred else matches[0])


def send_osc(path, args=None):
    osc_send(oscbuildparse.OSCMessage(path, None, [] if args is None else args), OSC_CLIENT_NAME)
    try:
        osc_process()
    except BaseException:
        pass


def measure_virtual_rms(stimulus_path, gain, duration_s, pa, loopback_device, loopback_channels,
                         angle=1, distance=125, condition=1):
    # The renderer's convolution engine stays silent until it has a valid DS
    # address -- demo_motu_m4.py sends this every loop iteration, but a
    # one-shot script like this one needs to send it explicitly at least once
    # (first run of this script measured 0.0 RMS for exactly this reason).
    ds_args = [VIRTUAL_CHANNEL, angle, 0, 0, distance, 0, 0, 0, 0, 0, 0, 0, 0, condition, 0, 0]
    send_osc("/pyBinSim_ds_Filter", ds_args)
    send_osc("/pyBinSim_hp_Filter", [str(REFERENCE_HP_FILTER)])

    frames = int(duration_s * FS)
    stream = pa.open(
        format=pyaudio.paFloat32,
        channels=loopback_channels,
        rate=FS,
        input=True,
        input_device_index=loopback_device,
        frames_per_buffer=1024,
    )
    send_osc("/pyBinSimPlay", [str(stimulus_path), VIRTUAL_CHANNEL, "loop", VIRTUAL_PLAYER_NAME, float(gain), "play"])
    chunks = []
    remaining = frames
    while remaining > 0:
        count = min(1024, remaining)
        chunks.append(stream.read(count, exception_on_overflow=False))
        remaining -= count
    stream.stop_stream()
    stream.close()
    send_osc("/pyBinSimPlayerControl", [VIRTUAL_PLAYER_NAME, "pause"])
    rec = np.frombuffer(b"".join(chunks), dtype=np.float32)
    return float(np.sqrt(np.mean(rec.astype(np.float64) ** 2)) + 1e-12)


def analytic_real_rms(stimulus_path, gain):
    data, fs = sf.read(stimulus_path, dtype="float32", always_2d=True)
    if fs != FS:
        raise ValueError(f"{stimulus_path} sample rate {fs} != expected {FS}")
    mono = np.asarray(data.mean(axis=1), dtype=np.float64) * gain
    return float(np.sqrt(np.mean(mono ** 2)) + 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stimulus", default="speech", choices=sorted(STIMULI))
    parser.add_argument("--virtual-gain", type=float, default=0.50)
    parser.add_argument("--real-gain", type=float, default=0.30)
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()

    stimulus_path = STIMULI[args.stimulus]
    pa, loopback = find_loopback_device()
    loopback_device, loopback_name, loopback_channels = loopback
    print(f"[calibrate] recording from loopback device {loopback_device} "
          f"({loopback_name!r}, {loopback_channels} ch)")

    osc_startup()
    osc_udp_client(OSC_ADDRESS, OSC_PORT, OSC_CLIENT_NAME)

    print(f"[calibrate] playing '{args.stimulus}' virtually at gain={args.virtual_gain:.3f} "
          f"for {args.duration:.1f}s, recording actual rendered output...")
    try:
        virtual_rms = measure_virtual_rms(
            stimulus_path, args.virtual_gain, args.duration, pa,
            loopback_device, loopback_channels,
        )
    finally:
        pa.terminate()

    real_rms_at_current = analytic_real_rms(stimulus_path, args.real_gain)
    real_rms_at_unity = analytic_real_rms(stimulus_path, 1.0)
    suggested_real_gain = virtual_rms / real_rms_at_unity if real_rms_at_unity > 0 else float("nan")

    osc_terminate()

    print()
    print(f"[calibrate] measured virtual output RMS  (VIRTUAL_GAIN={args.virtual_gain:.3f}): {virtual_rms:.5f}")
    print(f"[calibrate] analytic real output RMS     (REAL_GAIN={args.real_gain:.3f}):    {real_rms_at_current:.5f}")
    ratio_db = 20 * np.log10((real_rms_at_current + 1e-12) / (virtual_rms + 1e-12))
    louder = "real is louder" if ratio_db > 0 else "virtual is louder"
    print(f"[calibrate] current mismatch: {abs(ratio_db):.1f} dB ({louder})")
    print()
    print(f"[calibrate] SUGGESTED REAL_GAIN to level-match VIRTUAL_GAIN={args.virtual_gain:.3f}: "
          f"{suggested_real_gain:.4f}")
    print("[calibrate] set this as REAL_GAIN in study2.py for the SAME headphone/condition/distance "
          "you calibrated against. Recalibrate if any of those change -- the virtual path's true gain "
          "depends on the current HpEQ filter and BRIR, both of which vary with headphone/condition/distance.")
    print("[calibrate] this matches ELECTRICAL signal level, not acoustic SPL at your ears -- still do a "
          "final by-ear trim with f/g (real) and t/y (virtual) in study2.py.")


if __name__ == "__main__":
    main()
