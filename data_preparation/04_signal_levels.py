"""Step 4: quantify the speech, sax and drum signals as frozen (ANALYSIS_PLAN.md section 7).

Dry files only (the BRIR database is not on this PC). Computes, per file and
after the frozen digital offsets: ITU-R BS.1770 integrated loudness (K-weighted,
gated), loudness range (EBU Tech 3342 style, 3 s windows), RMS, peak, crest
factor, spectral centroid and a long-term 1/3-octave spectrum. Validates the
loudness implementation against the values recorded in study2.py
(speech -24.94 LUFS, sax -15.88 LUFS). No gain is changed anywhere.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from scipy.signal import lfilter, resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = yaml.safe_load(open(os.path.join(HERE, "config.yaml"), encoding="utf8"))
run = open(os.path.join(HERE, CFG["paths"]["outputs"], "LATEST.txt")).read().strip()
OUT = os.path.join(HERE, CFG["paths"]["outputs"], run, "signals")
os.makedirs(OUT, exist_ok=True)
SIG = os.path.normpath(os.path.join(HERE, CFG["paths"]["signals_dir"]))
FILES = {"speech": "SherlockHolmesCUT48kHz_mono.wav", "sax": "Sax48_mono.wav", "drums": "drums.wav",
         "practice": "Flamenco2_U89_practice_80s_16bit.wav"}
OFFSET_DB = {"speech": 0.0, "sax": -9.06, "practice": 3.45, "drums": None}
RECORDED_LUFS = {"speech": -24.94, "sax": -15.88}


def k_weight(x, fs):
    if fs != 48000:
        raise ValueError("coefficients below are for 48 kHz")
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    return lfilter(b2, a2, lfilter(b1, a1, x))


def block_power(y, fs, win, hop):
    n, h = int(win * fs), int(hop * fs)
    starts = range(0, len(y) - n + 1, h)
    return np.array([np.mean(y[s:s + n] ** 2) for s in starts])


def integrated_lufs(x, fs):
    z = block_power(k_weight(x, fs), fs, 0.4, 0.1)
    l = -0.691 + 10 * np.log10(z + 1e-20)
    z = z[l > -70]
    rel = -0.691 + 10 * np.log10(z.mean()) - 10
    z = z[(-0.691 + 10 * np.log10(z)) > rel]
    return -0.691 + 10 * np.log10(z.mean())


def loudness_range(x, fs):
    z = block_power(k_weight(x, fs), fs, 3.0, 1.0)
    if len(z) < 3:
        return np.nan
    l = -0.691 + 10 * np.log10(z + 1e-20)
    l = l[l > -70]
    l = l[l > -0.691 + 10 * np.log10(np.mean(10 ** ((l + 0.691) / 10))) - 20]
    return np.percentile(l, 95) - np.percentile(l, 10)


def third_octave(x, fs):
    f = np.fft.rfftfreq(len(x), 1 / fs)
    P = np.abs(np.fft.rfft(x)) ** 2
    centers = 1000 * 2.0 ** (np.arange(-17, 14) / 3)   # 20 Hz to 20 kHz
    out = []
    for c in centers:
        m = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(P[m].sum() + 1e-20))
    return centers, np.array(out)


rows, spectra = [], {}
for name, fn in FILES.items():
    x, fs = sf.read(os.path.join(SIG, fn))
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs != 48000:
        x = resample_poly(x, 48000, fs); fs = 48000
    lufs = integrated_lufs(x, fs)
    off = OFFSET_DB[name]
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)))
    peak = 20 * np.log10(np.max(np.abs(x)))
    X = np.abs(np.fft.rfft(x)); f = np.fft.rfftfreq(len(x), 1 / fs)
    rows.append({"signal": name, "file": fn, "duration_s": round(len(x) / fs, 2), "integrated_lufs_dry": round(lufs, 2),
                 "recorded_lufs_in_study2": RECORDED_LUFS.get(name, np.nan),
                 "frozen_offset_db": off, "integrated_lufs_after_offset": round(lufs + off, 2) if off is not None else np.nan,
                 "loudness_range_lu": round(loudness_range(x, fs), 2), "rms_dbfs": round(rms, 2), "peak_dbfs": round(peak, 2),
                 "crest_factor_db": round(peak - rms, 2), "spectral_centroid_hz": round(float((f * X).sum() / X.sum()), 0)})
    c, s = third_octave(x, fs)
    spectra[name] = s - 10 * np.log10(len(x))   # per-sample normalisation so durations compare
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "signal_level_summary.csv"), index=False)

fig, ax = plt.subplots(figsize=(8, 4))
for name, col in [("speech", "#0072B2"), ("sax", "#D55E00"), ("drums", "0.4")]:
    off = OFFSET_DB[name] or 0.0
    ax.semilogx(c, spectra[name] + off, label=f"{name} (frozen offset {off:+.2f} dB)" if name != "drums" else "drums (real loudspeaker path, no offset)", color=col)
ax.set_xlabel("1/3-octave band centre (Hz)")
ax.set_ylabel("band level (dB, relative, after digital offset)")
ax.set_title("Long-term spectra of the dry signals as played (digital level, not at-ear SPL)", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.savefig(os.path.join(OUT, "signal_spectra.png"), bbox_inches="tight", dpi=150)
print(tab.to_string(index=False))
print(f"OK {run}: signal tables in {OUT}")
