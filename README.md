# Listening study controller: headphone transparency in audio augmented reality

This repository holds the code that ran the listening experiment of my M.Sc. thesis, *Investigating the Influence of Headphone Transparency on Perceptual Mismatch in Audio Augmented Reality* (TU Ilmenau, 2026). The thesis itself is not published here.

## At a glance

```mermaid
flowchart LR
  R[Make trial orders] --> C[Run the session]
  C --> P[Listener hears and rates]
  P --> M[Merge and check]
  M --> T[Build tables]
  T --> S[listening-test-stats]
```

| Step | Where |
|---|---|
| Make trial orders | `randomization/rand_2block.py` |
| Run the session | `controller/pretest_master.py`, which starts `study2.py` |
| Merge and check | `controller/pretest_merge.py`, `pretest_qc_report.py` |
| Build tables | `data_preparation/` |

A real session also needs the lab's renderer and room recordings, which are not included.

## The study in short
Headphones used for audio augmented reality play virtual sound and also change how the real room reaches the ears. Earlier work showed that a virtual reverberation time that doesn't match the real room can be noticed without the scene becoming implausible. This study asked whether that response depends on the headphone.

- **Setup:** a seminar room with a reverberation time of 1.13 s, a real loudspeaker, head tracking, and a virtual speech or saxophone source rendered over headphones.
- **Listeners:** 18 with an open headphone, 18 with a closed headphone. Each rated 24 trials, with reverberation times from 0.4 to 1.8 s, on five questions: externalization, source plausibility, room plausibility, room match, and liking.
- **Result:** at the longer reverberation times, the closed-headphone group gave fewer high ratings, most clearly for the specific room. Externalization and source plausibility stayed high. The headphones also differed in equalization and gain, so the difference can't be attributed to transparency alone.

<details><summary><b>What the code does</b></summary>

| Folder | Contents |
|---|---|
| `controller/study2.py` | Runs one session: reads the approved trial order, selects the participant group's headphone filter, plays the two familiarization examples, then arms, starts, stops and confirms each trial. Every playback gets its own attempt ID, so interrupted attempts are kept with their reason. The drum distractor and the virtual source start from a machine-timed cue. Production, mock and practice sessions log to separate folders. |
| `controller/pretest_master.py`, `run_*.ps1` | One entry point per participant: owns the participant ID and session order, and coordinates the controller and the rating forms |
| `controller/pretest_merge.py`, `pretest_qc_report.py`, `build_qc_gallery.py`, `interim_analysis.py`, `statistical_analysis.py` | Merge form answers, the frozen order and the controller log into one record per trial, check that they agree, and recompute quality plots and interim results after every participant |
| `controller/fetch_google_forms_ref.py` | Reads the form structure and responses through the Google Forms API |
| `controller/calibrate_real_gain.py` | Matches the level of the real loudspeaker to the virtual source |
| `randomization/` | Builds balanced, reproducible trial orders (`rand_2block.py` is the version used: 2 blocks, 6 conditions × 2 signals) and freezes them with a checksum |
| `data_preparation/` | Builds the analysis tables from the session logs, and measures signal levels |
| `checks/` | Mock-session and merge checks run before the real sessions |
| `setup_record/orders_P0001-P0036.csv` | The trial orders used (pseudonymous IDs only) |

</details>

<details><summary><b>Running the checks</b></summary>

The three checks run on any Windows computer, without audio, headphones or the renderer. They play whole mock sessions with invented answers and write only to `checks/_output/`.
```
pip install -r requirements.txt
python checks/mock_session_check.py
python checks/merge_check.py
python checks/qc_check.py
```
The controller itself still needs the lab setup and its original folder layout.

Paths to the lab machine are replaced by `<BINSIM_DIR>` and `<STUDY_DIR>`, and the Google form and folder IDs by placeholders such as `<STUDY_TEMPLATE_FORM_ID>`.

**Not included:** the binaural renderer (binsim rs) and the room impulse responses, which are existing lab tools and data; the session logs and ratings (personal data); the test signals.

Analysis code for this study: [listening-test-stats](https://github.com/zainkazim/listening-test-stats). Headphone measurement and reverberation-time scripts: [headphone-eq-design](https://github.com/zainkazim/headphone-eq-design).

</details>

## Copyright
© 2026 Zain Ali. All rights reserved. The code is shared so it can be read. No license is granted to copy, modify or reuse it without written permission.
