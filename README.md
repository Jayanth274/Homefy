# Facial Movement Observation (Saachivya Medical, PS3)

A local, offline tool that tracks facial landmarks from a live laptop camera or a saved video and writes **neutral, timestamped observations of facial movement, each with a confidence value**, plus a session summary, a timeline and video evidence for therapist review.

**Developer:** Sri Sai Jayanth Tamtam | **Progress updated:** 11 December 2026

**Current milestone:** Every item in the PS3 acceptance table is implemented and was checked on development recordings.

The tool runs locally on a Windows laptop CPU with no cloud processing. It describes facial geometry only. It does not infer emotion, intent, empathy, social interest and it does not score movement as better or worse. Intervals that cannot be tracked are reported as unavailable, never as "no movement".

## Team-leader progress summary

| Area | Completed and verified | Current status / next work |
| --- | --- | --- |
| Landmarks and measurements | MediaPipe Face Landmarker (478 points); mouth opening, width and corner height; left and right eyelid opening; left and right brow-to-eye-corner distance; head pitch, yaw and roll | Implemented; works on live camera and saved video |
| Reliability model | NumPy gradient-boosted trees trained on 109 videos from 300VW; video-wise cross-validated balanced accuracy **0.817** vs 0.649 for the rule-based gate | Completed; weights in `models/reliability.json` |
| Observations | Nine rule types compared with each session's own baseline; start, end, duration, magnitude and confidence; left and right eyes reported separately | Implemented; thresholds are unvalidated defaults |
| Unavailable intervals | Face not detected, face turned away, occluded (hand over face), low confidence, tracking failed (no frames received) | Implemented; all five reasons appeared in test recordings |
| PS records | `ps_observations.csv`, `ps_unavailable.csv` and `ps_summary.json` in the PS record format; percentages use analysable time | Implemented; checked on development sessions |
| Live view | Camera preview, optional landmark overlay (key `l`), **TRACKING RELIABLE / UNRELIABLE** banner with the reason | Implemented; checked live |
| Review app | Summary, timeline, observation table, video that opens at the selected observation with start/peak/end stills, therapist review and clinician notes in separate files | Implemented; video start and stills checked against a recorded session |
| Recording and saved video | `--record` saves raw video (consent required); `fix_fps.py` repairs the frame rate; replay of a 21.8-second saved clip matched the live run | Implemented |
| Camera backend | DirectShow on Windows, OpenCV default elsewhere | Implemented; tested on Windows only |
| Automated verification | `smoke_test.py` (camera and landmark check) only | Other checks were manual on scripted recordings; no automated test suite |
| Validation | None yet | Clinician review of the protocol, threshold validation and multi-person testing pending |

## Reliability model

| Item | Detail |
| --- | --- |
| Purpose | Predict from capture conditions whether landmarks on a frame are likely to be accurate |
| Training data | 109 videos from the public 300VW benchmark, with its annotated landmarks as ground truth. Trained on adult video; not tested on children |
| Label | A frame is reliable when the landmark error is at most **0.06 x the distance between the eyes** |
| Inputs | Head pitch, yaw, roll, eye distance in pixels, face area, distance from the frame edge, brightness, sharpness. Facial movement is deliberately not an input |
| Evaluation | Cross-validated by video; balanced accuracy **0.817** vs **0.649** for the rule-based gate |
| Output | A score per frame and a cut-off (**0.299**) that separates `ok` from `low` frames. This is a model score, not a calibrated probability |

## Measurements and observation rules

Baselines are each session's own typical values on reliable frames (median, or the 75th percentile open level for eyelids). They are not a clinical "neutral face". Only reliable frames are used for baselines and observations.

| Observation | Measure | Rule (unvalidated default) | Minimum duration |
| --- | --- | --- | --- |
| Mouth opening | Lip gap / eye distance | Above baseline by at least 0.06 | 200 ms |
| Mouth-corner upward / downward movement | Corner height relative to lip centre | Beyond baseline by at least 0.03 | 200 ms |
| Eyelid closure, left and right | Eyelid opening / eye distance | Below half of the typical open level; brief under 500 ms, sustained 500 ms or longer | 50 ms |
| Eyebrow-region upward / downward movement, left and right | Brow-to-eye-corner distance | Above 1.15x or below 0.88x baseline | 200 ms |

Active runs separated by less than 150 ms are merged.

**Confidence** is the mean reliability-model score over the observation, shown as High (0.80 or more), Medium (0.60 to 0.79) or Low (below 0.60). When the effective frame rate is below 15 fps every observation is shown as Low. Low-confidence items are named "candidate event: ..." and flagged for review, not shown as facts.

**Tracking status rules** (placeholder thresholds):

| Reason | Rule |
| --- | --- |
| Face not detected | No landmarks returned |
| Face turned away | Face lost after the last head angle exceeded 30 degrees, or head yaw above 45 or pitch above 35 degrees |
| Occluded | At least 50% of one hand's 21 points inside the face box (MediaPipe Hand Landmarker); the last face box is used for up to 2 s if the face is lost |
| Low confidence | Brightness below 50, sharpness below 20, face too small (eye distance below 40 px), head roll above 30 degrees, or model score below the cut-off |
| Tracking failed | Gap between frames above 500 ms: "tracking failed (no frames received)" |

## Development results

| Trial / change | Before | After / finding | What the comparison supports |
| --- | --- | --- | --- |
| Brow measure | Brow raises were duplicated by blinks | Brow gap measured from the eye-corner midpoint (landmarks 33/133 and 263/362); blinks no longer duplicate brow raises | Checked on development recordings; no labelled accuracy score |
| Frame stalls | A camera stall drew a flat line across the chart and looked like data | Gaps above 500 ms are labelled "tracking failed"; chart lines break at gaps. A 1.77 s stall was labelled correctly | Checked on one low-light recording |
| Turn-away label | Head tilt (roll) was grouped with "turned away"; a short tilt in a low-light recording was labelled turned away | Only head turn and up/down count as turned away; tilt is a low-confidence reason | Checked on a scripted turn |
| Interval fragments | One head turn produced 13 rows in 1.3 s | Contiguous intervals with the same label are merged: 5 rows, same total time | Checked on the same scripted turn |
| Hand over face | MediaPipe kept producing landmarks and the frame was not flagged | Hand detector marks the frame "occluded"; the live banner changes to "face covered by a hand" | Checked live; no labelled accuracy score |
| Head-angle names | Not verified | Ear-to-shoulder tilt moved roll (about +50 degrees); chin-down nod moved pitch (about +22 to +26 degrees); turn moved yaw (about +50 degrees before the face was lost) | Names verified on one participant; angles also move each other during large motions |

## Verification sessions: successes and failures

| Session | Action | Machine output | Interpretation |
| --- | --- | --- | --- |
| Low-light recording (21.9 s) | Normal movement in dim light | 21 unavailable or low-confidence intervals whose rows matched the chart bands; 0 observations; about 2.1 s analysable | Untracked time was reported as unavailable, not as no movement |
| Saved-video replay | Replay of the 21.8 s recording | 153 frames, matching the live run | Live and saved-video analysis agree |
| Live indicator (40 s) | Face the camera, turn, cover face, leave the frame, toggle overlay | Green reliable banner facing the camera; orange with "head turned"; orange with "face not detected" | Indicator and keys work |
| Hand over face | Palm over face, hand beside face, leave frame without a hand, blinks, brow raise, mouth opening | "face covered by a hand" for the palm; green for the hand beside the face; "face not detected" with no hand; normal movements unaffected | Occlusion works for the palm cases tested |
| Scripted head movements | Tilt, nod, turn | See "Head-angle names" above | Axis names verified |
| Review app | Open a recorded session and select observations | Video plays from the selected observation; stills and the timeline match the video | Video evidence works |
| Head nod | Nod chin down | Eyelid and eyebrow observations while pitch was about +22 to +26 degrees | **Likely artifact of head pitch; such observations carry a head-pitch note** |

## Implementation delivered

| Change | Problem addressed | Implementation |
| --- | --- | --- |
| Trained reliability gate | Rule-only gating is a weak guide to landmark accuracy | `extract_300vw.py`, `reliability_model.py`, `train_reliability.py`, `models/reliability.json` |
| Per-eye measures | Left and right need to be reported separately | `engine.py`, `events.py` |
| Observation rules and baselines | Neutral, repeatable movement observations | `events.py` |
| PS export | Required record format, summary and unavailable intervals | `ps_export.py` |
| Unavailable-interval labels | Untracked time must never read as "no movement" | `ps_export.py`: five reasons, stall detection, merging of contiguous intervals |
| Live tracking indicator | Operator needs to know if tracking is usable now | `observe.py`: banner, reason text, frame rate, landmark overlay toggle |
| Hand-over-face detection | Covered face still produced landmarks | `engine.py`: MediaPipe Hand Landmarker, `models/hand_landmarker.task` |
| Head-pitch note | Pitch distorts brow and eyelid measures | `events.py` |
| Camera backend | No assumption about the operating system | `engine.py` (`CAM_BACKEND`) |
| Frame-rate repair | Webcams can deliver fewer frames than they report, which makes saved video play too fast | `fix_fps.py` (runs automatically after `--record`) |
| Review app | Therapist review with video evidence | `review_app.py`: playable copy of the video, stills, therapist actions in `therapist_review.csv`, clinician notes in `notes.csv` |
| Session ID and timestamps | Shared format with the other algorithms | `--session-id`; timestamps as `HH:MM:SS.mmm` |

## Verification and remaining limitations

Verification so far was manual, on scripted development recordings by the developer. It checks that the implementation behaves as described, not how accurate it is.

Remaining limitations:

- Gentle eyebrow raises are missed by the current rule.
- Mouth-corner movement during jaw opening is flagged with a note but not suppressed.
- Head nods and large tilts can cause false eyelid and eyebrow observations; these are flagged with a head-pitch note.

## Next milestone

- Validate thresholds and confidence bands on labelled recordings of several people.
- Review together with the other two algorithms' outputs using the shared session ID and timestamp format.


## Run and reproduce

From the repository root in PowerShell, with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, do not activate; call `.\.venv\Scripts\python.exe` directly. The face landmarker, hand landmarker and reliability model are included in `models/`, so the tool runs offline once packages are installed.

```powershell
# Camera and landmark check
.\.venv\Scripts\python.exe smoke_test.py

# Live session with the tracking banner (q stops, l toggles the landmark overlay)
.\.venv\Scripts\python.exe observe.py --source cam --show --seconds 60 --out live1 --session-id S-2026-0001

# Same, also saving the raw video (consent required)
.\.venv\Scripts\python.exe observe.py --source cam --show --seconds 60 --record --out live1 --session-id S-2026-0001

# Saved video file
.\.venv\Scripts\python.exe observe.py --source path\to\clip.mp4 --out myclip --session-id S-2026-0002

# Rebuild the PS records for an existing session
.\.venv\Scripts\python.exe ps_export.py live1 --session-id S-2026-0001

# Review app
.\.venv\Scripts\python.exe -m streamlit run review_app.py
```

Each run writes `sessions/<name>/`:

| File | Content |
| --- | --- |
| `frames.csv` | Per-frame measurements, status, reasons and reliability score |
| `events.csv` | Observations with timing, baseline, peak, change, confidence and notes |
| `summary.json`, `meta.json` | Status shares, event counts and caveats; source, model and thresholds |
| `ps_observations.csv` | Observation records in the PS format |
| `ps_unavailable.csv` | Unavailable and low-confidence intervals with reasons |
| `ps_summary.json` | Counts and durations per movement type, analysable and unavailable time |
| `session.mp4` | Raw video, only with `--record` |
| `therapist_review.csv`, `notes.csv` | Therapist actions and clinician notes, kept apart from the machine output |

## Repository and evidence map

| Path | Purpose |
| --- | --- |
| `observe.py` | Runs a session on a camera or video, with the live view |
| `engine.py`, `features.py` | Landmark engine, measurements, hand-over-face detection, reliability features |
| `events.py` | Observation rules and session summary |
| `ps_export.py` | PS records and summary |
| `review_app.py` | Streamlit review interface |
| `fix_fps.py` | Repairs the frame rate of recorded video |
| `extract_300vw.py`, `reliability_model.py`, `train_reliability.py` | Build and train the reliability model |
| `smoke_test.py` | Quick camera and landmark check |
| `models/` | Face landmarker, hand landmarker and trained reliability model |

Datasets, recordings, session folders, notes and credentials stay outside Git (`sessions/`, `*.mp4` and `300VW*` are ignored). Only source code, the trained model weights and documentation are published. The 300VW dataset is for research use and is not included. Session files are not encrypted by the application.

Data and citations:

- Shen et al., "The First Facial Landmark Tracking in-the-Wild Challenge: Benchmark and Results", ICCV Workshops 2015.
- Chrysos et al., "Offline Deformable Face Tracking in Arbitrary Videos", ICCV Workshops 2015.
- Tzimiropoulos, "Project-Out Cascaded Regression with an Application to Face Alignment", CVPR 2015.
- Google MediaPipe Face Landmarker and Hand Landmarker (Tasks API).