# Facial Movement Observation (Saachivya Medical, PS3)

A local, offline tool that tracks facial landmarks from a live laptop camera or a saved video and writes **neutral, timestamped observations of facial movement, each with a confidence value**, plus a session summary, a timeline and video evidence for therapist review.

**Developer:** Sri Sai Jayanth Tamtam | **Progress updated:** 25 December 2026

**Current milestone:** Every item in the PS3 acceptance table is implemented and was checked on development recordings.

The tool runs locally on a Windows laptop CPU with no cloud processing. It describes facial geometry only. It does not infer emotion, intent, empathy, social interest and it does not score movement as better or worse. Intervals that cannot be tracked are reported as unavailable, never as "no movement".

Sessions also record **gaze direction** (which way the eyes point relative to the camera image), as geometry only; see "Gaze direction" below.

| Area | Completed and verified | Current status / next work |
| --- | --- | --- |
| Landmarks and measurements | MediaPipe Face Landmarker (478 points); mouth opening and width; left and right eyelid opening; left and right brow-to-eye-corner distance; head pitch, yaw and roll | Implemented; works on live camera and saved video |
| Gaze direction | Face landmarks to a small neural network that estimates eye yaw and pitch; centre set by a steady look at the camera lens; direction intervals written next to the facial records and in the PS files | Implemented; on by default; spot-checked on one adult, no accuracy score; research use only (see licence note) |
| Reliability model | NumPy gradient-boosted trees; video-wise cross-validated balanced accuracy **0.817** vs 0.649 for the rule-based gate | Completed; weights in `models/reliability.json` |
| Observations | Seven rule types compared with each session's own baseline; start, end, duration, magnitude and confidence; left and right eyes reported separately | Implemented; thresholds are unvalidated defaults |
| Unavailable intervals | Face not detected, face turned away, occluded (hand over face), low confidence, tracking failed (no frames received) | Implemented; all five reasons appeared in test recordings |
| PS records | `ps_observations.csv`, `ps_unavailable.csv` and `ps_summary.json` in the PS record format; percentages use analysable time | Implemented; checked on development sessions |
| Live view | Camera preview, optional landmark overlay (key `l`), **TRACKING RELIABLE / UNRELIABLE** banner with the reason | Implemented; checked live |
| Review app | Summary, timeline, observation table, video that opens at the selected observation with start/peak/end stills, therapist review and clinician notes in separate files | Implemented; video start and stills checked against a recorded session |
| Recording and saved video | `--record` saves raw video (consent required); `fix_fps.py` repairs the frame rate; replay of a 21.8-second saved clip matched the live run | Implemented |
| Camera backend | DirectShow on Windows, OpenCV default elsewhere | Implemented; tested on Windows only |
| Automated verification | `smoke_test.py` (camera and landmark check) only | Other checks were manual on scripted recordings; no automated test suite |

## Reliability model

| Item | Detail |
| --- | --- |
| Purpose | Predict from capture conditions whether landmarks on a frame are likely to be accurate |
| Label | A frame is reliable when the landmark error is at most **0.06 x the distance between the eyes** |
| Inputs | Head pitch, yaw, roll, eye distance in pixels, face area, distance from the frame edge, brightness, sharpness. Facial movement is deliberately not an input |
| Evaluation | Cross-validated by video; balanced accuracy **0.817** vs **0.649** for the rule-based gate. Trained on adult video; not tested on children |
| Output | A score per frame and a cut-off (**0.299**) that separates `ok` from `low` frames. This is a model score, not a calibrated probability |

## Gaze direction

| Item | Detail |
| --- | --- |
| Purpose | Report which way the eyes point (towards camera, image left, image right, up, down) as timed intervals. Nothing is inferred about attention, interest, emotion or intent |
| Method | The same face landmarks feed a ResNet18 gaze model that returns eye yaw and pitch. The model and the `gaze/` code come from the Eye-Gaze project by Kaif (see Citations); `gaze_track.py` connects them to this tool |
| Centre | The person looks at the camera lens; a steady look of 3 s sets the session centre. If no steady look happens within 20 s of readable time, angles are used relative to the camera and the session says so |
| Direction | More than 10 degrees from the centre in yaw or pitch gives a direction; otherwise "towards camera". Left and right are sides of the unmirrored video image, so the person's own left appears as "image right" |
| Smoothing | The middle of the last few readings is used; a blink and the 0.25 s after it are not read; a 0.4 s or shorter gap between two intervals of the same direction is merged |
| Unavailable | No face, head turned beyond 40 degrees yaw or 35 pitch, eyelids closing or too narrow, low tracking. These are reported as unavailable, never as "looked away" |
| Evidence | Three spot checks on one adult (right, left and up matched what the person did on screen). The source project reports about 7.4 degrees mean angle error on its own test set. No accuracy figure for this tool |
| Frame rate | Gaze adds no measurable delay; the frame rate is set by the camera |
| Limits | Trained on adult video; not tested on children. "Down" is weak because lowered eyelids often make the eyes unreadable. The model was trained on data licensed for non-commercial research only, so the gaze weights are for research use; they are not stored in this repository |

## Measurements and observation rules

Baselines are each session's own typical values on reliable frames (median, or the 75th percentile open level for eyelids). They are not a clinical "neutral face". Only reliable frames are used for baselines and observations.

| Observation | Measure | Rule (unvalidated default) | Minimum duration |
| --- | --- | --- | --- |
| Mouth opening | Lip gap / eye distance | Above baseline by at least 0.09, or by 2 robust standard deviations of the session if larger | 200 ms |
| Eyelid closure, left and right | Eyelid opening / eye distance | Below half of the typical open level; brief under 500 ms, sustained 500 ms or longer | 50 ms |
| Eyebrow-region upward / downward movement, left and right | Brow-to-eye-corner distance | Above 1.15x or below 0.88x baseline | 200 ms |

Active runs separated by less than 150 ms are merged.

An eyelid closure whose opening stays above 20% of the session's typical open level at its deepest point carries a "partial closure" note, because a downward glance can look like this.

**Confidence** is the mean reliability-model score over the observation, shown as High (0.80 or more), Medium (0.60 to 0.79) or Low (below 0.60). When the effective frame rate is below 5 fps every observation is shown as Low. Low-confidence items are named "candidate event: ..." and flagged for review, not shown as facts.

**Tracking status rules** (placeholder thresholds):

| Reason | Rule |
| --- | --- |
| Face not detected | No landmarks returned |
| Face turned away | Face lost after the last head angle exceeded 30 degrees, or head yaw above 45 or pitch above 35 degrees |
| Occluded | At least 50% of one hand's 21 points inside the face box (MediaPipe Hand Landmarker); the last face box is used for up to 2 s if the face is lost |
| Low confidence | Brightness below 50, sharpness below 20, face too small (eye distance below 40 px), head roll above 30 degrees, or model score below the cut-off |
| Tracking failed | Gap between frames above 500 ms: "tracking failed (no frames received)" |

When a frame is not reliable and the head is turned 20 degrees or more sideways, or tilted 15 degrees or more up or down, it is labelled by the head position ("head turned, image left", "head turned, image right", "head down", "head up") instead of "blurry" or "landmarks may be inaccurate". Image left and right are sides of the video picture. Intervals with these labels are reported as not observable.

## Development results

| Trial / change | Before | After / finding | What the comparison supports |
| --- | --- | --- | --- |
| Brow measure | Brow raises were duplicated by blinks | Brow gap measured from the eye-corner midpoint (landmarks 33/133 and 263/362); blinks no longer duplicate brow raises | Checked on development recordings; no labelled accuracy score |
| Frame stalls | A camera stall drew a flat line across the chart and looked like data | Gaps above 500 ms are labelled "tracking failed"; chart lines break at gaps. A 1.77 s stall was labelled correctly | Checked on one low-light recording |
| Turn-away label | Head tilt (roll) was grouped with "turned away"; a short tilt in a low-light recording was labelled turned away | Only head turn and up/down count as turned away; tilt is a low-confidence reason | Checked on a scripted turn |
| Interval fragments | One head turn produced 13 rows in 1.3 s | Contiguous intervals with the same label are merged: 5 rows, same total time | Checked on the same scripted turn |
| Hand over face | MediaPipe kept producing landmarks and the frame was not flagged | Hand detector marks the frame "occluded"; the live banner changes to "face covered by a hand" | Checked live; no labelled accuracy score |
| Head-angle names | - | Ear-to-shoulder tilt moved roll (about +50 degrees); chin-down nod moved pitch (about +22 to +26 degrees); turn moved yaw (about +50 degrees before the face was lost) | Names verified on one participant; angles also move each other during large motions |

## Verification sessions: successes and failures

| Session | Action | Machine output | Interpretation |
| --- | --- | --- | --- |
| Low-light recording (21.9 s) | Normal movement in dim light | 21 unavailable or low-confidence intervals whose rows matched the chart bands; 0 observations; about 2.1 s analysable | Untracked time was reported as unavailable, not as no movement |
| Saved-video replay | Replay of the 21.8 s recording | 153 frames, matching the live run | Live and saved-video analysis agree |
| Live indicator (40 s) | Face the camera, turn, cover face, leave the frame, toggle overlay | Green reliable banner facing the camera; orange with "head turned"; orange with "face not detected" | Indicator and keys work |
| Hand over face | Palm over face, hand beside face, leave frame without a hand, blinks, brow raise, mouth opening | "face covered by a hand" for the palm; green for the hand beside the face; "face not detected" with no hand; normal movements unaffected | Occlusion works for the palm cases tested |
| Scripted head movements | Tilt, nod, turn | See "Head-angle names" above | Axis names verified |
| Review app | Open a recorded session and select observations | Video plays from the selected observation; stills and the timeline match the video | Video evidence works |
| Head nod | Nod chin down | Eyelid and eyebrow observations while pitch was about +22 to +26 degrees | Likely artifact of head pitch; such observations carry a head-pitch note |

## Implementation delivered

| Change | Problem addressed | Implementation |
| --- | --- | --- |
| Trained reliability gate | Rule-only gating is a weak guide to landmark accuracy | `make_training_data.py`, `reliability_model.py`, `train_reliability.py`, `models/reliability.json` |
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
- Wide mouth openings can cause false eyebrow-lowering observations.
- A brief false eyelid closure can appear in the first frames of a session.
- Head nods and large tilts can cause false eyelid and eyebrow observations; these are flagged with a head-pitch note.
- Gaze direction was checked only by spot checks on one adult; very short intervals can still flicker, and looking down is often unavailable.
- Gaze weights are for non-commercial research use only and must be copied into `models/` separately.

## Next milestone

- Validate thresholds and confidence bands on labelled recordings of several people.
- Review together with the other two algorithms' outputs using the shared session ID and timestamp format.


## Run and reproduce

From the repository root in PowerShell, with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Gaze direction is on by default and needs two extra things that are not in `requirements.txt`: the CPU build of PyTorch, and the gaze model file.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Copy `mpii_resnet18.pt` (from the Eye-Gaze project) into `models/`. Its SHA-256 should be `97bd6ae6c1d66521a140f4798f56379bdd1fa5c93a3d2b3ced8c6087fa52dd19`. Add `--no-gaze` to `observe.py` to run without gaze.

If PowerShell blocks `Activate.ps1`, do not activate; call `.\.venv\Scripts\python.exe` directly. The face landmarker, hand landmarker and reliability model are included in `models/`, so the tool runs offline once packages are installed (the gaze model file is added separately, as above).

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
| `gaze_intervals.csv`, `gaze_summary.json` | Gaze direction intervals (start, end, direction, status, confidence, reason) and a summary with the centre status |
| `summary.json`, `meta.json` | Status shares, event counts and caveats; source, model and thresholds |
| `ps_observations.csv` | Observation records in the PS format; gaze intervals follow as `G-xxx` rows |
| `ps_unavailable.csv` | Unavailable and low-confidence intervals with reasons; gaze gaps follow as `UG-xxx` rows |
| `ps_summary.json` | Counts and durations per movement type, analysable and unavailable time, and a `gaze` block |
| `session.mp4` | Raw video of the session |
| `therapist_review.csv`, `notes.csv` | Therapist actions and clinician notes, kept apart from the machine output |

## Repository and evidence map

| Path | Purpose |
| --- | --- |
| `observe.py` | Runs a session on a camera or video, with the live view |
| `engine.py`, `features.py` | Landmark engine, measurements, hand-over-face detection, reliability features |
| `events.py` | Observation rules and session summary |
| `gaze_track.py`, `gaze/` | Gaze direction: connects the gaze model to the tool; `gaze/` is the model code from the Eye-Gaze project (see Citations) |
| `ps_export.py` | PS records and summary |
| `review_app.py` | Streamlit review interface |
| `fix_fps.py` | Repairs the frame rate of recorded video |
| `make_training_data.py`, `reliability_model.py`, `train_reliability.py` | Build and train the reliability model |
| `smoke_test.py` | Quick camera and landmark check |
| `eval_landmarks.py`, `eval_facelock.py`, `eval_brow.py`, `eval_eyelid.py` | Measure landmark accuracy, face lock, and brow and eyelid agreement on held-out test videos |
| `models/` | Face landmarker, hand landmarker and trained reliability model |

Citations:

- Google MediaPipe Face Landmarker and Hand Landmarker (Tasks API).
- Eye-Gaze project by Kaif (github.com/mohammadkaif-28/Eye-Gaze-Attention-Observation, commit d2c05a2): gaze model code in `gaze/` and the ResNet18 weights.