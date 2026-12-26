"""Write the Problem Statement 3 record files for one session folder.
Usage: python ps_export.py <session_name> [--session-id S-2026-0142]
Writes ps_observations.csv, ps_unavailable.csv and ps_summary.json next to frames.csv.
If the session has gaze files, gaze intervals are added to the same three files (ids G-xxx and UG-xxx)."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LOW_FPS = 5                  # below this effective frame rate every observation is shown as Low confidence
HIGH, MEDIUM = 0.80, 0.60    # confidence bands (unvalidated defaults)
TURN_DEG = 30                # a lost face whose last tracked head angle exceeded this is reported as turned away
STALL_MS = 500               # a longer gap between frames is reported as tracking failed (no frames received)
UNAVAILABLE_ORDER = [
    ("occluded", {"occluded"}),
    ("face not detected", {"no_face", "face_cut_off"}),
    ("not observable (head turned, image left)", {"head_turned_image_left"}),
    ("not observable (head turned, image right)", {"head_turned_image_right"}),
    ("not observable (head down)", {"head_down"}),
    ("not observable (head up)", {"head_up"}),
    ("not observable (face turned away)", {"head_turned", "head_up_down"}),
    ("low confidence", {"dark", "blurry", "face_too_small", "model_score_low"}),
]
OBS_COLS = ["session_id", "event_id", "facial_region", "movement_description", "start_time", "end_time",
            "duration", "magnitude", "confidence", "tracking_status"]
UN_COLS = ["session_id", "interval_id", "start_time", "end_time", "duration", "tracking_status", "reason", "detail"]


def hms(ms):
    ms = int(round(ms))
    h, r = divmod(ms, 3600000)
    m, r = divmod(r, 60000)
    s, milli = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def band(c):
    return "High" if c >= HIGH else ("Medium" if c >= MEDIUM else "Low")


def category(reasons):
    rs = set(str(reasons).split("|")) if isinstance(reasons, str) else set()
    for name, keys in UNAVAILABLE_ORDER:
        if rs & keys:
            return name
    return "low confidence"


def describe(typ, side):
    if typ == "mouth_opening":
        return "mouth", "mouth opening"
    if typ.startswith("eyelid_closure"):
        return f"{side} eye", f"{side} eyelid closure ({typ.split('_')[-1]})"
    if typ == "eyebrow_raise":
        return f"{side} eyebrow", f"{side} eyebrow-region upward movement"
    return f"{side} eyebrow", f"{side} eyebrow-region downward movement"


def gaze_records(folder, session_id, fr, meta, low_fps):
    """Gaze rows in the same format as the facial ones. Returns (observations, unavailable, summary);
    summary is None when the session has no gaze files (older sessions or --no-gaze)."""
    path = folder / "gaze_intervals.csv"
    gm = meta.get("gaze")
    if not path.exists() or not gm:
        return [], [], None
    iv = pd.read_csv(path)
    c = gm.get("centre_yaw_pitch_deg")
    t = fr["t_ms"].to_numpy(float)
    have = c is not None and "gaze_yaw" in fr and "gaze_pitch" in fr
    gy = fr["gaze_yaw"].to_numpy(float) if have else None
    gp = fr["gaze_pitch"].to_numpy(float) if have else None
    obs, un, dur_by, un_by = [], [], {}, {}
    for r in iv.itertuples(index=False):
        a, b = float(r.start_ms), float(r.end_ms)
        if r.status == "valid":
            conf = float(r.confidence) if pd.notna(r.confidence) else float("nan")
            lvl = "Low" if (np.isnan(conf) or low_fps) else band(conf)
            what = "gaze towards camera" if r.direction == "towards camera" else (f"gaze directed {r.direction}" if r.direction in ("up", "down") else f"gaze directed to {r.direction}")
            mag = "n/a"
            if have:
                m = (t >= a) & (t < b) & np.isfinite(gy) & np.isfinite(gp)
                if m.any():
                    mag = round(float(np.median(np.hypot(gy[m] - c[0], gp[m] - c[1]))), 1)
            obs.append({
                "session_id": session_id, "event_id": f"G-{len(obs) + 1:03d}", "facial_region": "eyes",
                "movement_description": f"{what} detected" if lvl != "Low" else f"candidate event: {what} detected",
                "start_time": hms(a), "end_time": hms(b), "duration": round((b - a) / 1000, 2),
                "magnitude": mag, "confidence": ("n/a" if np.isnan(conf) else f"{conf:.2f}") + f" ({lvl})",
                "tracking_status": "valid" if lvl != "Low" else "low confidence"})
            d = dur_by.setdefault(str(r.direction), [0, 0.0])
            d[0] += 1
            d[1] += (b - a) / 1000
        else:
            raw = str(r.reason)
            if r.status == "low confidence":
                why = "gaze low confidence"
            elif raw.startswith("gaze centre calibration"):
                why = "gaze centre calibration (not scored)"
            else:
                why = "gaze not observable"
            un.append({"session_id": session_id, "interval_id": f"UG-{len(un) + 1:03d}", "start_time": hms(a),
                       "end_time": hms(b), "duration": round((b - a) / 1000, 2),
                       "tracking_status": "low confidence" if r.status == "low confidence" else "unavailable",
                       "reason": why, "detail": raw})
            un_by[raw] = round(un_by.get(raw, 0.0) + (b - a) / 1000, 2)
    valid_s = sum(v[1] for v in dur_by.values())
    summary = {
        "centre_calibration": gm.get("centre_calibration"),
        "direction_threshold_deg": gm.get("threshold_deg"),
        "valid_gaze_s": round(valid_s, 2),
        "unavailable_or_low_confidence_s": round(sum(un_by.values()), 2),
        "unavailable_or_low_confidence_by_reason_s": un_by,
        "directions": {k: {"count": v[0], "total_duration_s": round(v[1], 2),
                           "percent_of_valid_gaze_time": round(100 * v[1] / valid_s, 1) if valid_s > 0 else None}
                       for k, v in dur_by.items()},
        "notes": [
            "Gaze direction is the model's estimate of where the eyes point, relative to this session's own centre.",
            "left and right are sides of the unmirrored video image (the person's own left appears as image right).",
            "Gaze magnitude is the median angle in degrees away from the session centre.",
            "No attention, interest, emotion or intent is inferred. Unavailable gaze is not 'looked away'.",
            "Research use only (the gaze model's training data licence is non-commercial); adult data, not tested on children.",
        ]}
    return obs, un, summary


def export_session(folder, session_id):
    folder = Path(folder)
    fr = pd.read_csv(folder / "frames.csv")
    ev = pd.read_csv(folder / "events.csv")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8-sig"))
    fps = meta.get("effective_fps")
    low_fps = fps is not None and fps < LOW_FPS

    t = fr["t_ms"].to_numpy(float)
    step = float(np.median(np.diff(t))) if len(t) > 1 else 33.0
    gaps = np.diff(t, append=t[-1] + step)
    stall = gaps > max(3 * step, STALL_MS)
    dt = np.where(stall, step, gaps)          # time credited to the frame itself
    ok = (fr["status"] == "ok").to_numpy()

    # ---- observations
    obs = []
    for k, r in enumerate(ev.itertuples(index=False), start=1):
        side = r.side if isinstance(r.side, str) else ""
        region, what = describe(r.type, side)
        c = float(r.confidence) if pd.notna(r.confidence) else float("nan")
        lvl = "Low" if (np.isnan(c) or low_fps) else band(c)
        conf_txt = "n/a" if np.isnan(c) else f"{c:.2f}"
        obs.append({
            "session_id": session_id, "event_id": f"F-{k:03d}", "facial_region": region,
            "movement_description": f"{what} detected" if lvl != "Low" else f"candidate event: {what} detected",
            "start_time": hms(r.start_ms), "end_time": hms(r.start_ms + r.duration_ms),
            "duration": round(r.duration_ms / 1000, 2), "magnitude": round(abs(float(r.change)), 3),
            "confidence": f"{conf_txt} ({lvl})",
            "tracking_status": "valid" if lvl != "Low" else "low confidence",
            "_what": what, "_start": float(r.start_ms), "_low": lvl == "Low"})
    obs_df = pd.DataFrame(obs)
    g_obs, g_un, g_sum = gaze_records(folder, session_id, fr, meta, low_fps)
    pd.DataFrame([{k: o[k] for k in OBS_COLS} for o in obs] + g_obs, columns=OBS_COLS).to_csv(
        folder / "ps_observations.csv", index=False)

    # ---- unavailable intervals
    reasons = fr["reasons"].fillna("")
    cats = [None if s == "ok" else category(x) for s, x in zip(fr["status"], reasons)]
    runs, i = [], 0
    while i < len(cats):
        if cats[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < len(cats) and cats[j + 1] == cats[i] and not stall[j]:
            j += 1
        runs.append((i, j, cats[i]))
        i = j + 1
    yaw = fr["yaw"].to_numpy(float) if "yaw" in fr else np.full(len(fr), np.nan)
    pitch = fr["pitch"].to_numpy(float) if "pitch" in fr else np.full(len(fr), np.nan)

    recs = []   # (start_ms, end_ms, reason, detail)
    for i, j, cat in runs:
        raw = Counter(reasons.iloc[i:j + 1]).most_common(1)[0][0]
        if cat == "face not detected" and i > 0 and (abs(yaw[i - 1]) > TURN_DEG or abs(pitch[i - 1]) > TURN_DEG):
            ly, lp = np.nan_to_num(yaw[i - 1]), np.nan_to_num(pitch[i - 1])
            if abs(lp) >= abs(ly):                # the last tracked pose says which way the head went (down = positive pitch)
                cat = "not observable (head down)" if lp > 0 else "not observable (head up)"
            else:                                 # negative yaw = image left, positive = image right (same sides as the live view)
                cat = "not observable (head turned, image right)" if ly > 0 else "not observable (head turned, image left)"
            raw = f"{raw} (last tracked head angle beyond {TURN_DEG} deg)"
        recs.append((t[i], t[j] + dt[j], cat, raw))
    for i in np.flatnonzero(stall):
        recs.append((t[i] + step, t[i] + gaps[i], "tracking failed (no frames received)", "no_frames"))
    recs.sort(key=lambda x: x[0])
    merged = []                           # one continuous episode with one label = one interval
    for rec in recs:
        if merged and merged[-1][2] == rec[2] and rec[0] - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], rec[1]), rec[2], merged[-1][3])
        else:
            merged.append(rec)
    recs = merged
    un = []
    for n, (a, b, cat, raw) in enumerate(recs, start=1):
        un.append({"session_id": session_id, "interval_id": f"U-{n:03d}", "start_time": hms(a),
                   "end_time": hms(b), "duration": round((b - a) / 1000, 2),
                   "tracking_status": "low confidence" if cat == "low confidence" else "unavailable",
                   "reason": cat, "detail": raw})
    pd.DataFrame(un + g_un, columns=UN_COLS).to_csv(folder / "ps_unavailable.csv", index=False)

    # ---- session summary (percentages use analysable time as the denominator)
    total_s = float(t[-1] - t[0] + step) / 1000
    ana_s = float(dt[ok].sum()) / 1000
    lowc_s = sum((b - a) for a, b, c, _ in recs if c == "low confidence") / 1000
    by_reason = {}
    for a, b, c, _ in recs:
        by_reason[c] = round(by_reason.get(c, 0.0) + (b - a) / 1000, 2)
    mv = {}
    if len(obs_df):
        nbins = max(1, int(np.ceil(total_s / 60)))
        for what, g in obs_df.groupby("_what"):
            dur = float(g["duration"].sum())
            bins = np.bincount((g["_start"] // 60000).astype(int), minlength=nbins)
            mv[what] = {"count": int(len(g)), "candidate_events_low_confidence": int(g["_low"].sum()),
                        "total_duration_s": round(dur, 2),
                        "percent_of_analysable_time": round(100 * dur / ana_s, 1) if ana_s > 0 else None,
                        "max_magnitude": round(float(g["magnitude"].max()), 3),
                        "count_per_minute": [int(x) for x in bins]}
    summary = {
        "session_id": session_id, "source": meta.get("source"), "effective_fps": fps,
        "low_frame_rate": bool(low_fps),
        "total_duration_s": round(total_s, 2), "analysable_s": round(ana_s, 2),
        "low_confidence_s": round(lowc_s, 2),
        "unavailable_s": round(max(total_s - ana_s - lowc_s, 0.0), 2),
        "unavailable_or_low_confidence_by_reason_s": by_reason,
        "movements": mv,
        "notes": [
            "Observations are geometric measurements of facial landmarks relative to this session's own baseline.",
            "No emotion, intent or clinical meaning is inferred.",
            "Magnitude is the change relative to baseline, normalised by inter-eye distance.",
            "Intervals where tracking is unreliable are unavailable or low confidence; they are not 'no movement'.",
            "Confidence bands are default cut-offs and are not validated. Candidate events are for review.",
        ]}
    if g_sum is not None:
        summary["gaze"] = g_sum
    (folder / "ps_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gz_txt = f" + gaze: {len(g_obs)} observations, {len(g_un)} unavailable intervals" if g_sum is not None else ""
    print(f"PS records: {len(obs)} observations, {len(un)} unavailable intervals{gz_txt} -> {folder}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--session-id", default="S-TEST")
    a = ap.parse_args()
    export_session(HERE / "sessions" / a.session, a.session_id)