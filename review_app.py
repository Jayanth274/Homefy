"""Local review screen.  Run:  python -m streamlit run review_app.py
Shows one processed session: summary, timeline, observations, video frames at each observation, therapist review.
Therapist actions and notes go to separate files (therapist_review.csv, notes.csv) and are never mixed into
the system's observations."""
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from events import fmt_ms

SESS = Path(__file__).resolve().parent / "sessions"
st.set_page_config(page_title="Facial movement review", layout="wide")
st.title("Facial movement observation: session review")
st.caption("Neutral geometric measurements relative to this session's own baseline. "
           "No emotion or clinical inference is made. All data stays on this computer.")

names = sorted([p.name for p in SESS.glob("*") if (p / "frames.csv").exists() and (p / "events.csv").exists()],
               reverse=True)
if not names:
    st.warning("No processed sessions found. Run observe.py first.")
    st.stop()
name = st.sidebar.selectbox("Session", names)
folder = SESS / name


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}


def read_csv(p):
    return pd.read_csv(p) if p.exists() else None


def to_ms(s):
    h, m, rest = str(s).split(":")
    return ((int(h) * 60 + int(m)) * 60 + float(rest)) * 1000


frames = pd.read_csv(folder / "frames.csv")
events = pd.read_csv(folder / "events.csv")
summary = read_json(folder / "summary.json")
meta = read_json(folder / "meta.json")
ps_sum = read_json(folder / "ps_summary.json")
obs = read_csv(folder / "ps_observations.csv")
unav = read_csv(folder / "ps_unavailable.csv")
if unav is not None:      # gaze gaps (UG- rows) are shown under Gaze direction, not in the face timeline or table
    unav = unav[~unav["interval_id"].astype(str).str.startswith("UG-")].reset_index(drop=True)
gaze = read_csv(folder / "gaze_intervals.csv")          # only present for sessions recorded with --gaze
gaze_sum = read_json(folder / "gaze_summary.json")

def interval_frames(a_ms, b_ms):
    """Show the video frames at the start, middle and end of one interval (found by frame number)."""
    vid = folder / "session.mp4"
    if not vid.exists() and meta.get("source") not in (None, "cam") and Path(meta["source"]).exists():
        vid = Path(meta["source"])
    if not vid.exists():
        st.info("No video was saved for this session, so there is no frame to show.")
        return
    picks = []
    for label, ms in (("start", a_ms), ("middle", (a_ms + b_ms) / 2), ("end", max(a_ms, b_ms - 1))):
        i = (frames["t_ms"] - ms).abs().idxmin()
        picks.append((label, int(frames.loc[i, "frame"]), float(frames.loc[i, "t_ms"])))
    cap = cv2.VideoCapture(str(vid))
    for col, (label, n, t_ms) in zip(st.columns(3), picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, img = cap.read()
        if ok:
            col.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"{label}: frame {n}, {t_ms / 1000:.2f} s")
        else:
            col.warning(f"Could not read frame {n}.")
    cap.release()


def playable_copy(src):
    """Browser-playable (VP8 .webm) copy of the recorded video: same frames, same fps."""
    dst = src.with_name("session_play.webm")
    if dst.exists() and dst.stat().st_size > 0 and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"VP80"), fps or 30, (w, h))
    if not wr.isOpened():
        cap.release()
        dst.unlink(missing_ok=True)
        return None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        wr.write(img)
    wr.release()
    cap.release()
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.unlink(missing_ok=True)
    return None

# ---------- summary ----------
if ps_sum:
    c = st.columns(5)
    c[0].metric("Session length", f"{ps_sum.get('total_duration_s', 0):.1f} s")
    c[1].metric("Analysable", f"{ps_sum.get('analysable_s', 0):.1f} s")
    c[2].metric("Low confidence", f"{ps_sum.get('low_confidence_s', 0):.1f} s")
    c[3].metric("Unavailable", f"{ps_sum.get('unavailable_s', 0):.1f} s")
    c[4].metric("Effective fps", f"{ps_sum.get('effective_fps') or 0:.1f}")
    if ps_sum.get("low_frame_rate"):
        st.warning("Low frame rate (under 5 fps). Brief movements such as blinks may be missed or mis-measured, "
                   "and every observation is shown as a low-confidence candidate. Improve lighting and re-record.")
else:
    share = summary.get("status_share_pct", {})
    dur = summary.get("duration_s", float(frames["t_ms"].max() - frames["t_ms"].min()) / 1000)
    c = st.columns(6)
    c[0].metric("Duration", fmt_ms(dur * 1000))
    c[1].metric("Frames", len(frames))
    c[2].metric("Average fps", f"{len(frames) / max(dur, 1e-9):.1f}")
    c[3].metric("ok frames", f"{share.get('ok', 0)}%")
    c[4].metric("low confidence", f"{share.get('low_confidence', 0)}%")
    c[5].metric("not observable", f"{share.get('not_observable', 0)}%")
    if len(frames) / max(dur, 1e-9) < 5:
        st.warning("Low frame rate (under 5 fps). Improve lighting and re-record.")

mv = ps_sum.get("movements", {}) if ps_sum else {}
if mv:
    st.subheader("Session summary by movement type")
    st.dataframe(pd.DataFrame([{
        "movement": k, "count": v["count"], "candidate events (low confidence)": v["candidate_events_low_confidence"],
        "total duration (s)": v["total_duration_s"], "% of analysable time": v["percent_of_analysable_time"],
        "max magnitude": v["max_magnitude"], "count per minute": ", ".join(map(str, v["count_per_minute"]))}
        for k, v in mv.items()]), hide_index=True)
    st.caption("Percentages use analysable time as the denominator. Unavailable or low-confidence time is not "
               "'no movement'.")
with st.expander("How to read this (limits)"):
    for n in (ps_sum.get("notes") if ps_sum else summary.get("notes", [])) or []:
        st.write("- " + n)
    st.write("- Confidence is the reliability model's score for the frames in an observation (0 to 1). "
             "It is not the probability that a movement really happened.")

# ---------- therapist review file ----------
review_path = folder / "therapist_review.csv"
REVIEW_COLS = ["saved_at", "event_id", "action", "corrected_description", "note"]
review = pd.read_csv(review_path) if review_path.exists() else pd.DataFrame(columns=REVIEW_COLS)
status_map = {}
for r in review.itertuples():
    status_map[r.event_id] = {"Dismiss": "dismissed", "Correct": "corrected", "Annotate": "annotated"}.get(r.action, r.action)

# ---------- observations ----------
ev = events.copy()
if obs is not None and len(obs) == len(ev):
    for col in ["event_id", "facial_region", "movement_description", "start_time", "end_time", "duration",
                "magnitude", "confidence", "tracking_status"]:
        ev[col] = obs[col].values
else:
    ev["event_id"] = [f"F-{i + 1:03d}" for i in range(len(ev))]
    ev["facial_region"] = ev["side"].fillna("")
    ev["movement_description"] = ev["description"]
    ev["start_time"] = ev["start_ms"].map(fmt_ms)
    ev["end_time"] = ev["end_ms"].map(fmt_ms)
    ev["duration"] = (ev["duration_ms"] / 1000).round(2)
    ev["magnitude"] = ev["change"].abs().round(3)
    ev["tracking_status"] = "n/a"
ev["therapist_status (separate file)"] = ev["event_id"].map(status_map).fillna("")
if len(ev):
    types = sorted(ev["type"].unique())
    pick_types = st.sidebar.multiselect("Observation types", types, default=types)
    ev = ev[ev["type"].isin(pick_types)].reset_index(drop=True)

# ---------- timeline ----------
st.subheader("Timeline")
group = st.radio("Show", ["Measurements (units of eye-to-eye distance)", "Head angles (degrees)"], horizontal=True)
if group.startswith("Measurements"):
    cols = [x for x in ["mouth_open", "right_eye_num", "left_eye_num", "brow_gap_r", "brow_gap_l"]
            if x in frames]
    default = [x for x in ["mouth_open", "right_eye_num", "brow_gap_r"] if x in cols]
else:
    cols = [x for x in ["pitch", "yaw", "roll"] if x in frames]
    default = cols
sel = st.multiselect("Lines", cols, default=default)
t = frames["t_ms"].to_numpy(float) / 1000.0
fig = go.Figure()
gaps = np.flatnonzero(np.diff(t) > 0.5) + 1
tx = np.insert(t, gaps, t[gaps - 1])
for col in sel:
    y = np.insert(frames[col].to_numpy(float), gaps, np.nan)
    fig.add_trace(go.Scatter(x=tx, y=y, mode="lines", name=col, connectgaps=False))


def spans(mask):
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


if unav is not None:
    for r in unav.head(300).itertuples():
        color = "rgba(150,150,150,0.30)" if r.tracking_status == "low confidence" else "rgba(220,0,0,0.25)"
        fig.add_vrect(x0=to_ms(r.start_time) / 1000, x1=to_ms(r.end_time) / 1000,
                      fillcolor=color, line_width=0, layer="below")
else:
    for status, color in (("low_confidence", "rgba(150,150,150,0.30)"), ("not_observable", "rgba(220,0,0,0.25)")):
        for a, z in spans((frames["status"] == status).to_numpy())[:300]:
            fig.add_vrect(x0=t[a], x1=t[z], fillcolor=color, line_width=0, layer="below")
for r in ev.itertuples():
    fig.add_vrect(x0=r.start_ms / 1000, x1=max(r.end_ms, r.start_ms + 30) / 1000,
                  fillcolor="rgba(0,100,255,0.18)", line_width=0, layer="below")
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="seconds")
st.plotly_chart(fig)
st.caption("Grey = low confidence, red = unavailable (occluded, not observable, face not detected, tracking failed), "
           "blue = observation. "
           + ("Head-angle axis names come from the MediaPipe matrix and have not been verified."
              if group.startswith("Head") else ""))

# ---------- gaze direction (only for sessions recorded with --gaze) ----------
if gaze is not None and len(gaze):
    st.subheader("Gaze direction")
    gstate = str(meta.get("gaze", {}).get("centre_calibration", "unknown"))
    if gstate.startswith("camera-relative"):
        st.info("The gaze centre could not be set (no steady look at the camera lens), so directions are given "
                "relative to the camera axis and are less reliable.")
    elif not gstate.startswith(("ok", "skipped")):
        st.warning(f"The gaze centre was not set ({gstate}), so no gaze direction could be read in this session.")
    order = ["image left", "image right", "up", "down", "towards camera", "unavailable"]
    colors = {"image left": "#1f77b4", "image right": "#ff7f0e", "up": "#2ca02c", "down": "#9467bd",
              "towards camera": "#17becf", "unavailable": "rgba(150,150,150,0.45)"}
    gfig = go.Figure()
    for d in order:
        g = gaze[gaze["direction"] == d]
        if len(g):
            gfig.add_trace(go.Bar(x=g["duration_s"], base=g["start_ms"] / 1000, y=[d] * len(g), orientation="h",
                                  marker_color=colors[d], showlegend=False, customdata=g[["start_ms"]].to_numpy() / 1000,
                                  hovertemplate="%{y}: from %{customdata[0]:.1f} s, lasting %{x:.2f} s<extra></extra>"))
    gfig.update_yaxes(categoryorder="array", categoryarray=order[::-1])
    gfig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="seconds", bargap=0.25,
                       xaxis_range=[float(t.min()), float(t.max())])
    st.plotly_chart(gfig)
    gd = gaze_sum.get("directions", {})
    if gd:
        st.dataframe(pd.DataFrame([{"direction": k, "seconds": round(v["seconds"], 1),
                                    "% of readable gaze time": round(v["percent"], 1)} for k, v in gd.items()]),
                     hide_index=True)
    st.caption("Direction is the model's estimate of where the eyes point, named by the side of the video picture "
               "(image left = the person's own right). It says nothing about attention, interest or intent. "
               "Unavailable means gaze could not be read (eyes closed or very narrow, face turned, poor tracking, "
               "or the centre-setting period), not that the person looked away. The centre is set from a steady look "
               "at the camera lens at the start. Trained on adult data, not tested on children.")
    with st.expander("Gaze intervals (click a row to see its frames)", expanded=True):
        gt = gaze.copy()
        gt["start"], gt["end"] = gt["start_ms"].map(fmt_ms), gt["end_ms"].map(fmt_ms)
        sel = st.dataframe(gt[["start", "end", "duration_s", "direction", "confidence", "reason"]], hide_index=True,
                           on_select="rerun", selection_mode="single-row", key="gaze_tbl")
        if sel.selection.rows:
            g = gaze.iloc[sel.selection.rows[0]]
            interval_frames(float(g["start_ms"]), float(g["end_ms"]))
        else:
            st.caption("Click a row to see the video frames of that interval.")

# ---------- unavailable intervals ----------
if unav is not None:
    st.subheader(f"Face tracking: unavailable or low-confidence intervals ({len(unav)})")
    if len(unav):
        sel = st.dataframe(unav[["interval_id", "start_time", "end_time", "duration", "tracking_status", "reason", "detail"]],
                           hide_index=True, on_select="rerun", selection_mode="single-row", key="unav_tbl")
        st.caption("These intervals are not 'no movement': nothing could be measured reliably here. "
                   "Click a row to see the video frames of that interval.")
        if sel.selection.rows:
            u = unav.iloc[sel.selection.rows[0]]
            interval_frames(to_ms(u["start_time"]), to_ms(u["end_time"]))
    else:
        st.info("The whole session was tracked reliably.")

# ---------- observations table ----------
st.subheader(f"Observations ({len(ev)})")
if len(ev):
    show = ["event_id", "facial_region", "movement_description", "start_time", "end_time", "duration", "magnitude",
            "confidence", "tracking_status", "therapist_status (separate file)", "note"]
    sel = st.dataframe(ev[[x for x in show if x in ev]], hide_index=True,
                       on_select="rerun", selection_mode="single-row", key="obs_tbl")
    if sel.selection.rows:
        o = ev.iloc[sel.selection.rows[0]]
        interval_frames(float(o["start_ms"]), float(o["end_ms"]))
    else:
        st.caption("Click a row to see the video frames of that observation.")
    st.download_button("Download events.csv", events.to_csv(index=False), file_name=f"{name}_events.csv")
    if obs is not None:
        st.download_button("Download PS observations", obs.to_csv(index=False), file_name=f"{name}_ps_observations.csv")
else:
    st.info("No observations in this session.")

# ---------- frames at an observation ----------
st.subheader("Video frames at an observation")
video = folder / "session.mp4"
if not video.exists() and meta.get("source") not in (None, "cam") and Path(meta["source"]).exists():
    video = Path(meta["source"])
if not len(ev):
    pass
elif not video.exists():
    st.info("No video was saved for this session (default, for privacy). Re-run observe.py with --record to review frames.")
else:
    labels = [f"{r.event_id}  {r.start_time}  {r.movement_description}" for r in ev.itertuples()]
    k = st.selectbox("Observation", range(len(ev)), format_func=lambda i: labels[i])
    r = ev.loc[k]
    end_idx = (frames["t_ms"] - r["end_ms"]).abs().idxmin()
    picks = (("start", int(r["start_frame"])), ("peak", int(r["peak_frame"])), ("end", int(frames.loc[end_idx, "frame"])))

    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()
    with st.spinner("Preparing playable video (first time only)..."):
        play = playable_copy(video)
    if play is not None and vfps > 0:
        t0 = int(r["start_frame"]) / vfps
        st.video(str(play), format="video/webm", start_time=t0)
        st.caption(f"Opens at this observation: session time {r['start_time']}, frame {int(r['start_frame'])} "
                   f"({t0:.2f} s into the video).")
    else:
        st.warning("Could not make a browser-playable copy of the video. The frames below are still exact.")

    cap = cv2.VideoCapture(str(video))
    cc = st.columns(3)
    for col, (label, n) in zip(cc, picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, img = cap.read()
        if ok:
            col.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"{label}: frame {n}")
        else:
            col.warning(f"Could not read frame {n}.")
    cap.release()
    st.caption("Frames are located by frame number, so they stay correct even if the camera stalled.")

# ---------- therapist review (separate file) ----------
st.subheader("Therapist review (stored separately from the machine output)")
st.caption(f"Saved to {review_path}. Correct, dismiss or annotate an observation; the observations above are never changed.")
if len(ev):
    with st.form("review", clear_on_submit=True):
        pick = st.selectbox("Observation", list(ev["event_id"]),
                            format_func=lambda e: f"{e}  {ev.loc[ev['event_id'] == e, 'movement_description'].iloc[0]}")
        action = st.radio("Action", ["Annotate", "Correct", "Dismiss"], horizontal=True)
        corrected = st.text_input("Corrected description (only for Correct)")
        note = st.text_area("Comment")
        if st.form_submit_button("Save review"):
            new = not review_path.exists()
            with open(review_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(REVIEW_COLS)
                w.writerow([datetime.now().isoformat(timespec="seconds"), pick, action, corrected.strip(), note.strip()])
            st.rerun()
if len(review):
    st.dataframe(review, hide_index=True)

# ---------- free-text notes (separate file) ----------
st.subheader("Clinician notes (stored separately)")
st.caption(f"Saved to {folder / 'notes.csv'}. Never mixed into the system's observations.")
notes_path = folder / "notes.csv"
with st.form("note", clear_on_submit=True):
    at = st.text_input("Time in recording (mm:ss, optional)")
    txt = st.text_area("Note")
    if st.form_submit_button("Save note") and txt.strip():
        new = not notes_path.exists()
        with open(notes_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["saved_at", "recording_time", "note"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), at.strip(), txt.strip()])
        st.success("Note saved.")
if notes_path.exists():
    st.dataframe(pd.read_csv(notes_path), hide_index=True)