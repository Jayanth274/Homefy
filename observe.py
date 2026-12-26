"""Phase 4a: one command for a whole session (live camera or video file).
Writes sessions/<name>/frames.csv, events.csv, summary.json, meta.json (and session.mp4 with --record).
Gaze (where the eyes point) is on by default and also writes gaze_intervals.csv and gaze_summary.json; use --no-gaze to turn it off."""
import argparse
import subprocess
import sys
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from engine import CAM_BACKEND, CFG, DRAW, FaceEngine
from events import detect_events, eye_state, fmt_ms, summarize
from face_lock import FaceLock
from features import FEATURES, Temporal, reliability_features
from reliability_model import load_model
from ps_export import export_session

HERE = Path(__file__).resolve().parent
COLS = ["frame", "t_ms", "proc_ms", "face", "status", "reasons", "reliability_score", "pitch", "yaw", "roll",
        "iod_px", "brightness", "sharpness", "mouth_open", "mouth_width",
                "right_eye_num", "left_eye_num", "brow_gap_r", "brow_gap_l", "hand_overlap"]

# plain-language reasons shown in the live view (tracking conditions only, nothing about the person)
REASON_TEXT = {
    "no_face": "face not detected", "face_cut_off": "face leaves the frame", "head_turned": "head turned",
    "head_up_down": "head up or down", "head_turned_image_left": "head turned (image left)",
    "head_turned_image_right": "head turned (image right)", "head_down": "head down", "head_up": "head up", "head_tilted": "head tilted", "dark": "low light", "blurry": "blurry",
        "face_too_small": "face too small", "model_score_low": "landmarks may be inaccurate",
    "occluded": "face covered by a hand"}
LIVE_LOW_FPS = 5    # live view shows a low frame rate note below this
TAG_TURN_DEG = 20     # a frame that is not reliable and has the head turned at least this far sideways is tagged "head turned"
TAG_PITCH_DEG = 15    # same for head down / head up (nodding), so these are not reported as "blurry"
LOST_NOTE_MS = 2000  # in click mode, ask for a new click after the face has been missing this long
WINDOW = "observe (q = stop, l = landmark overlay, click = choose face)"


def head_tag(row, pts):
    """Head-direction reason for a frame that is not reliable, or None. The side is the side of the video image."""
    yw, pt = row.get("yaw"), row.get("pitch")
    if yw is None or pt is None:
        return None
    if abs(yw) >= TAG_TURN_DEG and abs(yw) >= abs(pt):
        nose_dx = pts[1][0] - (pts[33][0] + pts[263][0]) / 2      # nose tip against the middle of the eyes
        return "head_turned_image_right" if nose_dx > 0 else "head_turned_image_left"
    if pt >= TAG_PITCH_DEG:
        return "head_down"
    if pt <= -TAG_PITCH_DEG:
        return "head_up"
    return None


def tracking_indicator(row):
    """Live-view tracking state: (label, reason text, BGR colour). Describes tracking only, not the person."""
    if row.get("status") == "ok":
        return "TRACKING RELIABLE", "", (0, 140, 0)
    why = [REASON_TEXT.get(r, r) for r in str(row.get("reasons") or "").split("|") if r]
    return "TRACKING UNRELIABLE", ", ".join(why), (0, 140, 255)


def put_text(img, text, org, scale=0.6, bg=None):
    """White text; optional filled background box so it stays readable over the video."""
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, (2 if scale >= 0.7 else 1)
    if bg is not None:
        (tw, th), base = cv2.getTextSize(text, font, scale, thick)
        cv2.rectangle(img, (org[0] - 4, org[1] - th - 4), (org[0] + tw + 4, org[1] + base + 3), bg, -1)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cam", help="'cam' or a path to a video file")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--out", default=None, help="session name (folder inside sessions/)")
    ap.add_argument("--show", action="store_true", help="live window (q to quit)")
    ap.add_argument("--record", action="store_true", help="save the raw video to the session folder (on by default for live)")
    ap.add_argument("--no-record", action="store_true", help="do not save the raw video (live sessions record by default)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (live)")
    ap.add_argument("--session-id", default=None, help="shared session ID, e.g. S-2026-0142")
    ap.add_argument("--model", default=str(HERE / "models" / "reliability.json"))
    ap.add_argument("--lock", choices=["auto", "click", "off"], default="auto",
                    help="auto: follow the largest face found; click: wait until you click on the child in the "
                         "window (needs --show); off: look for faces in the whole frame, as before")
    ap.add_argument("--gaze", action=argparse.BooleanOptionalAction, default=True,
                    help="record where the eyes point (on by default; --no-gaze turns it off)")
    ap.add_argument("--gaze-model", default=str(HERE / "models" / "mpii_resnet18.pt"))
    ap.add_argument("--gaze-calib", type=float, default=3.0,
                    help="seconds of steady looking at the camera lens that set the centre (0 = skip)")
    ap.add_argument("--gaze-every", type=int, default=1, help="read gaze on every Nth frame (2 = faster, holds the last reading)")
    ap.add_argument("--gaze-threads", type=int, default=0, help="CPU threads for the gaze model (0 = torch default)")
    ap.add_argument("--gaze-threshold", type=float, default=10.0,
                    help="degrees away from the centre that count as a direction")
    a = ap.parse_args()
    a.record = (a.record or a.source == "cam") and not a.no_record   # live sessions record by default

    model, mmeta = load_model(a.model)
    ok_thr = float(mmeta["ok_threshold"])
    gz, cols, gz_last = None, COLS, {}
    if a.gaze:
        try:
            from gaze_track import GazeTrack, GAZE_COLS
            gz = GazeTrack(a.gaze_model, a.gaze_calib, a.gaze_threshold, a.gaze_threads)
        except (ImportError, OSError, ValueError) as e:
            raise SystemExit(f"Gaze could not start: {e}")
        cols = COLS + GAZE_COLS
    live = a.source == "cam"
    if a.lock == "click" and not a.show:
        raise SystemExit("--lock click needs --show, because you choose the child by clicking in the window")
    cap = cv2.VideoCapture(a.cam, CAM_BACKEND) if live else cv2.VideoCapture(a.source)
    if not cap.isOpened():
        raise SystemExit("Could not open " + ("webcam" if live else a.source))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    name = a.out or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    out = HERE / "sessions" / name
    out.mkdir(parents=True, exist_ok=True)

    eng = FaceEngine(hands=True) if a.lock == "off" else FaceLock(hands=True, auto=a.lock == "auto")
    tmp, rows, writer, n = Temporal(), [], None, 0
    clicks, waiting, lost_since, miss_until = [], a.lock == "click", None, 0.0
    if a.show:
        cv2.namedWindow(WINDOW)
        if a.lock != "off":
            cv2.setMouseCallback(WINDOW, lambda ev, x, y, fl, p: clicks.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    t0 = time.perf_counter()
    stamps, show_pts = deque(maxlen=15), True
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            while clicks:                      # a click chooses (or changes) the face that is followed
                if eng.select(frame, *clicks.pop(0)):
                    if waiting:
                        waiting, t0 = False, time.perf_counter()   # the session starts at the first click
                    lost_since = None
                else:
                    miss_until = time.perf_counter() + 2
            if waiting:                        # nothing is recorded until the child has been chosen
                put_text(frame, "Click on the child's face to start", (10, 30), 0.8, bg=(0, 0, 0))
                if time.perf_counter() < miss_until:
                    put_text(frame, "No face found there, click on the face", (10, 62), 0.6, bg=(0, 0, 0))
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            ts = (time.perf_counter() - t0) * 1000 if live else n * 1000.0 / src_fps
            if a.seconds and live and ts > a.seconds * 1000:
                break
            if a.record:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out / "session.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             src_fps if src_fps >= 5 else 30.0, (w, h))
                writer.write(frame)
            row, pts = eng.process(frame, ts)
            jit = tmp.update(pts)
            row["frame"] = n
            if pts is not None and row["status"] != "not_observable":
                f = reliability_features(row, pts, frame.shape[:2], jit)
                score = float(model.predict_proba(np.array([[f[k] for k in FEATURES]], float))[0])
                row["reliability_score"] = round(score, 3)
                low = score < ok_thr
                rs = [r for r in row["reasons"].split("|") if r]
                if not low and rs == ["blurry"]:      # the trained model trusts the landmarks, so soft focus alone does not make the frame unusable
                    rs, row["status"] = [], "ok"
                else:
                    row["status"] = "low_confidence" if (low or row["status"] == "low_confidence") else "ok"
                if low and "model_score_low" not in rs:
                    rs.append("model_score_low")
                tag = head_tag(row, pts) if row["status"] != "ok" else None
                if tag:       # the head position explains the frame, so it replaces the vaguer labels
                    rs = [r for r in rs if r not in ("blurry", "model_score_low", "head_turned", "head_up_down")] + [tag]
                row["reasons"] = "|".join(rs)
            if gz is not None:
                if n % max(a.gaze_every, 1) == 0:
                    gz_last = gz.update(frame, pts, row)
                row.update(gz_last)
            rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k in cols})
            n += 1
            if a.show:
                if pts is not None and show_pts:
                    for i in DRAW:
                        cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 3, (0, 255, 0), -1)
                if pts is not None and a.lock != "off":      # shows which face is being followed
                    (bx0, by0), (bx1, by1) = pts.min(0).astype(int), pts.max(0).astype(int)
                    cv2.rectangle(frame, (bx0, by0), (bx1, by1), (255, 200, 0), 1)
                stamps.append(time.perf_counter())
                fps_now = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0
                label, why, col = tracking_indicator(row)
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 56), col, -1)
                put_text(frame, label, (10, 24), 0.8)
                if why:
                    put_text(frame, why, (10, 47), 0.55)
                fps_txt = f"{fps_now:.0f} fps" + (" (low frame rate)" if 0 < fps_now < LIVE_LOW_FPS else "")
                put_text(frame, fps_txt, (10, frame.shape[0] - 12), 0.55, bg=(0, 0, 0))
                if gz is not None:
                    g, clk = row.get("gaze_dir", ""), row.get("gaze_clock")
                    msg = "gaze: look at the camera lens" if g == "calibrating" else f"gaze: {g}"
                    put_text(frame, msg + (f"   {clk:.0f} s" if clk is not None else ""),
                             (frame.shape[1] - 300, 76), 0.55, bg=(0, 0, 0))
                if a.lock == "click":
                    lost_since = (lost_since if lost_since is not None else ts) if pts is None else None
                    if lost_since is not None and ts - lost_since > LOST_NOTE_MS:
                        put_text(frame, "Child not found. Click on the child's face to lock on again.",
                                 (10, frame.shape[0] - 40), 0.6, bg=(0, 0, 0))
                    if time.perf_counter() < miss_until:
                        put_text(frame, "No face found there, click on the face", (10, 80), 0.6, bg=(0, 0, 0))
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("l"):
                    show_pts = not show_pts
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        cap.release(); cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
    if not rows:
        raise SystemExit("no frames processed")

    df = pd.DataFrame(rows).reindex(columns=cols)
    df["eye_state_r"], df["eye_state_l"] = eye_state(df)
    df.to_csv(out / "frames.csv", index=False)
    ev = detect_events(df)
    ev.to_csv(out / "events.csv", index=False)
    meta = {"source": a.source, "start": datetime.now().isoformat(timespec="seconds"), "source_fps": src_fps,
            "recorded_video": bool(a.record), "reliability_model": mmeta.get("name"),
            "face_lock": a.lock, "ok_threshold": ok_thr, "label_threshold": mmeta.get("label_threshold"), "rule_thresholds": CFG}
    span = float(df["t_ms"].max() - df["t_ms"].min()) / 1000
    meta["effective_fps"] = round(len(df) / span, 2) if span > 0 else None
    if gz is not None:
        meta["gaze"] = gz.meta()
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    sm = summarize(df, ev, meta)
    LOW_FPS = 5  # below this, short events are weak evidence (unvalidated default)
    if meta["effective_fps"] is not None and meta["effective_fps"] < LOW_FPS:
        sm["notes"].append(f"Low effective frame rate ({meta['effective_fps']} fps, often caused by low light); short events are less reliable.")
    print(f"effective fps: {meta['effective_fps']}")
    (out / "summary.json").write_text(json.dumps(sm, indent=2))
    export_session(out, a.session_id or datetime.now().strftime("S-%Y-%m%d-%H%M%S"))
    if a.record and live:
        subprocess.run([sys.executable, str(HERE / "fix_fps.py"), name], cwd=str(HERE), check=False)

    secs = time.perf_counter() - t0
    print(f"\n{n} frames, {sm['duration_s']}s of video, processed in {secs:.1f}s -> {out}")
    print("status share %:", sm["status_share_pct"])
    print(f"{len(ev)} events")
    for _, e in ev.head(15).iterrows():
        print(f"  {fmt_ms(e.start_ms)}-{fmt_ms(e.end_ms)}  {e['type']} {e.side}  change {e.change:+.3f}  conf {e.confidence}")
    if len(ev) > 15:
        print(f"  ... {len(ev) - 15} more in events.csv")
    if gz is not None:
        for line in gz.finish(out):
            print(line)


if __name__ == "__main__":
    main()