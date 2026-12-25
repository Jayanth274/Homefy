"""Gaze direction channel: where the eyes point (image left or right, up, down, towards camera).
Uses the gaze model from the shared project (gaze/ folder). Neutral geometry only: it says nothing about
attention, interest or intent. Off unless observe.py is run with --gaze."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from gaze.core import Interval, Observation, Timeline, summarize
from gaze.eye_visibility import EXPERIMENTAL, eye_geometry, policy_metadata, rejection

GAZE_COLS = ["gaze_dir", "gaze_yaw", "gaze_pitch", "gaze_note"]
CROP_POINTS = [33, 133, 362, 263, 61, 291]            # eye corners and mouth corners the model crops from
EYES = ((33, 133, 159, 145), (362, 263, 386, 374))    # per eye: outer corner, inner corner, upper lid, lower lid
MAX_YAW, MAX_PITCH = 40, 35                           # head angles (degrees) beyond which gaze is not read
CALIB_BAND = 5.0                                      # degrees around the median that count as steady
FALLBACK_S = 20.0       # no steady look at the lens after this long: directions are given relative to the camera axis
BLINK_TAIL_MS = 250     # gaze is not read while the eyelids are closing, nor for this long after they reopen
SMOOTH_MS, SMOOTH_N = 700, 5    # direction is taken from the median of the last few readings
GAP_MERGE_S = 0.4       # a short "unconfirmed" gap between two intervals of the same direction is merged into them
# left/right are the sides of the video image (not mirrored), not the person's own side
NAMES = {"left": "image left", "right": "image right", "up": "up", "down": "down", "towards camera": "towards camera"}


class GazeTrack:
    def __init__(self, weights, calib_s=3.0, threshold=10.0, threads=0):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"gaze model file not found: {weights}")
        from gaze.learning import Predictor, calibrated_direction      # torch is loaded only when gaze is switched on
        self._direction = calibrated_direction
        self.pred = Predictor(weights, None, threshold)
        if threads > 0:
            import torch
            torch.set_num_threads(int(threads))
        if self.pred.input_profile != "landmarks6-face-v1":
            raise ValueError("this gaze model needs a different face crop than the one built in here")
        self.weights, self.calib_s, self.threshold = weights, float(calib_s), float(threshold)
        self.timeline, self.prev, self.dts = Timeline(), None, []
        self.t_last = self.t_centre = self.t_ready = None
        self.camera_mode = False                              # no centre could be set: directions relative to the camera
        self.recent, self.lids, self.mask_until = [], [], -1.0
        self.samples = []                                    # samples: recent (t_ms, yaw, pitch) while calibrating
        self.calib_error = None
        self.calib_done = self.calib_s <= 0

    # ---- per frame -------------------------------------------------------------------------------
    def update(self, frame, pts, row):
        """Call once per frame, before anything is drawn on it. Returns the gaze columns for that frame."""
        t = float(row.get("t_ms", 0.0))
        if self.t_last is not None and t <= self.t_last:
            t = self.t_last + 1.0
        self.t_last = t
        if not self.calib_done and self.t_ready is not None and t - self.t_ready >= FALLBACK_S * 1000:
            self.calib_done, self.camera_mode, self.t_centre = True, True, t
        calibrating = not self.calib_done
        obs, angles = self._read(frame, pts, row, calibrating, t)
        self._push(t / 1000.0, obs)
        out = {"gaze_note": "" if obs.status == "valid" else obs.reason}
        if angles is not None:
            out["gaze_yaw"], out["gaze_pitch"] = angles
        if self.t_centre is not None:
            out["gaze_clock"] = (t - self.t_centre) / 1000.0      # live view only: seconds since the centre was set
        out["gaze_dir"] = NAMES[obs.direction] if obs.status == "valid" else ("calibrating" if calibrating else "unavailable")
        return out

    def _read(self, frame, pts, row, calibrating, t):
        if pts is None or not row.get("face"):
            return Observation(status="face not detected", reason="face missing or occluded"), None
        why = str(row.get("reasons") or "").replace("|", ", ")
        if row.get("status") == "not_observable":
            return Observation(reason="face not observable: " + why), None
        if row.get("status") != "ok":
            return Observation(status="low confidence", reason="tracking low: " + why), None
        hyaw, hpitch = row.get("yaw"), row.get("pitch")
        if hyaw is not None and hpitch is not None and (abs(hyaw) > MAX_YAW or abs(hpitch) > MAX_PITCH):
            return Observation(reason="head turned / pose unreliable"), None
        if self._blink(row, t):
            return Observation(reason="eyelids closing or just reopened"), None
        openings = []
        for left, right, top, bottom in EYES:
            a, b = sorted((pts[left], pts[right]), key=lambda p: p[0])
            try:
                m = eye_geometry(a, b, pts[top], pts[bottom])
            except ValueError as e:
                return Observation(reason=str(e)), None
            reason = rejection(m, EXPERIMENTAL)
            if reason:
                return Observation(reason=reason), None
            openings.append(m["opening_ratio"])
        try:
            direction, angles, _ = self.pred.predict_frame(frame, landmarks=pts[CROP_POINTS])
        except ValueError as e:
            return Observation(reason=str(e)), None
        if calibrating:
            if direction == "indeterminate":
                self.samples = []
            else:
                if self.t_ready is None:
                    self.t_ready = t
                self.samples.append((t, angles[0], angles[1]))
                self._try_centre(t)
            return Observation(reason="gaze centre calibration; not scored"), angles
        if self.calib_error:
            return Observation(reason="gaze centre calibration failed: " + self.calib_error), angles
        if direction == "indeterminate":
            self.recent = []
            return Observation(reason="gaze outside the range the model can read"), angles
        c = self.pred.center
        if c is not None:                                  # smooth over a few readings so one odd frame cannot flip the direction
            self.recent = [x for x in self.recent if t - x[0] <= SMOOTH_MS][-(SMOOTH_N - 1):] + [(t, angles[0], angles[1])]
            sy, sp = (float(np.median([x[i] for x in self.recent])) for i in (1, 2))
            direction = self._direction(sy - c[0], sp - c[1], self.threshold)
        quality = min(.9, .9 - max(abs(hyaw or 0) / 180, abs(hpitch or 0) / 160))
        if min(openings) < .14:
            quality = min(quality, .65)        # narrow eye opening: weaker evidence
        note = "model estimate; tracking quality, not accuracy" + ("" if c is not None else "; no centre set, relative to the camera axis")
        return Observation(direction, "valid", quality, note), angles

    def _blink(self, row, t):
        """True while the eyelids are closing (clearly below their recent open level) and shortly after they reopen."""
        r, l = row.get("right_eye_num"), row.get("left_eye_num")
        if r is None or l is None or not (math.isfinite(r) and math.isfinite(l)):
            return t < self.mask_until
        lid = min(r, l)
        self.lids = [x for x in self.lids if t - x[0] <= 5000]
        if len(self.lids) >= 20 and lid < 0.6 * float(np.median([x[1] for x in self.lids])):
            self.mask_until = t + BLINK_TAIL_MS                # closing frames stay out of the baseline
        else:
            self.lids.append((t, lid))
        return t < self.mask_until

    def _try_centre(self, t):
        """The centre is set as soon as the last calib_s seconds of readings are a steady look at the lens
        (at least 75% of them within a few degrees of their median). Until then the person is asked to keep looking."""
        span = self.calib_s * 1000
        while len(self.samples) > 12 and t - self.samples[0][0] > span:
            self.samples.pop(0)                              # keep the last calib_s seconds, but never fewer than 12 readings
        if len(self.samples) < 12:
            return
        times = np.array([s[0] for s in self.samples])
        if times[-1] - times[0] < 0.95 * span or np.diff(times).max() > 1000:
            return                                           # not enough time covered, or a long gap in the readings
        v = np.array([s[1:] for s in self.samples], dtype=float)
        keep = v[(np.abs(v - np.median(v, axis=0)) <= CALIB_BAND).all(axis=1)]
        if len(keep) < max(10, 0.75 * len(v)):
            return
        try:
            self.pred.set_center(keep)
        except ValueError as e:
            self.calib_error = str(e)
        self.calib_done, self.t_centre = True, t

    def _push(self, t, obs):
        if self.prev is not None:
            start, old = self.prev
            self.timeline.add(start, t, old)       # a frame lasts until the next one starts
            self.dts.append(t - start)
        self.prev = (t, obs)

    # ---- end of session --------------------------------------------------------------------------
    def meta(self):
        c = self.pred.center
        if self.camera_mode:
            status = f"camera-relative (no steady {self.calib_s:g} s look at the lens within {FALLBACK_S:g} s)"
        elif self.calib_s <= 0:
            status = "skipped (raw model angles)"
        elif self.calib_error:
            status = "failed: " + self.calib_error
        else:
            status = "ok" if c is not None else f"not completed (no steady {self.calib_s:g} s look at the lens)"
        return dict(model_file=self.weights.name, architecture=self.pred.metadata.get("architecture"),
                    input_profile=self.pred.input_profile, threshold_deg=self.threshold,
                    centre_calibration_s=self.calib_s, centre_calibration=status,
                    centre_yaw_pitch_deg=None if c is None else [round(float(x), 2) for x in c],
                    eye_opening_gate=policy_metadata(EXPERIMENTAL),
                    note="left/right are sides of the unmirrored video image; research use only "
                         "(the training data licence is non-commercial)")

    @staticmethod
    def _tidy(ivs):
        """Merge a short unconfirmed gap between two valid intervals of the same direction into one interval."""
        res, i = [], 0
        while i < len(ivs):
            cur = ivs[i]
            if (res and cur.status != "valid" and cur.reason == "direction transition unconfirmed"
                    and cur.duration <= GAP_MERGE_S and i + 1 < len(ivs)
                    and res[-1].status == "valid" and ivs[i + 1].status == "valid"
                    and res[-1].direction == ivs[i + 1].direction):
                prev, nxt = res.pop(), ivs[i + 1]
                res.append(Interval(prev.start, nxt.end, prev.direction, "valid",
                                    min(prev.confidence, nxt.confidence), prev.reason))
                i += 2
                continue
            res.append(cur)
            i += 1
        return res

    def finish(self, out_dir):
        """Writes gaze_intervals.csv and gaze_summary.json; returns lines to print."""
        if self.prev is not None:
            start, obs = self.prev
            dt = float(np.median(self.dts)) if self.dts else 1 / 30
            self.timeline.add(start, start + dt, obs)
            self.prev = None
        intervals = self._tidy(self.timeline.finish())
        fields = ["start_ms", "end_ms", "duration_s", "direction", "status", "confidence", "reason"]
        with open(Path(out_dir) / "gaze_intervals.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i in intervals:
                valid = i.status == "valid"
                w.writerow(dict(start_ms=round(i.start * 1000), end_ms=round(i.end * 1000),
                                duration_s=round(i.duration, 3),
                                direction=NAMES[i.direction] if valid else "unavailable",
                                status=i.status, confidence=round(i.confidence, 3) if valid else "", reason=i.reason))
        s = summarize(intervals)
        s["directions"] = {NAMES[d]: v for d, v in s["directions"].items()}
        for sh in s["gaze_shifts"]:
            sh["from_direction"], sh["to_direction"] = NAMES[sh["from_direction"]], NAMES[sh["to_direction"]]
        s["direction_note"] = "image left/right are sides of the unmirrored video image, not the person's side"
        (Path(out_dir) / "gaze_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        parts = [f"{d} {v['seconds']:.1f}" for d, v in s["directions"].items()]
        return [f"gaze centre calibration: {self.meta()['centre_calibration']}",
                "gaze seconds: " + ", ".join(parts) + f", unavailable {s['unavailable_duration']:.1f}",
                f"gaze shifts: {s['gaze_shift_count']}"]