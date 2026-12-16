"""Lock on to one face and run the engine on a crop around it, so that small faces are detected
and people elsewhere in the room are ignored."""
import time

import cv2
import numpy as np

from engine import MODEL, FaceEngine

PAD = 1.5       # crop half-size, in face sizes
MOVE = 0.5      # move the crop when the face drifts this far from its centre, in face sizes
JUMP = 1.0      # reject a face this far from the last accepted one, in face sizes
SIZE = 1.5      # reject a face this many times bigger or smaller than the last one
LOST_MS = 2000  # auto mode only: search the whole frame again after this long


def box(pts):
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, float((hi - lo).max())


class FaceLock:
    def __init__(self, hands=False, auto=True):
        """auto=False: never choose a face by itself, wait for select()."""
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp, self.auto = mp, auto
        self.eng = FaceEngine(hands=hands)
        self.lm = self          # so callers can use .lm.close() as with FaceEngine
        self.still = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1))
        self.center, self.size, self.crop, self.seen, self.moved = None, None, None, 0, False

    def close(self):
        for model in (self.eng.lm, self.eng.hand, self.still):
            if model is not None:
                model.close()

    def _find(self, frame, x0, y0, side):
        part = frame[y0:y0 + side, x0:x0 + side]
        h, w = part.shape[:2]
        res = self.still.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                              data=cv2.cvtColor(part, cv2.COLOR_BGR2RGB)))
        if not res.face_landmarks:
            return None
        return np.array([[p.x * w + x0, p.y * h + y0] for p in res.face_landmarks[0]])

    def _place(self, shape):
        h, w = shape[:2]
        x0, y0 = np.maximum(self.center - PAD * self.size, 0).astype(int)
        x1, y1 = np.minimum(self.center + PAD * self.size, [w, h]).astype(int)
        self.crop, self.anchor, self.placed = (x0, y0, x1, y1), self.center, self.size
        self.moved = True

    def _lock(self, pts, shape):
        self.center, self.size = box(pts)
        self._place(shape)

    def select(self, frame, x, y):
        """Lock on to the face at pixel (x, y). Returns False if there is no face there."""
        h, w = frame.shape[:2]
        for side in (w // 8, w // 4, w // 2, max(w, h)):
            x0 = int(np.clip(x - side // 2, 0, max(w - side, 0)))
            y0 = int(np.clip(y - side // 2, 0, max(h - side, 0)))
            pts = self._find(frame, x0, y0, side)
            if pts is not None and (pts.min(0) <= (x, y)).all() and (pts.max(0) >= (x, y)).all():
                self._lock(pts, frame.shape)
                return True
        return False

    def search(self, frame):
        """Whole frame first, then overlapping tiles. Locks on to the largest face found."""
        h, w = frame.shape[:2]
        side = w // 2
        spots = lambda n: sorted({*range(0, max(n - side, 0) + 1, side // 2), max(n - side, 0)})
        tries = [(0, 0, max(w, h))] + [(x, y, side) for y in spots(h) for x in spots(w)]
        found = self._find(frame, *tries[0])
        if found is None:
            faces = [p for p in (self._find(frame, *t) for t in tries[1:]) if p is not None]
            found = max(faces, key=lambda p: box(p)[1]) if faces else None
        if found is not None:
            self._lock(found, frame.shape)

    def process(self, frame, ts_ms):
        start = time.perf_counter()
        if self.center is None and self.auto:
            self.search(frame)
            self.seen = ts_ms
        lost = {"t_ms": int(ts_ms), "face": 0, "status": "not_observable", "reasons": "no_face"}
        row, pts = lost, None
        if self.center is not None:
            x0, y0, x1, y1 = self.crop
            row, pts = self.eng.process(frame[y0:y1, x0:x1], ts_ms)
            if pts is None and self.moved:      # the tracker loses one frame when the crop moves: retry
                row, pts = self.eng.process(frame[y0:y1, x0:x1], ts_ms)
            self.moved = False
        if pts is not None:
            pts = pts + (x0, y0)
            center, size = box(pts)
            if np.linalg.norm(center - self.center) > JUMP * self.size or not 1 / SIZE < size / self.size < SIZE:
                row, pts = lost, None      # most likely someone else: report nothing
            else:
                self.center, self.size, self.seen = center, size, ts_ms
                if (np.linalg.norm(center - self.anchor) > MOVE * size
                        or not 0.75 < size / self.placed < 1.33):
                    self._place(frame.shape)
        if pts is None and self.auto and ts_ms - self.seen > LOST_MS:
            self.center = None
        row["proc_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return row, pts