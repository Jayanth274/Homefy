"""Versioned image preparation shared by offline data and live inference.

No perspective normalization or roll rotation: labels stay in camera coordinates.
Canonical project vectors are x=image-left, y=up, z=away from camera.
"""
import cv2
import numpy as np

PROFILES = ("legacy-face-v1", "columbia-eye-v1", "landmarks6-face-v1")


def crop_input(frame, profile, *, landmarks=None, face_box=None):
    if profile not in PROFILES:
        raise ValueError(f"Unsupported input profile: {profile}")
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Expected a nonempty three-channel BGR image")
    h, w = frame.shape[:2]
    if profile == "landmarks6-face-v1":
        pts = np.asarray(landmarks, dtype=float)
        if pts.shape != (6, 2) or not np.isfinite(pts).all():
            raise ValueError("Six finite eye-corner/mouth-corner landmarks required")
        if np.any(pts < 0) or np.any(pts >= [w, h]):
            raise ValueError("Landmarks outside image")
        eyes = pts[:4]
        span = float(np.ptp(eyes[:, 0]))
        if span < 24:
            raise ValueError("Eye span too small for the training crop")
        x0, x1 = eyes[:, 0].min() - .15*span, eyes[:, 0].max() + .15*span
        y0, y1 = eyes[:, 1].mean() - .45*span, pts[4:, 1].max() + .35*span
    else:
        if face_box is None:
            raise ValueError("Face bounding box required")
        x, y, bw, bh = map(float, face_box)
        if not np.isfinite([x,y,bw,bh]).all() or min(bw,bh) < 24:
            raise ValueError("Invalid/small face box")
        if profile == "columbia-eye-v1":
            # Same Haar-box fractions/interpolation as the existing Columbia test.
            x0, y0, x1, y1 = x+.06*bw, y+.22*bh, x+.94*bw, y+.53*bh
        else:
            x0, y0, x1, y1 = x, y, x+bw, y+bh
    x0, y0, x1, y1 = map(int, (x0,y0,x1,y1))
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        raise ValueError("Model crop extends outside image; reframe participant")
    if min(x1-x0, y1-y0) < 12:
        raise ValueError("Empty or too-small model crop")
    return cv2.resize(frame[y0:y1,x0:x1], (128,128), interpolation=cv2.INTER_AREA)


def mpii_vector(face_center, gaze_target):
    vector = np.asarray(gaze_target, dtype=float) - np.asarray(face_center, dtype=float)
    norm = np.linalg.norm(vector)
    if vector.shape != (3,) or not np.isfinite(vector).all() or norm < 1e-6:
        raise ValueError("Invalid MPIIFaceGaze target/face-center vector")
    # OpenCV camera x-right/y-down/z-forward -> project x-left/y-up/z-away.
    return vector * np.array([-1., -1., 1.]) / norm
