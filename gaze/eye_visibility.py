"""Versioned eye-input gates. The aperture policy is an unvalidated experiment."""
import numpy as np

CONSERVATIVE = "conservative-v1"
EXPERIMENTAL = "trained-aperture-v1-experimental"
POLICIES = (CONSERVATIVE, EXPERIMENTAL)


def eye_geometry(a, b, top, bottom):
    values = np.asarray([a, b, top, bottom], dtype=float)
    if values.shape != (4, 2) or not np.isfinite(values).all():
        raise ValueError("Four finite eye landmarks required")
    axis = values[1]-values[0]
    width = float(np.linalg.norm(axis))
    if width <= 1e-6:
        raise ValueError("Degenerate eye width")
    delta = values[3]-values[2]
    height = float(np.linalg.norm(delta))
    perpendicular = np.array([-axis[1], axis[0]]) / width
    aperture = abs(float(np.dot(delta, perpendicular)))
    return dict(width_px=width, opening_ratio=height/width,
                aperture_px=aperture, aperture_ratio=aperture/width)


def rejection(metrics, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown eye visibility policy")
    if policy == CONSERVATIVE:
        # Preserve the original decision AND reason so archived runs reproduce.
        if metrics['width_px'] < 12 or metrics['opening_ratio'] < .14:
            return "eyes closed / blink or eyes not observable"
    else:
        if metrics['width_px'] < 12:
            return "eye image too small (width below 12 px)"
        if metrics['aperture_px'] < 2.5 or metrics['aperture_ratio'] < .06:
            return "eye opening too small; closed or occluded eyes cannot be estimated reliably"
    return None


def policy_metadata(policy):
    if policy not in POLICIES:
        raise ValueError("Unknown eye visibility policy")
    return dict(name=policy,experimental=policy==EXPERIMENTAL,min_eye_width_px=12,
                min_opening_ratio=.14 if policy==CONSERVATIVE else None,
                min_perpendicular_aperture_px=2.5 if policy==EXPERIMENTAL else None,
                min_perpendicular_aperture_ratio=.06 if policy==EXPERIMENTAL else None,
                iris_geometry_gates=policy==CONSERVATIVE)
