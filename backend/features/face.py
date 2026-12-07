"""Face feature maths. Mirrored 1:1 in frontend/face.js (browser computes; server validates/aggregates).

Landmarks are (x, y) in PIXEL units (multiply normalised MediaPipe coords by frame width/height first).
Conventions: "left"/"right" are image-left/image-right, not anatomical.
"""
from __future__ import annotations
import math
import numpy as np

# MediaPipe FaceMesh indices
EYE_R = (33, 160, 158, 133, 153, 144)    # p1(outer) p2 p3 p4(inner) p5 p6
EYE_L = (362, 385, 387, 263, 373, 380)
MID_TOP, MID_BOTTOM = 10, 152            # facial midline: forehead -> chin
MOUTH_R, MOUTH_L = 61, 291
EYE_OUTER_R, EYE_OUTER_L = 33, 263
# (right, left) landmark pairs: eye corners, mouth corners, brows, cheeks, jaw, nostrils
SYM_PAIRS = [(33, 263), (133, 362), (61, 291), (46, 276), (105, 334), (234, 454), (172, 397), (70, 300)]
FACE_KEYS = ["symmetry_index", "ear_mean", "ear_asymmetry", "mouth_angle_abs"]
MIN_USABLE_FRAMES = 20


def _p(lm, i):
    return np.asarray(lm[i][:2], dtype=float)


def eye_aspect_ratio(lm, idx) -> float:
    p1, p2, p3, p4, p5, p6 = (_p(lm, i) for i in idx)
    horiz = np.linalg.norm(p1 - p4)
    if horiz < 1e-9:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz))


def _dist_to_line(pt, a, b) -> float:
    ab = b - a
    n = np.linalg.norm(ab)
    if n < 1e-9:
        return 0.0
    return float(abs(ab[0] * (pt - a)[1] - ab[1] * (pt - a)[0]) / n)


def symmetry_index(lm) -> float:
    """Mean normalised left/right distance mismatch to the facial midline. 0 = perfectly symmetric."""
    a, b = _p(lm, MID_TOP), _p(lm, MID_BOTTOM)
    vals = []
    for r, l in SYM_PAIRS:
        dr, dl = _dist_to_line(_p(lm, r), a, b), _dist_to_line(_p(lm, l), a, b)
        if dr + dl > 1e-9:
            vals.append(abs(dr - dl) / (dr + dl))
    return float(np.mean(vals)) if vals else float("nan")


def mouth_angle_deg(lm) -> float:
    """Signed angle (deg) between mouth-corner line and eye line. 0 = parallel; sign = which side droops."""
    m = _p(lm, MOUTH_L) - _p(lm, MOUTH_R)
    e = _p(lm, EYE_OUTER_L) - _p(lm, EYE_OUTER_R)
    ang = math.degrees(math.atan2(m[1], m[0]) - math.atan2(e[1], e[0]))
    return float((ang + 180) % 360 - 180)


def frame_features(lm) -> dict:
    er, el = eye_aspect_ratio(lm, EYE_R), eye_aspect_ratio(lm, EYE_L)
    return {
        "symmetry_index": symmetry_index(lm),
        "ear_right": er, "ear_left": el,
        "ear_mean": (er + el) / 2,
        "ear_asymmetry": abs(er - el) / max(er + el, 1e-9),
        "mouth_angle": mouth_angle_deg(lm),
    }


def aggregate_frames(frames: list[dict]) -> dict:
    """Average per-frame features, discarding frames that are None / non-finite. Raises ValueError if too few."""
    ok = [f for f in frames if f and all(np.isfinite(v) for v in f.values())]
    if len(ok) < MIN_USABLE_FRAMES:
        raise ValueError(f"Only {len(ok)} usable frames (need {MIN_USABLE_FRAMES}). Please retry in better light.")
    mean = lambda k: float(np.mean([f[k] for f in ok]))
    out = {
        "symmetry_index": mean("symmetry_index"),
        "ear_right": mean("ear_right"), "ear_left": mean("ear_left"),
        "ear_mean": mean("ear_mean"), "ear_asymmetry": mean("ear_asymmetry"),
        "mouth_angle": mean("mouth_angle"),
    }
    out["mouth_angle_abs"] = float(np.mean([abs(f["mouth_angle"]) for f in ok]))
    out["usable_frames"] = len(ok)
    return out
