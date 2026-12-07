"""Scalar feature vector, personal baseline and the baseline-deviation scorer."""
from __future__ import annotations
import numpy as np

# name -> (risk direction, weight, display label, std floor as fraction of |mean| / absolute)
# direction: +1 = higher than baseline raises risk, -1 = lower raises risk, 0 = any deviation raises risk
FEATURES = {
    "symmetry_index":       (+1, 1.5, "Facial asymmetry",        0.01),
    "ear_mean":             (-1, 1.0, "Eye openness (EAR)",      0.02),
    "ear_asymmetry":        (+1, 1.0, "Eye asymmetry",           0.01),
    "mouth_angle_abs":      (+1, 1.5, "Mouth-corner tilt (°)",   1.0),
    "pitch_mean":           (0,  0.5, "Pitch mean (Hz)",         8.0),
    "pitch_std":            (-1, 1.0, "Pitch variation (Hz)",    4.0),
    "speech_rate_wpm":      (-1, 1.5, "Speech rate (wpm)",       8.0),
    "pause_ratio":          (+1, 1.0, "Pause ratio",             0.03),
    "fluency_unique_words": (-1, 1.5, "Verbal fluency (words)",  2.0),
    "recall_animals":       (-1, 1.5, "Animal recall (count)",   1.0),
    "mfcc_std_mean":        (-1, 0.5, "Voice spectral variation", 0.5),
}
NAMES = list(FEATURES)
Z_CLIP = 3.0


def feature_vector(face: dict, speech: dict, recall: dict) -> dict:
    src = {**face, **speech, "recall_animals": recall["count"]}
    return {k: float(src[k]) for k in NAMES}


def to_row(d: dict) -> np.ndarray:
    return np.array([d[k] for k in NAMES], dtype=float)


def compute_baseline(rows: list[dict]) -> dict:
    """Per-feature mean/std over the baseline sessions, std floored so a quiet baseline can't explode z-scores."""
    X = np.array([to_row(r) for r in rows])
    mean, std = X.mean(axis=0), X.std(axis=0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1])
    floor = np.array([max(FEATURES[k][3], 0.05 * abs(m)) for k, m in zip(NAMES, mean)])
    return {"mean": mean.tolist(), "std": np.maximum(std, floor).tolist(), "n": len(rows)}


def level_for_score(score: float) -> str:
    return "Stable" if score < 25 else ("Watch" if score <= 50 else "Alert")


class BaselineDeviationScorer:
    """Transparent, UNTRAINED scorer: weighted, direction-aware, clipped z-scores vs the user's own baseline.
    raw = Σ w_i·s_i / Σ w_i  with s_i = clip(dir_i·z_i, ±3)   (dir=0 → |z|)
    score = 100·sigmoid(1.5·(raw − 1))   → raw≈0 ⇒ ~18 (Stable), raw=1 ⇒ 50, raw=2 ⇒ ~82.
    It is NOT a validated clinical model."""
    name = "baseline-deviation (untrained heuristic)"
    trained = False

    def __init__(self, baseline: dict):
        self.mean, self.std = np.array(baseline["mean"]), np.array(baseline["std"])
        self.dir = np.array([FEATURES[k][0] for k in NAMES])
        self.w = np.array([FEATURES[k][1] for k in NAMES])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        z = (X - self.mean) / self.std
        s = np.where(self.dir == 0, np.abs(z), self.dir * z)
        s = np.clip(s, -Z_CLIP, Z_CLIP)
        raw = (s * self.w).sum(axis=1) / self.w.sum()
        return 100.0 / (1.0 + np.exp(-1.5 * (raw - 1.0)))
