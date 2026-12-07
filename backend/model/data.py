"""Torch-free data helpers shared by training and inference."""
import numpy as np
from ..scoring.baseline import NAMES, FEATURES

K_BASE, Z_CLIP = 3, 3.0


def user_z(rows: np.ndarray, k: int = K_BASE) -> np.ndarray:
    """z-score every row of one user's chronological (S,F) matrix against that user's FIRST k sessions."""
    base = rows[:k]
    floor = np.array([max(FEATURES[n][3], 0.05 * abs(m)) for n, m in zip(NAMES, base.mean(0))])
    std = np.maximum(base.std(0, ddof=1) if len(base) > 1 else 0, floor)
    return np.clip((rows - base.mean(0)) / std, -Z_CLIP, Z_CLIP).astype("float32")
