"""Scorer selection. Returns the trained model wrapper if checkpoints exist, else the baseline-deviation scorer."""
from __future__ import annotations
import os, json
import numpy as np
from ..scoring.baseline import BaselineDeviationScorer, NAMES


class LearnedScorer:
    """Wraps trained weights for SHAP. SHAP needs f(X_scalar)->score, so the user's history and the CNN embeddings
    of today's raw face/MFCC signals are held fixed and SHAP perturbs only today's scalar feature vector, which enters
    the fusion network via the LSTM and the direct z-feature token (see model/fusion.py). Explanations therefore cover
    the scalar features, not individual MFCC bins or video frames."""
    trained = True
    name = "trained dual-CNN + LSTM + attention fusion"

    def __init__(self, ckpt_dir: str, context: dict):
        from .fusion import load_pipeline  # lazy: imports TF + torch
        self.pipe = load_pipeline(ckpt_dir)
        self.history = context["history"]
        self.emb = self.pipe.embed(context["mfcc"], context["face_series"])   # CNN embeddings computed once, not per SHAP sample

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.score(np.atleast_2d(X), self.history, self.emb) * 100.0


def checkpoints_available(ckpt_dir: str) -> bool:
    need = ("face_cnn.keras", "speech_cnn.keras", "fusion_lstm.pt", "meta.json")
    return all(os.path.exists(os.path.join(ckpt_dir, n)) for n in need)


def get_scorer(baseline: dict, ckpt_dir: str, context: dict | None = None):
    if context is not None and checkpoints_available(ckpt_dir):
        try:
            meta = json.load(open(os.path.join(ckpt_dir, "meta.json")))
            if meta.get("feature_names") == NAMES:
                return LearnedScorer(ckpt_dir, context)
        except Exception:  # noqa: BLE001
            pass
    return BaselineDeviationScorer(baseline)
