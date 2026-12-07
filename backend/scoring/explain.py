"""SHAP explanations for whichever scorer is active (anything with .predict(X)->scores)."""
from __future__ import annotations
import numpy as np
from .baseline import FEATURES, NAMES


def explain(scorer, x: np.ndarray, baseline: dict, top_k: int = 6) -> dict:
    """KernelExplainer with the user's baseline mean as the single background row → each SHAP value is the
    signed change in score (points) attributable to that feature relative to the user's own baseline."""
    bg = np.array(baseline["mean"], dtype=float)[None, :]
    x = np.asarray(x, dtype=float)[None, :]
    method = "shap.KernelExplainer"
    try:
        import shap
        ex = shap.KernelExplainer(scorer.predict, bg)
        sv = np.asarray(ex.shap_values(x, nsamples=2 ** len(NAMES) if len(NAMES) <= 12 else 600, silent=True)).reshape(-1)
        base_value = float(np.ravel(ex.expected_value)[0])
    except Exception:  # noqa: BLE001  (shap missing/failed → one-at-a-time swap, clearly labelled)
        method = "single-feature substitution (SHAP unavailable)"
        base_value = float(scorer.predict(bg)[0])
        sv = np.zeros(len(NAMES))
        for i in range(len(NAMES)):
            t = bg.copy(); t[0, i] = x[0, i]
            sv[i] = scorer.predict(t)[0] - base_value
    items = [{"feature": k, "label": FEATURES[k][2], "today": float(x[0, i]), "baseline": float(bg[0, i]),
              "contribution": float(sv[i])} for i, k in enumerate(NAMES)]
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return {"method": method, "base_value": base_value, "top": items[:top_k], "all": items}
