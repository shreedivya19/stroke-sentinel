import numpy as np
from backend.scoring import baseline as B
from backend.scoring.explain import explain


def row(**kw):
    d = dict(symmetry_index=.05, ear_mean=.30, ear_asymmetry=.03, mouth_angle_abs=3, pitch_mean=150, pitch_std=30,
             speech_rate_wpm=130, pause_ratio=.2, fluency_unique_words=25, recall_animals=12, mfcc_std_mean=20)
    d.update(kw); return d


def make():
    rng = np.random.default_rng(0)
    rows = [row(speech_rate_wpm=130 + rng.normal(0, 3), recall_animals=12 + i % 2) for i in range(3)]
    return B.compute_baseline(rows)


def test_baseline_mean_std_and_floor():
    base = make()
    assert base["n"] == 3 and all(s > 0 for s in base["std"])
    flat = B.compute_baseline([row()] * 3)         # zero variance → floor applies
    assert min(flat["std"]) > 0


def test_baseline_day_scores_stable_and_decline_scores_higher():
    base = make(); sc = B.BaselineDeviationScorer(base)
    same = sc.predict(np.array(base["mean"]))[0]
    bad = sc.predict(B.to_row(row(symmetry_index=.2, mouth_angle_abs=14, speech_rate_wpm=80, recall_animals=4,
                                 fluency_unique_words=10, pause_ratio=.5)))[0]
    assert B.level_for_score(same) == "Stable" and bad > 50 and B.level_for_score(bad) == "Alert"


def test_direction_improvement_does_not_raise_score():
    base = make(); sc = B.BaselineDeviationScorer(base)
    better = sc.predict(B.to_row(row(recall_animals=20, speech_rate_wpm=160)))[0]
    assert better <= sc.predict(np.array(base["mean"]))[0] + 1e-6


def test_levels_boundaries():
    assert [B.level_for_score(s) for s in (24.9, 25, 50, 50.1)] == ["Stable", "Watch", "Watch", "Alert"]


def test_shap_signs_and_additivity():
    base = make(); sc = B.BaselineDeviationScorer(base)
    x = B.to_row(row(mouth_angle_abs=15, recall_animals=20))
    ex = explain(sc, x, base)
    by = {d["feature"]: d["contribution"] for d in ex["all"]}
    assert by["mouth_angle_abs"] > 0 and by["recall_animals"] < 0
    assert abs(ex["base_value"] + sum(by.values()) - sc.predict(x)[0]) < 0.5   # SHAP efficiency
    assert ex["method"] == "shap.KernelExplainer"


def test_user_z_uses_first_three_sessions_as_baseline():
    from backend.model.data import user_z
    rows = np.array([B.to_row(row(recall_animals=r)) for r in (12, 13, 12, 12, 4)])
    z = user_z(rows)
    i = B.NAMES.index("recall_animals")
    assert abs(z[:3, i].mean()) < 1e-6 and z[4, i] < -2 and z.shape == rows.shape
