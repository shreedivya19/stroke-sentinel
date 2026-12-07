import numpy as np, pytest
from backend.features import face
from backend.features.recall import count_animals
from backend.features.nlp import fluency_unique_words


def synthetic_face(droop=0.0, asym=0.0, eye_open=0.3):
    """Build a 478-point dummy mesh with controlled geometry (pixel units, midline x=100)."""
    lm = np.zeros((478, 2))
    lm[face.MID_TOP] = (100, 0); lm[face.MID_BOTTOM] = (100, 200)
    for r, l in face.SYM_PAIRS:
        lm[r] = (60, 100); lm[l] = (140 + asym, 100)
    lm[face.MOUTH_R] = (70, 150); lm[face.MOUTH_L] = (130, 150 + droop)
    lm[face.EYE_OUTER_R] = (60, 80); lm[face.EYE_OUTER_L] = (140, 80)
    for idx, cx in ((face.EYE_R, 70), (face.EYE_L, 130)):
        w, h = 20, 20 * eye_open * 2
        lm[idx[0]] = (cx - w / 2, 80); lm[idx[3]] = (cx + w / 2, 80)
        lm[idx[1]] = (cx - 3, 80 - h / 2); lm[idx[2]] = (cx + 3, 80 - h / 2)
        lm[idx[5]] = (cx - 3, 80 + h / 2); lm[idx[4]] = (cx + 3, 80 + h / 2)
    return lm


def test_ear_open_vs_closed():
    assert face.eye_aspect_ratio(synthetic_face(eye_open=0.3), face.EYE_R) == pytest.approx(0.6, abs=1e-6)
    assert face.eye_aspect_ratio(synthetic_face(eye_open=0.05), face.EYE_R) < 0.15


def test_symmetry_perfect_and_asymmetric():
    assert face.symmetry_index(synthetic_face()) == pytest.approx(0.0, abs=1e-9)
    assert face.symmetry_index(synthetic_face(asym=20)) > 0.05


def test_mouth_angle_zero_and_droop():
    assert face.mouth_angle_deg(synthetic_face()) == pytest.approx(0.0, abs=1e-6)
    assert abs(face.mouth_angle_deg(synthetic_face(droop=15))) > 10


def test_aggregate_discards_and_requires_min_frames():
    good = face.frame_features(synthetic_face())
    agg = face.aggregate_frames([good] * 25 + [None] * 5 + [{**good, "ear_mean": float("nan")}])
    assert agg["usable_frames"] == 25
    with pytest.raises(ValueError):
        face.aggregate_frames([good] * 19)


def test_recall_counts_unique_plurals_and_bigrams():
    r = count_animals("dog, cats, cat, a polar bear, horses, table, lion and Lions")
    assert r["count"] == 5 and "polar bear" in r["animals"]


def test_fluency_ignores_stopwords_and_dupes():
    assert fluency_unique_words("I woke up and I made coffee, coffee and toast") == fluency_unique_words("woke make coffee toast")
