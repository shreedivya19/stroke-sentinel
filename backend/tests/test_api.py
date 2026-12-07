import io, wave, numpy as np, pytest
from backend.app import create_app

H = {"X-Dev-User": "alice"}
FACE = {"features": {"symmetry_index": .05, "ear_right": .3, "ear_left": .3, "ear_mean": .3, "ear_asymmetry": .02,
                     "mouth_angle": 2, "mouth_angle_abs": 2}, "usable_frames": 200, "series": [[.05, .3, .02, 2]] * 50}


def wav_bytes(sec=6):
    t = np.linspace(0, sec, 16000 * sec, endpoint=False)
    y = (0.3 * np.sin(2 * np.pi * 140 * t) * (np.sin(2 * np.pi * 2 * t) > -0.3)).astype(np.float32)
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((y * 32767).astype("<i2").tobytes())
    return b.getvalue()


@pytest.fixture()
def client(tmp_path):
    app = create_app({"DATABASE_PATH": str(tmp_path / "t.db"), "TESTING": True, "DEV_AUTH": True,
                      "MAX_SESSIONS_PER_DAY": 99, "MODEL_CHECKPOINT_DIR": str(tmp_path / "none")})
    return app.test_client()


def run_session(c, headers=H, animals="dog cat lion horse tiger", words="I woke early made coffee and walked outside"):
    sid = c.post("/api/session", headers=headers).get_json()["session"]["id"]
    assert c.post("/api/face", headers=headers, json={"session_id": sid, **FACE}).status_code == 200
    r = c.post("/api/speech", headers=headers, data={"session_id": sid, "transcript_override": words,
                                                     "audio": (io.BytesIO(wav_bytes()), "a.wav")}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    assert c.post("/api/recall", headers=headers, json={"session_id": sid, "text": animals}).status_code == 200
    return c.post("/api/result", headers=headers, json={"session_id": sid}).get_json()


def test_auth_required(client):
    assert client.get("/api/history").status_code == 401


def test_consent_required_before_session(client):
    assert client.post("/api/session", headers=H).status_code == 403


def test_full_21_day_flow_baseline_then_scored_with_shap(client):
    client.post("/api/consent", headers=H)
    for i in range(3):
        r = run_session(client)
        assert r["phase"] == "baseline"
    r = run_session(client, animals="dog")          # clear recall drop on session 4
    assert r["phase"] == "scored" and 0 <= r["score"] <= 100
    assert "untrained" in r["scorer"] and r["trained_model"] is False
    assert r["explanation"]["method"] == "shap.KernelExplainer"
    assert r["explanation"]["top"][0]["feature"] == "recall_animals" and r["explanation"]["top"][0]["contribution"] > 0
    assert "emergency" in r["disclaimer"]
    h = client.get("/api/history", headers=H).get_json()
    assert len(h["sessions"]) == 4


def test_face_validation_and_min_frames(client):
    client.post("/api/consent", headers=H)
    sid = client.post("/api/session", headers=H).get_json()["session"]["id"]
    assert client.post("/api/face", headers=H, json={"session_id": sid, **{**FACE, "usable_frames": 5}}).status_code == 422
    bad = {**FACE, "features": {**FACE["features"], "symmetry_index": 9}}
    assert client.post("/api/face", headers=H, json={"session_id": sid, **bad}).status_code == 422


def test_result_needs_all_tasks(client):
    client.post("/api/consent", headers=H)
    sid = client.post("/api/session", headers=H).get_json()["session"]["id"]
    assert client.post("/api/result", headers=H, json={"session_id": sid}).status_code == 409


def test_users_are_isolated_and_delete_removes_everything(client):
    client.post("/api/consent", headers=H); run_session(client)
    bob = {"X-Dev-User": "bob"}
    client.post("/api/consent", headers=bob)
    sid = client.get("/api/history", headers=H).get_json()["sessions"][0]["id"]
    assert client.post("/api/face", headers=bob, json={"session_id": sid, **FACE}).status_code == 404
    assert client.get("/api/history", headers=bob).get_json()["sessions"] == []
    ex = client.get("/api/export", headers=H).get_json()
    assert len(ex["sessions"]) == 1 and "mfcc_matrix" not in ex["sessions"][0]["speech"]
    assert client.delete("/api/data", headers=H).status_code == 200
    assert client.get("/api/history", headers=H).get_json()["sessions"] == []


def test_audio_limits_and_garbage(client):
    client.post("/api/consent", headers=H)
    sid = client.post("/api/session", headers=H).get_json()["session"]["id"]
    r = client.post("/api/speech", headers=H, data={"session_id": sid, "audio": (io.BytesIO(b"notaudio"), "a.webm")}, content_type="multipart/form-data")
    assert r.status_code == 422
    r = client.post("/api/speech", headers=H, data={"session_id": sid, "transcript_override": "hello there", "audio": (io.BytesIO(wav_bytes(12)), "a.wav")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    client.application.config["MAX_AUDIO_SECONDS"] = 5
    r = client.post("/api/speech", headers=H, data={"session_id": sid, "transcript_override": "hello there", "audio": (io.BytesIO(wav_bytes(12)), "a.wav")}, content_type="multipart/form-data")
    assert r.status_code == 422 and "too long" in r.get_json()["error"]


def test_no_audio_left_on_disk(client, tmp_path):
    import glob, tempfile
    before = set(glob.glob(tempfile.gettempdir() + "/ss_*"))
    client.post("/api/consent", headers=H); run_session(client)
    assert set(glob.glob(tempfile.gettempdir() + "/ss_*")) == before
