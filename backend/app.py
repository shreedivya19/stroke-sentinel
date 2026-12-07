from __future__ import annotations
import json, math, os, tempfile
from datetime import datetime, timezone
import numpy as np
from flask import Flask, jsonify, request, g, send_from_directory
from .config import Config
from . import db as dbm
from .auth import login_required
from .features import face as facef, speech as speechf, recall as recallf
from .scoring import baseline as B
from .scoring.explain import explain
from .model.predict import get_scorer

DISCLAIMER = ("Stroke Sentinel is a screening aid, NOT a diagnosis. If you notice sudden face drooping, arm weakness "
              "or slurred speech, call your local emergency number immediately (e.g. 112 / 911 / 999).")
FRONTEND = os.path.join(os.path.dirname(__file__), "..", "frontend")
RANGES = {"symmetry_index": (0, 1), "ear_right": (0, 1.5), "ear_left": (0, 1.5), "ear_mean": (0, 1.5),
          "ear_asymmetry": (0, 1), "mouth_angle": (-90, 90), "mouth_angle_abs": (0, 90)}


def now(): return datetime.now(timezone.utc)
def err(msg, code=400): return jsonify(error=msg), code


def create_app(overrides: dict | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.from_object(Config)
    if overrides: app.config.update(overrides)
    dbm.migrate(app.config["DATABASE_PATH"])
    app.teardown_appcontext(dbm.close_db)

    # ---------- helpers ----------
    def ensure_user():
        db = dbm.get_db()
        db.execute("INSERT OR IGNORE INTO users(id, created_at) VALUES (?,?)", (g.uid, now().isoformat()))
        db.commit()

    def get_session(sid):
        row = dbm.get_db().execute("SELECT * FROM sessions WHERE id=? AND user_id=?", (sid, g.uid)).fetchone()
        return row

    def need_session():
        try:
            sid = int((request.form if request.files else (request.get_json(silent=True) or {})).get("session_id"))
        except (TypeError, ValueError):
            return None, err("session_id is required.")
        s = get_session(sid)
        if not s: return None, err("Session not found.", 404)
        if s["completed_at"]: return None, err("This session is already complete.", 409)
        return s, None

    def save(col, obj, sid):
        d = dbm.get_db(); d.execute(f"UPDATE sessions SET {col}=? WHERE id=?", (json.dumps(obj), sid)); d.commit()

    def public(row):
        f = lambda c: json.loads(row[c]) if row[c] else None
        return {"id": row["id"], "idx": row["idx"], "day": row["day"], "completed": bool(row["completed_at"]),
                "score": row["score"], "level": row["level"], "scorer": row["scorer"],
                "features": f("features_json"), "tasks": {"face": bool(row["face_json"]), "speech": bool(row["speech_json"]),
                                                          "recall": bool(row["recall_json"])}}

    # ---------- static + meta ----------
    @app.get("/")
    def index(): return send_from_directory(FRONTEND, "index.html")

    @app.get("/<path:p>")
    def static_files(p):
        if p.startswith("api/"): return err("Not found.", 404)
        return send_from_directory(FRONTEND, p)

    @app.get("/api/health")
    def health(): return jsonify(ok=True)

    @app.get("/api/config")
    def config():
        cfg = app.config["FIREBASE_WEB_CONFIG_JSON"]
        return jsonify(dev_auth=app.config["DEV_AUTH"], firebase=json.loads(cfg) if cfg else None,
                       total_sessions=Config.TOTAL_SESSIONS, baseline_sessions=Config.BASELINE_SESSIONS)

    # ---------- consent + sessions ----------
    @app.post("/api/consent")
    @login_required
    def consent():
        ensure_user()
        d = dbm.get_db(); d.execute("UPDATE users SET consent_at=? WHERE id=?", (now().isoformat(), g.uid)); d.commit()
        return jsonify(ok=True)

    @app.post("/api/session")
    @login_required
    def new_session():
        ensure_user(); d = dbm.get_db()
        u = d.execute("SELECT consent_at FROM users WHERE id=?", (g.uid,)).fetchone()
        if not u["consent_at"]: return err("Please accept the consent screen first.", 403)
        open_s = d.execute("SELECT * FROM sessions WHERE user_id=? AND completed_at IS NULL ORDER BY idx DESC LIMIT 1", (g.uid,)).fetchone()
        if open_s: return jsonify(session=public(open_s))
        done = d.execute("SELECT COUNT(*) c FROM sessions WHERE user_id=? AND completed_at IS NOT NULL", (g.uid,)).fetchone()["c"]
        if done >= Config.TOTAL_SESSIONS: return err("You have completed all 21 sessions. Export your data any time.", 409)
        today = now().date().isoformat()
        today_n = d.execute("SELECT COUNT(*) c FROM sessions WHERE user_id=? AND day=? AND completed_at IS NOT NULL", (g.uid, today)).fetchone()["c"]
        if today_n >= app.config["MAX_SESSIONS_PER_DAY"]: return err("Today's check-in is done. Come back tomorrow.", 429)
        cur = d.execute("INSERT INTO sessions(user_id, idx, day, created_at) VALUES (?,?,?,?)", (g.uid, done + 1, today, now().isoformat()))
        d.commit()
        return jsonify(session=public(get_session(cur.lastrowid)))

    # ---------- task 1 ----------
    @app.post("/api/face")
    @login_required
    def face_route():
        s, e = need_session()
        if e: return e
        j = request.get_json(silent=True) or {}
        feats, usable = j.get("features") or {}, j.get("usable_frames", 0)
        if not isinstance(usable, (int, float)) or usable < facef.MIN_USABLE_FRAMES:
            return err("We couldn't see your face clearly enough. Please retry in good light, facing the camera.", 422)
        clean = {}
        for k, (lo, hi) in RANGES.items():
            v = feats.get(k)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                return err(f"Invalid face feature '{k}'.", 422)
            clean[k] = float(v)
        series = j.get("series") or []
        series = [[float(x) for x in r[:4]] for r in series[:200] if isinstance(r, list) and len(r) >= 4]
        save("face_json", {**clean, "usable_frames": int(usable), "series": series}, s["id"])
        return jsonify(ok=True)

    # ---------- task 2 / 3 ----------
    def audio_from_request():
        f = request.files.get("audio")
        if not f: return None, err("No audio received. Check microphone permission and try again.")
        fd, path = tempfile.mkstemp(suffix=".bin", prefix="ss_up_"); os.close(fd)
        f.save(path)
        if os.path.getsize(path) > app.config["MAX_AUDIO_MB"] * 1024 * 1024:
            os.remove(path); return None, err(f"Audio too large (max {app.config['MAX_AUDIO_MB']:.0f} MB).", 413)
        return path, None

    @app.post("/api/speech")
    @login_required
    def speech_route():
        s, e = need_session()
        if e: return e
        path, e = audio_from_request()
        if e: return e
        try:
            r = speechf.analyse(path, app.config["MAX_AUDIO_SECONDS"], app.config["WHISPER_MODEL"],
                                transcript_override=request.form.get("transcript_override") if app.config.get("TESTING") else None)
        except speechf.AudioError as ex:
            return err(str(ex), 422)
        except Exception:  # noqa: BLE001
            app.logger.exception("speech failure"); return err("Speech analysis failed on the server. Please try again.", 500)
        save("speech_json", r, s["id"])
        return jsonify(ok=True, fluency_unique_words=r["fluency_unique_words"], speech_rate_wpm=round(r["speech_rate_wpm"], 1),
                       pause_ratio=round(r["pause_ratio"], 3), transcript=r["transcript"])

    @app.post("/api/recall")
    @login_required
    def recall_route():
        if request.files:   # audio mode
            s, e = need_session()
            if e: return e
            path, e = audio_from_request()
            if e: return e
            try:
                fd, wav = tempfile.mkstemp(suffix=".wav"); os.close(fd)
                speechf.convert_to_wav(path, wav, app.config["MAX_AUDIO_SECONDS"])
                text = (request.form.get("transcript_override") if app.config.get("TESTING") else None) or speechf.transcribe(wav, app.config["WHISPER_MODEL"])
            except speechf.AudioError as ex:
                return err(str(ex), 422)
            except Exception:  # noqa: BLE001
                app.logger.exception("recall failure"); return err("Transcription failed on the server. You can type your answers instead.", 500)
            finally:
                for p in (path, locals().get("wav")):
                    if p and os.path.exists(p): os.remove(p)
            mode = "voice"
        else:               # typed fallback
            s, e = need_session()
            if e: return e
            text = str((request.get_json(silent=True) or {}).get("text", ""))[:2000]
            if not text.strip(): return err("Please type at least one animal.")
            mode = "typed"
        r = recallf.count_animals(text); r.update(mode=mode, transcript=text)
        save("recall_json", r, s["id"])
        return jsonify(ok=True, **r)

    # ---------- result ----------
    @app.post("/api/result")
    @login_required
    def result():
        s, e = need_session()
        if e: return e
        missing = [t for t in ("face", "speech", "recall") if not s[f"{t}_json"]]
        if missing: return err(f"Please finish all tasks first (missing: {', '.join(missing)}).", 409)
        parts = [json.loads(s[f"{t}_json"]) for t in ("face", "speech", "recall")]
        vec = B.feature_vector(*parts)
        d = dbm.get_db()
        score = level = scorer_name = expl = None
        if s["idx"] > Config.BASELINE_SESSIONS:
            rows = [json.loads(r["features_json"]) for r in d.execute(
                "SELECT features_json FROM sessions WHERE user_id=? AND idx<=? AND features_json IS NOT NULL ORDER BY idx",
                (g.uid, Config.BASELINE_SESSIONS))]
            base = B.compute_baseline(rows)
            hist = [json.loads(r["features_json"]) for r in d.execute(
                "SELECT features_json FROM sessions WHERE user_id=? AND idx<? AND features_json IS NOT NULL ORDER BY idx", (g.uid, s["idx"]))]
            ctx = {"history": [B.to_row(h) for h in hist], "mfcc": np.array(parts[1]["mfcc_matrix"]), "face_series": np.array(parts[0].get("series") or [])}
            scorer = get_scorer(base, app.config["MODEL_CHECKPOINT_DIR"], ctx)
            x = B.to_row(vec)
            score = float(np.clip(scorer.predict(x)[0], 0, 100)); level = B.level_for_score(score)
            scorer_name = scorer.name
            expl = explain(scorer, x, base)
        d.execute("UPDATE sessions SET features_json=?, score=?, level=?, scorer=?, explanation_json=?, completed_at=? WHERE id=?",
                  (json.dumps(vec), score, level, scorer_name, json.dumps(expl) if expl else None, now().isoformat(), s["id"]))
        d.commit()
        out = {"session": public(get_session(s["id"])), "disclaimer": DISCLAIMER}
        if score is None:
            out["phase"] = "baseline"; out["baseline_progress"] = {"done": s["idx"], "of": Config.BASELINE_SESSIONS}
        else:
            out.update(phase="scored", score=round(score, 1), level=level, scorer=scorer_name,
                       trained_model=scorer_name != B.BaselineDeviationScorer.name, explanation=expl)
        return jsonify(out)

    # ---------- history / export / delete ----------
    @app.get("/api/history")
    @login_required
    def history():
        rows = dbm.get_db().execute("SELECT * FROM sessions WHERE user_id=? AND completed_at IS NOT NULL ORDER BY idx", (g.uid,)).fetchall()
        return jsonify(sessions=[public(r) for r in rows], disclaimer=DISCLAIMER, total=Config.TOTAL_SESSIONS,
                       baseline_sessions=Config.BASELINE_SESSIONS)

    @app.get("/api/export")
    @login_required
    def export():
        rows = dbm.get_db().execute("SELECT * FROM sessions WHERE user_id=? ORDER BY idx", (g.uid,)).fetchall()
        out = []
        for r in rows:
            item = public(r)
            for c, k in (("face_json", "face"), ("recall_json", "recall"), ("explanation_json", "explanation")):
                item[k] = json.loads(r[c]) if r[c] else None
            sp = json.loads(r["speech_json"]) if r["speech_json"] else None
            if sp: sp.pop("mfcc_matrix", None)
            item["speech"] = sp
            out.append(item)
        resp = jsonify(exported_at=now().isoformat(), sessions=out, disclaimer=DISCLAIMER)
        resp.headers["Content-Disposition"] = "attachment; filename=stroke-sentinel-export.json"
        return resp

    @app.delete("/api/data")
    @login_required
    def delete_data():
        d = dbm.get_db(); d.execute("DELETE FROM users WHERE id=?", (g.uid,)); d.commit()   # sessions cascade
        return jsonify(ok=True)

    @app.errorhandler(413)
    def too_big(_): return err("File too large.", 413)

    @app.errorhandler(500)
    def server_err(_): return err("Server error. Please try again.", 500)

    return app


app = create_app() if os.getenv("CREATE_APP_ON_IMPORT", "1") == "1" else None
