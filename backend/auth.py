"""Firebase ID-token verification. DEV_AUTH=1 accepts an X-Dev-User header (local testing only)."""
import json, functools
from flask import current_app, request, g, jsonify

_fb_ready = False


def _init_firebase():
    global _fb_ready
    if _fb_ready:
        return
    import firebase_admin
    from firebase_admin import credentials
    cred = current_app.config["FIREBASE_CREDENTIALS_JSON"]
    if not cred:
        raise RuntimeError("FIREBASE_CREDENTIALS_JSON is not set")
    firebase_admin.initialize_app(credentials.Certificate(json.loads(cred)))
    _fb_ready = True


def current_uid() -> str | None:
    if current_app.config["DEV_AUTH"] and request.headers.get("X-Dev-User"):
        return "dev:" + request.headers["X-Dev-User"][:64]
    h = request.headers.get("Authorization", "")
    if not h.startswith("Bearer "):
        return None
    try:
        _init_firebase()
        from firebase_admin import auth
        return auth.verify_id_token(h[7:])["uid"]
    except Exception:  # noqa: BLE001
        return None


def login_required(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        uid = current_uid()
        if not uid:
            return jsonify(error="Please sign in again."), 401
        g.uid = uid
        return fn(*a, **kw)
    return wrapper
