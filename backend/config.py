import os
from dotenv import load_dotenv

load_dotenv()


def _b(name, default="0"):
    return os.getenv(name, default).lower() in ("1", "true", "yes")


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-only")
    DATABASE_PATH = os.getenv("DATABASE_PATH", "./data/stroke_sentinel.db")
    DEV_AUTH = _b("DEV_AUTH")
    FIREBASE_CREDENTIALS_JSON = os.getenv("FIREBASE_CREDENTIALS_JSON", "")
    FIREBASE_WEB_CONFIG_JSON = os.getenv("FIREBASE_WEB_CONFIG_JSON", "")
    MAX_AUDIO_MB = float(os.getenv("MAX_AUDIO_MB", "10"))
    MAX_AUDIO_SECONDS = float(os.getenv("MAX_AUDIO_SECONDS", "75"))
    MAX_SESSIONS_PER_DAY = int(os.getenv("MAX_SESSIONS_PER_DAY", "1"))
    TOTAL_SESSIONS = 21
    BASELINE_SESSIONS = 3
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
    MODEL_CHECKPOINT_DIR = os.getenv("MODEL_CHECKPOINT_DIR", "./backend/model/checkpoints")
    MAX_CONTENT_LENGTH = int(MAX_AUDIO_MB * 1024 * 1024) + 4096
