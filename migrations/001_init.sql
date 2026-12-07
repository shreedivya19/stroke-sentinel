CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  consent_at TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,                 -- 1..21, order within the user's programme
  day TEXT NOT NULL,                    -- UTC date YYYY-MM-DD
  created_at TEXT NOT NULL,
  face_json TEXT,                       -- averaged face features + downsampled per-frame series (no video)
  speech_json TEXT,                     -- speech features + MFCC matrix (no audio)
  recall_json TEXT,
  features_json TEXT,                   -- flat scalar feature vector used by the scorer
  score REAL, level TEXT, scorer TEXT, explanation_json TEXT,
  completed_at TEXT,
  UNIQUE(user_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, idx);
