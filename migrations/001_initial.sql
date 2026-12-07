-- Applied automatically by app/services/store.py on startup.
CREATE TABLE users(id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE profiles(user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, data TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE sessions(id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'complete');
CREATE TABLE features(session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE, face TEXT NOT NULL, speech TEXT NOT NULL, recall TEXT NOT NULL);
CREATE TABLE scores(session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE, score REAL NOT NULL, level TEXT NOT NULL, scorer TEXT NOT NULL, details TEXT NOT NULL);
CREATE TABLE explanations(session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE, data TEXT NOT NULL);
