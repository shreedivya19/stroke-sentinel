import os, sqlite3, glob
from flask import current_app, g

MIG_DIR = os.path.join(os.path.dirname(__file__), "..", "migrations")


def get_db():
    if "db" not in g:
        path = current_app.config["DATABASE_PATH"]
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        g.db = sqlite3.connect(path)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys=ON")
    return g.db


def close_db(_=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def migrate(path: str):
    """Apply migrations/NNN_*.sql in order, once each (tracked in schema_migrations)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TEXT DEFAULT CURRENT_TIMESTAMP)")
    done = {r[0] for r in c.execute("SELECT name FROM schema_migrations")}
    for f in sorted(glob.glob(os.path.join(MIG_DIR, "*.sql"))):
        name = os.path.basename(f)
        if name not in done:
            c.executescript(open(f, encoding="utf-8").read())
            c.execute("INSERT INTO schema_migrations(name) VALUES (?)", (name,))
    c.commit(); c.close()
