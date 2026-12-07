import json, sqlite3, os, uuid
from datetime import datetime, timezone

SCHEMA = '''
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS profiles(user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE, data TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'complete');
CREATE TABLE IF NOT EXISTS features(session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE, face TEXT NOT NULL, speech TEXT NOT NULL, recall TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scores(session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE, score REAL NOT NULL, level TEXT NOT NULL, scorer TEXT NOT NULL, details TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS explanations(session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE, data TEXT NOT NULL);
'''

def now(): return datetime.now(timezone.utc).isoformat()
class Store:
    def __init__(self, path=None):
        self.path = path or os.getenv('DATABASE_PATH','data/stroke_sentinel.db')
        if self.path != ':memory:': os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        self._init()
    def connect(self):
        c=sqlite3.connect(self.path); c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON'); return c
    def _init(self):
        with self.connect() as c: c.executescript(SCHEMA)
    def ensure_user(self, uid):
        with self.connect() as c: c.execute('INSERT OR IGNORE INTO users VALUES (?,?)',(uid,now()))
    def save_profile(self, uid, data):
        self.ensure_user(uid)
        with self.connect() as c: c.execute('INSERT INTO profiles VALUES (?,?,?) ON CONFLICT(user_id) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at',(uid,json.dumps(data),now()))
    def get_profile(self, uid):
        with self.connect() as c: r=c.execute('SELECT data FROM profiles WHERE user_id=?',(uid,)).fetchone()
        return json.loads(r['data']) if r else {}
    def add_session(self, uid, face, speech, recall, score):
        self.ensure_user(uid); sid=str(uuid.uuid4())
        with self.connect() as c:
            c.execute('INSERT INTO sessions(id,user_id,created_at) VALUES (?,?,?)',(sid,uid,now()))
            c.execute('INSERT INTO features VALUES (?,?,?,?)',(sid,json.dumps(face),json.dumps(speech),json.dumps(recall)))
            c.execute('INSERT INTO scores VALUES (?,?,?,?,?)',(sid,score['score'],score['level'],score['scorer'],json.dumps(score['details'])))
            c.execute('INSERT INTO explanations VALUES (?,?)',(sid,json.dumps(score.get('explanation',{}))))
        return sid
    def history(self, uid, limit=70):
        with self.connect() as c:
            rows=c.execute('SELECT s.id,s.created_at,sc.score,sc.level,sc.scorer,sc.details,f.face,f.speech,f.recall FROM sessions s JOIN scores sc ON sc.session_id=s.id JOIN features f ON f.session_id=s.id WHERE s.user_id=? ORDER BY s.created_at DESC LIMIT ?', (uid,limit)).fetchall()
        out=[]
        for r in rows:
            d=dict(r)
            for k in ('details','face','speech','recall'): d[k]=json.loads(d[k])
            out.append(d)
        return out
    def delete_user(self, uid):
        with self.connect() as c: c.execute('DELETE FROM users WHERE id=?',(uid,))
