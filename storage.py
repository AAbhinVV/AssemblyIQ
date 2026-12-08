"""Local audit persistence. No reviewer decisions are used as detector predictions."""
import json,sqlite3
from pathlib import Path
from datetime import datetime,timezone

DB=Path(__file__).parent/'local-state'/'inspection.sqlite3'

def connect(path=None):
    target=Path(path) if path else DB;target.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(target)
    con.execute('CREATE TABLE IF NOT EXISTS records (kind TEXT, id TEXT, payload TEXT, updated TEXT, PRIMARY KEY(kind,id))')
    return con

def save(kind,key,payload,path=None):
    with connect(path) as con:
        con.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?)',(kind,key,json.dumps(payload),datetime.now(timezone.utc).isoformat()))

def load(kind,key,path=None):
    with connect(path) as con:
        row=con.execute('SELECT payload FROM records WHERE kind=? AND id=?',(kind,key)).fetchone()
    return json.loads(row[0]) if row else None

def history(path=None):
    with connect(path) as con:
        return [dict(kind=r[0],id=r[1],updated=r[2]) for r in con.execute('SELECT kind,id,updated FROM records ORDER BY updated DESC LIMIT 50')]
