"""SQLite persistence (connection-per-call, WAL; safe across FastAPI worker threads)."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, ts TEXT, source TEXT, service TEXT, message TEXT NOT NULL,
  trace_id TEXT, declared_level TEXT, error_code TEXT, category TEXT, method TEXT, confidence REAL, confidence_type TEXT,
  severity TEXT, status TEXT, explanation TEXT, latency_ms REAL, model_version TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS ix_logs_batch ON logs(batch_id);
CREATE INDEX IF NOT EXISTS ix_logs_cat ON logs(category);
CREATE INDEX IF NOT EXISTS ix_logs_service ON logs(service);
CREATE TABLE IF NOT EXISTS incidents(
  incident_id TEXT PRIMARY KEY, title TEXT, status TEXT, severity TEXT, category TEXT, log_ids TEXT, report TEXT, trace TEXT,
  analysis_mode TEXT, resolved INTEGER DEFAULT 0, confirmed_root_cause TEXT, resolution_notes TEXT, rating INTEGER,
  reviewer TEXT, promoted INTEGER DEFAULT 0, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS documents(
  document_id TEXT PRIMARY KEY, filename TEXT, sha256 TEXT UNIQUE, kind TEXT, size_bytes INTEGER, chunks INTEGER,
  pages INTEGER, status TEXT, stored_path TEXT, created_at TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.init()

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")
            yield c
            c.commit()
        finally:
            c.close()

    def init(self) -> None:
        with self._lock, self.conn() as c:
            c.executescript(SCHEMA)
            if "stored_path" not in {r["name"] for r in c.execute("PRAGMA table_info(documents)")}:
                c.execute("ALTER TABLE documents ADD COLUMN stored_path TEXT")

    def ping(self) -> bool:
        with self.conn() as c:
            c.execute("SELECT 1")
        return True

    def insert_logs(self, rows: List[Dict[str, Any]], batch_id: str) -> List[int]:
        ids: List[int] = []
        with self._lock, self.conn() as c:
            for r in rows:
                cur = c.execute(
                    "INSERT INTO logs(batch_id,ts,source,service,message,trace_id,declared_level,error_code,category,method,"
                    "confidence,confidence_type,severity,status,explanation,latency_ms,model_version,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (batch_id, r.get("timestamp"), r.get("source"), r.get("service"), r["message"], r.get("trace_id"),
                     r.get("level"), r.get("error_code"), r.get("category"), r.get("method"), r.get("confidence"),
                     r.get("confidence_type"), r.get("severity"), r.get("status"), r.get("explanation"),
                     r.get("latency_ms"), r.get("model_version"), now()))
                ids.append(int(cur.lastrowid))
        return ids

    def query_logs(self, where: str = "", params: Iterable[Any] = (), limit: int = 500, order: str = "id ASC") -> List[Dict[str, Any]]:
        sql = "SELECT * FROM logs " + (f"WHERE {where} " if where else "") + f"ORDER BY {order} LIMIT ?"
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, (*params, int(limit))).fetchall()]

    def get_logs(self, ids: List[int]) -> List[Dict[str, Any]]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        with self.conn() as c:
            return [dict(r) for r in c.execute(f"SELECT * FROM logs WHERE id IN ({q}) ORDER BY id", ids).fetchall()]

    def count(self, table: str, where: str = "", params: Iterable[Any] = ()) -> int:
        assert table in ("logs", "incidents", "documents")
        with self.conn() as c:
            return int(c.execute(f"SELECT COUNT(*) FROM {table} " + (f"WHERE {where}" if where else ""), tuple(params)).fetchone()[0])

    def group_count(self, col: str, where: str = "") -> Dict[str, int]:
        assert col in ("category", "severity", "method", "service", "source", "status")
        with self.conn() as c:
            rows = c.execute(f"SELECT {col} k, COUNT(*) n FROM logs " + (f"WHERE {where} " if where else "") + "GROUP BY k ORDER BY n DESC").fetchall()
        return {str(r["k"]): int(r["n"]) for r in rows}

    def log_stats(self) -> Dict[str, Any]:
        with self.conn() as c:
            r = c.execute("SELECT COUNT(*) n, AVG(latency_ms) avg_ms FROM logs").fetchone()
            llm = c.execute("SELECT COUNT(*) FROM logs WHERE method='llm'").fetchone()[0]
        return {"total": int(r["n"]), "avg_latency_ms": float(r["avg_ms"]) if r["avg_ms"] is not None else None, "llm_calls": int(llm)}

    def create_incident(self, title: str, log_ids: List[int], severity: str = "LOW", category: str = "Unknown") -> str:
        iid = "INC-" + uuid.uuid4().hex[:8].upper()
        t = now()
        with self._lock, self.conn() as c:
            c.execute("INSERT INTO incidents(incident_id,title,status,severity,category,log_ids,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                      (iid, title, "running", severity, category, json.dumps(log_ids), t, t))
        return iid

    def update_incident(self, iid: str, **fields: Any) -> None:
        allowed = {"title", "status", "severity", "category", "report", "trace", "analysis_mode", "resolved", "confirmed_root_cause",
                   "resolution_notes", "rating", "reviewer", "promoted"}
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"cannot update field {k}")
            sets.append(f"{k}=?")
            vals.append(json.dumps(v, default=str) if k in ("report", "trace") and not isinstance(v, str) else v)
        sets.append("updated_at=?")
        vals.append(now())
        with self._lock, self.conn() as c:
            c.execute(f"UPDATE incidents SET {', '.join(sets)} WHERE incident_id=?", (*vals, iid))

    def get_incident(self, iid: str) -> Optional[Dict[str, Any]]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM incidents WHERE incident_id=?", (iid,)).fetchone()
        return self._inc(r) if r else None

    @staticmethod
    def _inc(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        for k in ("log_ids", "report", "trace"):
            if d.get(k):
                try:
                    d[k] = json.loads(d[k])
                except (TypeError, ValueError):
                    pass
        return d

    def list_incidents(self, status: Optional[str] = None, severity: Optional[str] = None, q: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        where, params = [], []
        if status:
            where.append("status=?"); params.append(status)
        if severity:
            where.append("severity=?"); params.append(severity)
        if q:
            where.append("(title LIKE ? OR report LIKE ?)"); params += [f"%{q}%", f"%{q}%"]
        sql = "SELECT * FROM incidents " + (("WHERE " + " AND ".join(where)) if where else "") + " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        with self.conn() as c:
            return [self._inc(r) for r in c.execute(sql, (*params, limit)).fetchall()]

    def add_document(self, d: Dict[str, Any]) -> None:
        with self._lock, self.conn() as c:
            c.execute("INSERT INTO documents(document_id,filename,sha256,kind,size_bytes,chunks,pages,status,stored_path,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (d["document_id"], d["filename"], d["sha256"], d.get("kind"), d.get("size_bytes"), d.get("chunks"), d.get("pages"), d.get("status", "indexed"), d.get("stored_path"), now()))

    def find_document_by_hash(self, sha: str) -> Optional[Dict[str, Any]]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM documents WHERE sha256=?", (sha,)).fetchone()
        return dict(r) if r else None

    def list_documents(self) -> List[Dict[str, Any]]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM documents ORDER BY created_at DESC, rowid DESC").fetchall()]

    def promoted_incidents(self) -> List[Dict[str, Any]]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM incidents WHERE promoted=1 AND confirmed_root_cause IS NOT NULL").fetchall()]

    def delete_document(self, did: str) -> bool:
        with self._lock, self.conn() as c:
            return c.execute("DELETE FROM documents WHERE document_id=?", (did,)).rowcount > 0
