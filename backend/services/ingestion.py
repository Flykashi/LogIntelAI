"""Log ingestion: CSV / JSON / JSON-lines / plain text -> normalised records with a data-quality report."""
from __future__ import annotations

import io
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.schemas.models import LogIn

COLMAP = {
    "timestamp": ["timestamp", "time", "ts", "@timestamp", "datetime", "date"],
    "source": ["source", "origin", "system", "app", "application"],
    "service": ["service", "service_name", "component", "module", "logger"],
    "message": ["message", "log_message", "msg", "log", "text", "event", "description"],
    "trace_id": ["trace_id", "traceid", "request_id", "req_id", "correlation_id"],
    "level": ["level", "severity", "log_level", "loglevel"],
    "error_code": ["error_code", "code", "errorcode", "status_code"],
}
_TRACE_RE = re.compile(r"(?i)\b(?:trace|request|req|correlation)[_-]?id[=: ]+([\w\-]{4,64})")
_CODE_RE = re.compile(r"\b(E[A-Z]{2,}\d{0,4}|ERR[-_]\d{2,6}|[A-Z]{2,5}-\d{3,5}|SQLSTATE\s?\w{5}|ORA-\d{5})\b")
_TEXT_RE = re.compile(r"^\s*(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?)?\s*(?:\[?(?P<lvl>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL)\]?)?\s*(?:(?P<svc>[\w.\-]+)\s*[:\-]\s+)?(?P<msg>.+)$", re.I)


class IngestError(ValueError):
    pass


def _pick(row: Dict[str, Any], key: str) -> Optional[Any]:
    lower = {str(k).strip().lower(): v for k, v in row.items()}
    for alias in COLMAP[key]:
        v = lower.get(alias)
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() != "":
            return v
    return None


def _norm_ts(v: Any) -> Tuple[Optional[str], bool]:
    if v is None:
        return None, False
    try:
        t = pd.to_datetime(str(v), errors="raise", utc=True)
        return t.strftime("%Y-%m-%dT%H:%M:%SZ"), False
    except Exception:
        return None, True


def _build(rows: List[Dict[str, Any]], default_source: str) -> Tuple[List[LogIn], Dict[str, Any]]:
    rep = {"rows_read": len(rows), "valid": 0, "dropped_corrupt": 0, "duplicates_removed": 0, "invalid_timestamps": 0, "missing_service": 0}
    out: List[LogIn] = []
    seen = set()
    for r in rows:
        msg = _pick(r, "message")
        if msg is None or not str(msg).strip():
            rep["dropped_corrupt"] += 1
            continue
        msg = str(msg).strip()[:5000]
        ts, bad = _norm_ts(_pick(r, "timestamp"))
        rep["invalid_timestamps"] += int(bad)
        svc = _pick(r, "service")
        trace = _pick(r, "trace_id")
        if trace is None:
            m = _TRACE_RE.search(msg)
            trace = m.group(1) if m else None
        code = _pick(r, "error_code")
        if code is None:
            m = _CODE_RE.search(msg)
            code = m.group(1) if m else None
        key = (ts, str(svc), msg)
        if key in seen:
            rep["duplicates_removed"] += 1
            continue
        seen.add(key)
        rep["missing_service"] += int(svc is None)
        out.append(LogIn(message=msg, source=str(_pick(r, "source") or default_source)[:100], service=str(svc)[:100] if svc is not None else None,
                         timestamp=ts, trace_id=str(trace)[:100] if trace is not None else None,
                         level=str(_pick(r, "level"))[:20] if _pick(r, "level") is not None else None,
                         error_code=str(code)[:50] if code is not None else None))
    rep["valid"] = len(out)
    return out, rep


def parse_csv(data: bytes, default_source: str = "csv") -> Tuple[List[LogIn], Dict[str, Any]]:
    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, on_bad_lines="skip", encoding_errors="replace")
    except Exception as exc:
        raise IngestError(f"Could not parse CSV: {exc}") from exc
    if df.empty:
        raise IngestError("CSV contains no rows")
    cols = {str(c).strip().lower() for c in df.columns}
    if not cols & set(COLMAP["message"]):
        raise IngestError(f"CSV needs a message column (one of {COLMAP['message']}); found {sorted(cols)}")
    return _build(df.to_dict("records"), default_source)


def parse_json(data: bytes, default_source: str = "json") -> Tuple[List[LogIn], Dict[str, Any]]:
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise IngestError("empty JSON file")
    rows: List[Any] = []
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            obj = obj.get("logs") or obj.get("records") or obj.get("data") or [obj]
        if not isinstance(obj, list):
            raise IngestError("JSON must be a list of log objects or {logs: [...]}")
        rows = obj
    except json.JSONDecodeError:
        for line in text.splitlines():  # JSON-lines
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({})
    rows = [r if isinstance(r, dict) else {"message": str(r)} for r in rows]
    return _build(rows, default_source)


def parse_text(data: bytes, default_source: str = "text") -> Tuple[List[LogIn], Dict[str, Any]]:
    rows = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        m = _TEXT_RE.match(line)
        rows.append({"timestamp": m.group("ts"), "level": m.group("lvl"), "service": m.group("svc") if m.group("ts") or m.group("lvl") else None,
                     "message": (m.group("msg") if m.group("ts") or m.group("lvl") else line).strip()} if m else {"message": line.strip()})
    if not rows:
        raise IngestError("text file contains no log lines")
    return _build(rows, default_source)


def parse_file(filename: str, data: bytes, default_source: Optional[str] = None) -> Tuple[List[LogIn], Dict[str, Any]]:
    name = (filename or "").lower()
    src = default_source or (filename or "upload")
    if name.endswith(".csv"):
        return parse_csv(data, src)
    if name.endswith((".json", ".jsonl", ".ndjson")):
        return parse_json(data, src)
    if name.endswith((".txt", ".log")):
        return parse_text(data, src)
    raise IngestError(f"Unsupported file type '{filename}'. Use .csv, .json, .jsonl, .txt or .log")
