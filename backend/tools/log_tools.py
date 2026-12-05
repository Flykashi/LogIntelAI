"""Safe, READ-ONLY investigation tools. They only query the application's SQLite log store and the knowledge base.
No shell, no network, no file writes, no infrastructure access."""
from __future__ import annotations

import time
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from backend.classifiers.taxonomy import SEV_RANK
from backend.database.db import Database
from backend.rag.pipeline import RagPipeline
from backend.rag.retriever import tokenize
from backend.services.text import template_of

TOOL_SPECS = {
    "search_logs": "Keyword search over stored log messages.",
    "find_related_errors": "Find error logs related to anchor logs (same trace id, same service within a time window, or same message template).",
    "get_logs_by_category": "List stored logs of a given category.",
    "get_logs_by_service": "List stored logs of a given service.",
    "get_logs_by_time_range": "List stored logs between two ISO timestamps (optionally one service).",
    "count_error_frequency": "Count error-like logs grouped by template, service or category.",
    "search_knowledge_base": "Hybrid (semantic + BM25) search in the troubleshooting knowledge base.",
    "retrieve_similar_incidents": "Search human-reviewed, resolved incidents similar to a query.",
    "analyze_log_patterns": "Summarise templates, services, time span and earliest error for a set of logs.",
}


def _ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def is_errorish(row: Dict[str, Any]) -> bool:
    return SEV_RANK.get(row.get("severity") or "INFO", 0) >= SEV_RANK["MEDIUM"]


class LogTools:
    def __init__(self, db: Database, rag: Optional[RagPipeline]):
        self.db, self.rag = db, rag
        self.calls: List[Dict[str, Any]] = []
        self._fns: Dict[str, Callable[..., Any]] = {n: getattr(self, n) for n in TOOL_SPECS}

    def run(self, name: str, **kwargs: Any) -> Any:
        """Execute a whitelisted tool and record an observable trace entry."""
        if name not in self._fns:
            raise ValueError(f"tool '{name}' is not allowed")
        t0 = time.perf_counter()
        res = self._fns[name](**kwargs)
        n = len(res) if isinstance(res, (list, tuple)) else (len(res.get("templates", [])) if isinstance(res, dict) else None)
        args = {k: (v if not isinstance(v, list) or len(v) <= 8 else f"[{len(v)} items]") for k, v in kwargs.items()}
        self.calls.append({"tool": name, "args": args, "result_count": n, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})
        return res

    def search_logs(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        terms = tokenize(query)[:6]
        if not terms:
            return []
        where = " OR ".join("message LIKE ?" for _ in terms)
        return self.db.query_logs(f"({where})", [f"%{t}%" for t in terms], limit)

    def get_logs_by_category(self, category: str, limit: int = 100) -> List[Dict[str, Any]]:
        return self.db.query_logs("category=?", [category], limit)

    def get_logs_by_service(self, service: str, limit: int = 100) -> List[Dict[str, Any]]:
        return self.db.query_logs("service=?", [service], limit, order="ts ASC, id ASC")

    def get_logs_by_time_range(self, start: str, end: str, service: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        w, p = "ts BETWEEN ? AND ?", [start, end]
        if service:
            w += " AND service=?"
            p.append(service)
        return self.db.query_logs(w, p, limit, order="ts ASC, id ASC")

    def find_related_errors(self, anchor_ids: List[int], window_minutes: int = 5, limit: int = 200) -> List[Dict[str, Any]]:
        anchors = self.db.get_logs(anchor_ids)
        found: Dict[int, Dict[str, Any]] = {}
        aset = set(anchor_ids)
        for a in anchors:
            if a.get("trace_id"):
                for r in self.db.query_logs("trace_id=?", [a["trace_id"]], limit):
                    found[r["id"]] = r
            t = _ts(a.get("ts"))
            if t is not None:
                lo, hi = (t - timedelta(minutes=window_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ"), (t + timedelta(minutes=window_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
                for r in self.db.query_logs("ts BETWEEN ? AND ?", [lo, hi], limit, order="ts ASC, id ASC"):
                    if is_errorish(r):
                        found[r["id"]] = r
            elif a.get("service"):
                for r in self.db.query_logs("service=? AND batch_id=?", [a["service"], a.get("batch_id")], limit):
                    if is_errorish(r):
                        found[r["id"]] = r
        return [r for i, r in sorted(found.items()) if i not in aset][:limit]

    def count_error_frequency(self, group_by: str = "template", log_ids: Optional[List[int]] = None, top: int = 10) -> List[Dict[str, Any]]:
        rows = self.db.get_logs(log_ids) if log_ids else self.db.query_logs("severity IN ('MEDIUM','HIGH','CRITICAL')", [], 2000)
        rows = [r for r in rows if is_errorish(r)] or rows
        key = {"template": lambda r: template_of(r["message"]), "service": lambda r: r.get("service") or "unknown", "category": lambda r: r.get("category") or "unknown"}.get(group_by)
        if key is None:
            raise ValueError("group_by must be template|service|category")
        return [{"key": k, "count": c} for k, c in Counter(key(r) for r in rows).most_common(top)]

    def analyze_log_patterns(self, log_ids: List[int]) -> Dict[str, Any]:
        rows = self.db.get_logs(log_ids)
        tmpl = Counter(template_of(r["message"]) for r in rows)
        timed = sorted([r for r in rows if r.get("ts")], key=lambda r: (r["ts"], r["id"]))
        err_timed = [r for r in timed if is_errorish(r)]
        first = (err_timed or timed or [None])[0]
        return {"count": len(rows), "templates": [{"template": t, "count": c} for t, c in tmpl.most_common(8)],
                "repeated_templates": [t for t, c in tmpl.items() if c >= 3],
                "services": dict(Counter(r.get("service") or "unknown" for r in rows)), "categories": dict(Counter(r.get("category") for r in rows)),
                "severities": dict(Counter(r.get("severity") for r in rows)), "trace_ids": sorted({r["trace_id"] for r in rows if r.get("trace_id")})[:10],
                "time_span": [timed[0]["ts"], timed[-1]["ts"]] if timed else None,
                "earliest_error": ({"id": first["id"], "ts": first.get("ts"), "service": first.get("service"), "message": first["message"][:160]} if first else None)}

    def search_knowledge_base(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.rag.search(query, top_k, "hybrid", doc_type="document") if self.rag else []

    def retrieve_similar_incidents(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        return self.rag.search(query, top_k, "hybrid", doc_type="resolved_incident") if self.rag else []
