"""Versioned REST API."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse

from backend.agents.graph import run_investigation
from backend.core.security import safe_filename
from backend.core.state import AppState
from backend.rag.document_loader import DocumentError
from backend.schemas.models import (ApproveRequest, BatchRequest, BatchResponse, ClassificationResult, ClassifyRequest, FeedbackRequest,
                                    InvestigateRequest, LogIn, SearchRequest)
from backend.services.ingestion import IngestError, parse_file
from backend.services.patterns import discover_patterns
from backend.services.reporting import render_text_report

router = APIRouter()
v1 = APIRouter(prefix="/api/v1")


def S(request: Request) -> AppState:
    return request.app.state.rs


async def read_limited(file: UploadFile, max_mb: int) -> bytes:
    data = await file.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"file exceeds the {max_mb} MB upload limit")
    return data


@router.get("/health", tags=["health"])
def health(request: Request) -> Dict[str, Any]:
    st = S(request)
    return {"status": "ok", "app_mode": st.settings.app_mode, "uptime_s": round(time.time() - st.started, 1)}


@router.get("/ready", tags=["health"])
def ready(request: Request):
    st = S(request)
    comps = {"database": False, "classifier": st.ml.available, "knowledge_base": st.rag is not None, "llm": st.llm.enabled}
    emb = st.rag.embedder.describe() if st.rag else None
    try:
        comps["database"] = st.db.ping()
    except Exception:
        pass
    ok = comps["database"]  # regex tier + dashboards work even without model/LLM/RAG (graceful degradation)
    degraded = [k for k in ("classifier", "knowledge_base") if not comps[k]]
    if emb and emb["kind"] != "transformer":
        degraded.append("transformer_embeddings")
    body = {"ready": ok, "components": comps, "embeddings": emb, "degraded": degraded,
            "llm_note": None if comps["llm"] else "LLM tier disabled (demo mode or missing key/model); local classification active"}
    if not ok:
        raise HTTPException(503, body)
    return body


def _classify(st: AppState, logs: List[LogIn], strategy: str, persist: bool, batch_id: Optional[str] = None) -> BatchResponse:
    if len(logs) > st.settings.max_batch_size:
        raise HTTPException(413, f"batch too large (max {st.settings.max_batch_size})")
    t0 = time.perf_counter()
    results = st.hybrid.classify_batch(logs, strategy)
    batch_id = batch_id or ("B-" + uuid.uuid4().hex[:8])
    if persist:
        rows = [{**l.model_dump(), **r.model_dump(exclude={"source", "service", "timestamp", "message"}), "message": l.message, "source": l.source,
                 "service": l.service, "timestamp": l.timestamp} for l, r in zip(logs, results)]
        ids = st.db.insert_logs(rows, batch_id)
        for r, i in zip(results, ids):
            r.log_id = i
    n = len(results)
    methods = pd.Series([r.method for r in results]).value_counts().to_dict()
    summary = {"total_ms": round((time.perf_counter() - t0) * 1000, 2), "avg_latency_ms": round(sum(r.latency_ms for r in results) / max(1, n), 3),
               "by_method": methods, "by_category": pd.Series([r.category for r in results]).value_counts().to_dict(),
               "by_severity": pd.Series([r.severity for r in results]).value_counts().to_dict(),
               "abstained": methods.get("abstain", 0), "llm_calls": methods.get("llm", 0), "classifier": st.ml.version,
               "llm_enabled": st.llm.enabled, "ml_available": st.ml.available}
    return BatchResponse(batch_id=batch_id if persist else None, count=n, results=results, summary=summary)


@v1.post("/classify", response_model=ClassificationResult, tags=["classification"])
def classify(req: ClassifyRequest, request: Request):
    return _classify(S(request), [req.log], req.strategy, req.persist).results[0]


@v1.post("/classify/batch", response_model=BatchResponse, tags=["classification"])
def classify_batch(req: BatchRequest, request: Request):
    return _classify(S(request), req.logs, req.strategy, req.persist)


@v1.post("/classify/file", response_model=BatchResponse, tags=["classification"])
async def classify_file(request: Request, file: UploadFile = File(...), strategy: str = Form("enhanced"), persist: bool = Form(True)):
    st = S(request)
    if strategy not in ("enhanced", "reference"):
        raise HTTPException(422, "strategy must be 'enhanced' or 'reference'")
    data = await read_limited(file, st.settings.max_upload_mb)
    try:
        logs, rep = parse_file(safe_filename(file.filename or ""), data)
    except IngestError as exc:
        raise HTTPException(422, str(exc))
    if not logs:
        raise HTTPException(422, "no valid log rows found in file")
    out = _classify(st, logs, strategy, persist)
    out.ingestion = rep
    return out


@v1.get("/logs", tags=["classification"])
def list_logs(request: Request, batch_id: Optional[str] = None, category: Optional[str] = None, severity: Optional[str] = None,
              service: Optional[str] = None, q: Optional[str] = None, limit: int = Query(300, ge=1, le=2000)):
    where, p = [], []
    for col, v in (("batch_id", batch_id), ("category", category), ("severity", severity), ("service", service)):
        if v:
            where.append(f"{col}=?"); p.append(v)
    if q:
        where.append("message LIKE ?"); p.append(f"%{q}%")
    return S(request).db.query_logs(" AND ".join(where), p, limit, order="id DESC")


@v1.post("/patterns/discover", tags=["classification"])
def patterns(request: Request, batch_id: Optional[str] = None, eps: float = Query(0.35, ge=0.05, le=1.0), min_samples: int = Query(3, ge=2, le=50)):
    st = S(request)
    rows = st.db.query_logs("batch_id=?" if batch_id else "", [batch_id] if batch_id else [], 3000)
    return discover_patterns([r["message"] for r in rows], eps, min_samples)


@v1.get("/samples", tags=["samples"])
def samples(request: Request):
    d = S(request).settings.samples_path
    return [{"name": p.name, "size_bytes": p.stat().st_size} for p in sorted(d.glob("*")) if p.suffix in (".csv", ".json", ".log") and p.name != "manual_test_set.csv"]


@v1.post("/samples/{name}/load", response_model=BatchResponse, tags=["samples"])
def load_sample(name: str, request: Request, strategy: str = "enhanced"):
    st = S(request)
    p = (st.settings.samples_path / safe_filename(name))
    if not p.exists():
        raise HTTPException(404, "sample not found")
    try:
        logs, rep = parse_file(p.name, p.read_bytes(), default_source=p.stem)
    except IngestError as exc:
        raise HTTPException(422, str(exc))
    out = _classify(st, logs, strategy, True)
    out.ingestion = rep
    return out


def _run(st: AppState, iid: str, ids: List[int]) -> None:
    run_investigation(st.db, st.rag, st.llm, st.settings, iid, ids)


@v1.post("/investigate", tags=["investigation"])
def investigate(req: InvestigateRequest, request: Request, bg: BackgroundTasks):
    st = S(request)
    ids = list(dict.fromkeys(req.log_ids))
    if req.logs:
        out = _classify(st, req.logs, "enhanced", True)
        ids += [r.log_id for r in out.results if r.log_id]
    if not ids:
        raise HTTPException(422, "provide log_ids (from /api/v1/logs) or logs")
    found = {r["id"] for r in st.db.get_logs(ids)}
    missing = [i for i in ids if i not in found]
    if missing:
        raise HTTPException(404, f"unknown log ids: {missing[:10]}")
    first = st.db.get_logs(ids[:1])[0]
    iid = st.db.create_incident(req.title or f"Investigation of {len(ids)} log(s)", ids, first.get("severity") or "LOW", first.get("category") or "Unknown")
    if req.wait:
        report = run_investigation(st.db, st.rag, st.llm, st.settings, iid, ids)
        return {"incident_id": iid, "status": report.get("status"), "report": report}
    bg.add_task(_run, st, iid, ids)
    return {"incident_id": iid, "status": "running", "report": None}


@v1.get("/investigations/{incident_id}", tags=["investigation"])
def get_investigation(incident_id: str, request: Request):
    inc = S(request).db.get_incident(incident_id)
    if not inc:
        raise HTTPException(404, "incident not found")
    return inc


@v1.get("/incidents", tags=["incidents"])
def incidents(request: Request, status: Optional[str] = None, severity: Optional[str] = None, q: Optional[str] = None, limit: int = Query(100, ge=1, le=500)):
    rows = S(request).db.list_incidents(status, severity, q, limit)
    for r in rows:  # list view: keep payload small
        rep = r.get("report") if isinstance(r.get("report"), dict) else {}
        r["has_report"] = bool(rep)
        r["report"] = {k: rep.get(k) for k in ("status", "analysis_mode", "probable_root_cause")} if rep else None
        r.pop("trace", None)
    return rows


@v1.get("/incidents/{incident_id}/report", tags=["incidents"])
def download_report(incident_id: str, request: Request, format: str = Query("json", pattern="^(json|text)$")):
    inc = S(request).db.get_incident(incident_id)
    if not inc or not isinstance(inc.get("report"), dict):
        raise HTTPException(404, "report not available")
    if format == "text":
        return PlainTextResponse(render_text_report(inc["report"]))
    return inc["report"]


@v1.post("/incidents/{incident_id}/feedback", tags=["incidents"])
def feedback(incident_id: str, fb: FeedbackRequest, request: Request):
    st = S(request)
    inc = st.db.get_incident(incident_id)
    if not inc:
        raise HTTPException(404, "incident not found")
    if fb.resolved and not (fb.confirmed_root_cause or "").strip():
        raise HTTPException(422, "confirmed_root_cause is required to mark an incident resolved")
    st.db.update_incident(incident_id, resolved=int(fb.resolved), confirmed_root_cause=fb.confirmed_root_cause, resolution_notes=fb.resolution_notes,
                          rating=fb.rating, reviewer=fb.reviewer)
    promoted = False
    if fb.resolved and st.rag:  # only human-reviewed incidents become reusable knowledge
        st.rag.index_resolved_incident(incident_id, inc.get("title") or incident_id, fb.confirmed_root_cause or "", fb.resolution_notes or "", inc.get("category") or "")
        st.db.update_incident(incident_id, promoted=1)
        promoted = True
    return {"incident_id": incident_id, "resolved": fb.resolved, "promoted_to_knowledge_base": promoted}


@v1.post("/incidents/{incident_id}/approve", tags=["incidents"])
def approve(incident_id: str, a: ApproveRequest, request: Request):
    """Records a human decision on a recommended step. Nothing is executed - steps are advisory text."""
    st = S(request)
    inc = st.db.get_incident(incident_id)
    if not inc or not isinstance(inc.get("report"), dict):
        raise HTTPException(404, "incident or report not found")
    steps = {s["step_id"]: s for s in inc["report"].get("recommended_steps", [])}
    if a.step_id not in steps:
        raise HTTPException(404, "unknown step_id")
    steps[a.step_id]["human_decision"] = {"decision": a.decision, "approver": a.approver, "comment": a.comment}
    rep = inc["report"]
    st.db.update_incident(incident_id, report=rep)
    return {"step_id": a.step_id, "decision": a.decision, "executed": False, "note": "Decision recorded only; this system never executes remediation."}


def _rag(st: AppState):
    if not st.rag:
        raise HTTPException(503, f"knowledge base unavailable: {st.rag_error}")
    return st.rag


@v1.post("/knowledge/upload", tags=["knowledge"])
async def kb_upload(request: Request, file: UploadFile = File(...)):
    st = S(request)
    rag = _rag(st)
    data = await read_limited(file, st.settings.max_upload_mb)
    try:
        return rag.ingest(safe_filename(file.filename or "doc"), data)
    except DocumentError as exc:
        raise HTTPException(422, str(exc))


@v1.post("/knowledge/search", tags=["knowledge"])
def kb_search(req: SearchRequest, request: Request):
    hits = _rag(S(request)).search(req.query, req.top_k, req.mode)
    weak = not hits or max(h.get("keyword_overlap") or 0 for h in hits) < 0.2
    return {"query": req.query, "mode": req.mode, "count": len(hits), "results": hits, "insufficient_evidence": weak,
            "note": "Insufficient evidence: no document shares enough terms with the query." if weak else None}


@v1.post("/knowledge/reindex", tags=["knowledge"])
def kb_reindex(request: Request):
    """Rebuild the vector collection from the stored originals (also runs automatically when the embedding model changes)."""
    return _rag(S(request)).reindex()


@v1.get("/knowledge/documents", tags=["knowledge"])
def kb_docs(request: Request):
    st = S(request)
    return {"documents": st.db.list_documents(), "stats": st.rag.stats() if st.rag else None}


@v1.delete("/knowledge/documents/{document_id}", tags=["knowledge"])
def kb_delete(document_id: str, request: Request):
    if not _rag(S(request)).delete(document_id):
        raise HTTPException(404, "document not found")
    return {"deleted": document_id}


@v1.get("/metrics", tags=["metrics"])
def metrics(request: Request):
    st = S(request)
    stats = st.db.log_stats()
    errs = []
    try:
        from backend.tools.log_tools import LogTools
        errs = LogTools(st.db, None).count_error_frequency("template", None, 8)
    except Exception:
        pass
    inc = st.db.list_incidents(limit=8)
    return {"total_logs": stats["total"], "avg_latency_ms": stats["avg_latency_ms"], "llm_calls_logged": stats["llm_calls"],
            "by_category": st.db.group_count("category"), "by_severity": st.db.group_count("severity"), "by_method": st.db.group_count("method"),
            "top_error_templates": errs, "investigations": st.db.count("incidents"),
            "recent_investigations": [{k: i.get(k) for k in ("incident_id", "title", "status", "severity", "created_at", "resolved")} for i in inc],
            "classifier": st.ml.describe(), "llm": st.llm.status()}


@v1.get("/evaluation/results", tags=["evaluation"])
def evaluation(request: Request):
    """Measured results written by training/train.py, training/evaluate.py and evaluation/benchmark.py (nothing is computed here)."""
    st = S(request)
    d, root = st.settings.reports_path, st.settings.models_path
    def load(p: Path):
        return json.loads(p.read_text()) if p.exists() else None
    out: Dict[str, Any] = {"classification_experiments": load(d / "evaluation_results.json"), "rag_agent_benchmark": load(d / "agent_evaluation.json"),
                           "dataset": load(st.settings.resolve(st.settings.data_dir) / "processed" / "dataset_report.json"),
                           "training_runs": {p.parent.name: load(p) for p in sorted(root.glob("*/training_report.json")) if not p.parent.name.startswith("provisional")},
                           "active_classifier": st.ml.describe()}
    for key, fname in (("dbscan", "dbscan_exploration.json"),):
        out[key] = load(d / fname)
    if not out["classification_experiments"]:
        out["note"] = "No evaluation results yet. Run: python -m training.evaluate"
    return out


@v1.get("/settings", tags=["settings"])
def settings(request: Request):
    st = S(request)
    s = st.settings
    return {"app_mode": s.app_mode, "llm": st.llm.status(), "groq_api_key": s.masked_key(), "retrieval": {"top_k": s.retrieval_top_k, "chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap,
            "rrf_k": s.rrf_k, "reranker": s.reranker_model or None}, "thresholds": {"ml_confidence_threshold_override": s.ml_confidence_threshold, "effective": st.hybrid.threshold},
            "embeddings": st.rag.embedder.describe() if st.rag else None, "classifier_selection": {"run": s.classifier_run, "model": s.classifier_model},
            "classifier": st.ml.describe(), "knowledge_base": st.rag.stats() if st.rag else {"error": st.rag_error},
            "limits": {"max_upload_mb": s.max_upload_mb, "max_batch_size": s.max_batch_size, "rate_limit_per_minute": s.rate_limit_per_minute},
            "agent": {"max_iterations": s.agent_max_iterations, "timeout_s": s.agent_timeout_s}}


@v1.post("/settings/llm-check", tags=["settings"])
def llm_check(request: Request):
    st = S(request)
    if not st.llm.enabled:
        return {"connected": False, "reason": st.llm.status()["reason_disabled"]}
    try:
        models = st.llm.list_models()
        return {"connected": True, "configured_model": st.settings.groq_model, "model_listed_by_provider": st.settings.groq_model in models, "available_models": models[:60]}
    except Exception as exc:
        return {"connected": False, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
