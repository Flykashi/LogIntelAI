"""LangGraph workflow: investigate -> retrieve (self-loop) -> resolve -> verify -> (loop back | finalize)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.agents.investigation_agent import investigate
from backend.agents.resolution_agent import finalize, resolve, verify
from backend.agents.retrieval_agent import retrieve
from backend.agents.state import AgentState
from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.database.db import Database
from backend.rag.pipeline import RagPipeline
from backend.services.llm_client import LLMClient
from backend.tools.log_tools import LogTools

log = get_logger("agents")
AGENT_NAMES = {"investigate": "Log Investigation Agent", "retrieve": "Knowledge Retrieval Agent", "resolve": "Resolution & Verification Agent",
               "verify": "Resolution & Verification Agent", "finalize": "Report Builder (deterministic)"}


@dataclass
class RunDeps:
    db: Database
    rag: Optional[RagPipeline]
    llm: LLMClient
    settings: Settings
    tools: LogTools


def _guard(name: str, fn: Callable, deps: RunDeps, recoverable: bool = False) -> Callable:
    def node(state: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        n0 = len(deps.tools.calls)
        step = len(state.get("trace", [])) + 1
        entry = {"step": step, "node": name, "agent": AGENT_NAMES[name], "uses_llm": bool(deps.llm.enabled and name in ("resolve", "retrieve"))}
        if time.monotonic() - state["started_at"] > state["deadline_s"] and name != "finalize":
            entry.update(status="timeout", summary="Investigation time budget exceeded; finishing with partial results.", latency_ms=0, tool_calls=[])
            return {"trace": [entry], "status": "timed_out", "fatal": True}
        try:
            out = fn(state, deps)
            summ, dec = out.pop("_summary", ""), out.pop("_decision", "")
            entry.update(status="ok", summary=summ, decision=dec)
        except Exception as exc:
            log.exception("agent node %s failed", name)
            entry.update(status="error", summary=f"{type(exc).__name__}: {str(exc)[:200]}", decision="recover" if recoverable else "abort")
            out = {"errors": [f"{name}: {type(exc).__name__}: {exc}"]}
            if recoverable:
                out.update(retrieval_sufficient=False, retrieval_attempts=max(2, state.get("retrieval_attempts", 0)), evidence=state.get("evidence", []))
            else:
                out.update(fatal=True, status="error")
        entry["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        entry["tool_calls"] = deps.tools.calls[n0:]
        out["trace"] = [entry]
        return out
    return node


def build_graph(deps: RunDeps):
    g = StateGraph(AgentState)
    g.add_node("investigate", _guard("investigate", investigate, deps))
    g.add_node("retrieve", _guard("retrieve", retrieve, deps, recoverable=True))
    g.add_node("resolve", _guard("resolve", resolve, deps))
    g.add_node("verify", _guard("verify", verify, deps))
    g.add_node("finalize", _guard("finalize", finalize, deps))
    g.add_edge(START, "investigate")

    def after_investigate(s: Dict[str, Any]) -> str:
        if s.get("fatal") or not s.get("investigation", {}).get("needs_investigation", True):
            return "finalize"
        return "retrieve"

    def after_retrieve(s: Dict[str, Any]) -> str:
        if s.get("fatal"):
            return "finalize"
        return "retrieve" if (not s.get("retrieval_sufficient") and s.get("retrieval_attempts", 0) < 2) else "resolve"

    def after_resolve(s: Dict[str, Any]) -> str:
        return "finalize" if s.get("fatal") else "verify"

    def after_verify(s: Dict[str, Any]) -> str:
        if s.get("fatal"):
            return "finalize"
        req = (s.get("verification") or {}).get("request", "none")
        return {"more_retrieval": "retrieve", "more_investigation": "investigate"}.get(req, "finalize")

    g.add_conditional_edges("investigate", after_investigate, {"retrieve": "retrieve", "finalize": "finalize"})
    g.add_conditional_edges("retrieve", after_retrieve, {"retrieve": "retrieve", "resolve": "resolve", "finalize": "finalize"})
    g.add_conditional_edges("resolve", after_resolve, {"verify": "verify", "finalize": "finalize"})
    g.add_conditional_edges("verify", after_verify, {"retrieve": "retrieve", "investigate": "investigate", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile(checkpointer=MemorySaver())


def run_investigation(db: Database, rag: Optional[RagPipeline], llm: LLMClient, settings: Settings, incident_id: str, log_ids: List[int]) -> Dict[str, Any]:
    deps = RunDeps(db, rag, llm, settings, LogTools(db, rag))
    graph = build_graph(deps)
    init = {"incident_id": incident_id, "selected_log_ids": log_ids, "mode": "llm" if llm.enabled else "deterministic", "iteration": 0,
            "max_iterations": settings.agent_max_iterations, "started_at": time.monotonic(), "deadline_s": settings.agent_timeout_s,
            "investigation_round": 0, "retrieval_attempts": 0, "evidence": [], "history": [], "queries": [], "trace": [], "errors": []}
    cfg = {"configurable": {"thread_id": incident_id}, "recursion_limit": 40}
    trace: List[Dict[str, Any]] = []
    final: Dict[str, Any] = {}
    try:
        for upd in graph.stream(init, cfg, stream_mode="updates"):
            for node, delta in upd.items():
                trace += delta.get("trace", [])
                if node == "finalize":
                    final = delta
                db.update_incident(incident_id, trace=trace, status="running")  # live progress + persisted state
    except Exception as exc:
        log.exception("graph failed")
        db.update_incident(incident_id, status="error", trace=trace, report={"incident_id": incident_id, "status": "error", "error": f"{type(exc).__name__}: {exc}", "trace": trace})
        return {"status": "error", "error": str(exc)}
    report = final.get("report") or {"incident_id": incident_id, "status": "error", "error": "no report produced"}
    report["trace"] = trace
    db.update_incident(incident_id, status=report["status"], report=report, trace=trace, title=report.get("incident_title"), severity=report.get("severity", "LOW"),
                       category=report.get("error_category"), analysis_mode=report.get("analysis_mode"))
    return report
