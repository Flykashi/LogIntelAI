"""Agent 1 – Log Investigation Agent. Chooses read-only tools dynamically from the characteristics of the selected logs."""
from __future__ import annotations

from typing import Any, Dict, List

from backend.agents.topics import topics_for
from backend.classifiers.taxonomy import SEV_RANK
from backend.tools.log_tools import is_errorish


def investigate(state: Dict[str, Any], deps: Any) -> Dict[str, Any]:
    tools, db = deps.tools, deps.db
    ids: List[int] = state["selected_log_ids"]
    rnd = state.get("investigation_round", 0)
    sel = db.get_logs(ids)
    if not sel:
        raise ValueError("none of the selected log ids exist")
    max_sev = max(SEV_RANK.get(r.get("severity") or "INFO", 0) for r in sel)
    has_trace = any(r.get("trace_id") for r in sel)
    has_time = any(r.get("ts") for r in sel)
    has_service = any(r.get("service") for r in sel)
    window = 5 if rnd == 0 else 30
    plan: List[str] = []
    patterns = tools.run("analyze_log_patterns", log_ids=ids)
    plan.append("analyze_log_patterns: baseline view of selected logs")
    related: List[Dict[str, Any]] = []
    if max_sev == 0:
        return {"investigation": {"needs_investigation": False, "reason": "All selected logs are informational (severity INFO); nothing to investigate.",
                                  "patterns": patterns, "plan": plan}, "related_ids": ids, "investigation_round": rnd + 1,
                "_summary": "Selected logs are informational; investigation not required.", "_decision": "stop"}
    if has_trace or has_time or has_service:
        related = tools.run("find_related_errors", anchor_ids=ids, window_minutes=window)
        plan.append(f"find_related_errors(window={window}min): selected logs have {'trace ids, ' if has_trace else ''}{'timestamps, ' if has_time else ''}{'service names' if has_service else ''}")
    else:
        plan.append("skipped find_related_errors: no trace id, timestamp or service to correlate on")
    all_ids = sorted(set(ids) | {r["id"] for r in related})
    if rnd > 0:
        first = patterns.get("earliest_error")
        if first:
            extra = tools.run("search_logs", query=first["message"], limit=40)
            plan.append("search_logs: widened search using the earliest error message (verification asked for more context)")
            all_ids = sorted(set(all_ids) | {r["id"] for r in extra if is_errorish(r)})
        top_services = [s for s, _ in sorted(patterns["services"].items(), key=lambda x: -x[1]) if s != "unknown"][:2]
        for svc in top_services:
            rows = tools.run("get_logs_by_service", service=svc, limit=60)
            plan.append(f"get_logs_by_service({svc}): inspect surrounding service history")
            all_ids = sorted(set(all_ids) | {r["id"] for r in rows if is_errorish(r)})
    all_ids = all_ids[:400]
    full = tools.run("analyze_log_patterns", log_ids=all_ids)
    freq_t = tools.run("count_error_frequency", group_by="template", log_ids=all_ids)
    plan.append("count_error_frequency(template): detect repeated patterns")
    if len(full["services"]) > 1 or any(r != "unknown" for r in full["services"]):
        freq_s = tools.run("count_error_frequency", group_by="service", log_ids=all_ids)
        plan.append("count_error_frequency(service): find which service produced most errors")
    else:
        freq_s = []
    rows = db.get_logs(all_ids)
    blob_topics = {}
    for r in rows:
        for t in topics_for(r["message"]):
            blob_topics.setdefault(t, []).append(r["id"])
    ordered = sorted([r for r in rows if r.get("ts")], key=lambda r: (r["ts"], r["id"]))
    timeline = [{"id": r["id"], "ts": r["ts"], "service": r.get("service"), "category": r.get("category"), "severity": r.get("severity"),
                 "message": r["message"][:200]} for r in (ordered or rows)[:25]]
    needs_context = len(all_ids) < 2 and not (has_trace or has_time or has_service)
    inv = {"needs_investigation": True, "round": rnd, "plan": plan, "patterns": full, "frequency_by_template": freq_t, "frequency_by_service": freq_s,
           "topic_matches": {k: len(v) for k, v in blob_topics.items()}, "topic_log_ids": blob_topics, "timeline": timeline,
           "repeated": bool(full["repeated_templates"]), "multi_service": len([s for s in full["services"] if s != "unknown"]) > 1,
           "insufficient_context": needs_context, "related_count": len(all_ids) - len(ids)}
    summary = (f"Inspected {len(ids)} selected log(s); correlated {len(all_ids) - len(ids)} related error log(s) across "
               f"{len([s for s in full['services'] if s != 'unknown']) or 'unknown'} service(s). "
               f"{'Repeated patterns found. ' if inv['repeated'] else ''}{'Little context available (no trace/time/service). ' if needs_context else ''}")
    return {"investigation": inv, "related_ids": all_ids, "investigation_round": rnd + 1, "_summary": summary, "_decision": "continue to knowledge retrieval"}
