"""Render an investigation report as plain text."""
from __future__ import annotations

from typing import Any, Dict, List


def render_text_report(r: Dict[str, Any]) -> str:
    L: List[str] = []
    a = L.append
    a(f"INVESTIGATION REPORT  {r.get('incident_id')}")
    a("=" * 70)
    a(f"Title:      {r.get('incident_title')}")
    a(f"Category:   {r.get('error_category')}    Severity: {r.get('severity')}    Status: {r.get('status')}")
    a(f"Analysis:   {r.get('analysis_mode')}")
    if r.get("llm_note"):
        a(f"Note:       {r['llm_note']}")
    a("\nOBSERVED FACTS")
    L += [f"  - {x}" for x in r.get("observed_facts", [])]
    a("\nPROBABLE ROOT CAUSE (hypothesis, not verified)")
    rc = r.get("probable_root_cause")
    a(f"  {rc['title']}  [{rc['confidence_label']}, heuristic score {rc['evidence_score']}]" if rc else "  INCONCLUSIVE - insufficient evidence")
    a("\nSUPPORTING LOG EVIDENCE")
    L += [f"  [log {e['log_id']}] {e['message']}" for e in r.get("supporting_evidence", [])]
    a("\nKNOWLEDGE BASE SOURCES")
    L += [f"  - {s.get('document')} / {s.get('section')} ({s.get('chunk_id')})" for s in r.get("knowledge_sources", [])]
    a("\nRECOMMENDED STEPS (advisory only)")
    for s in r.get("recommended_steps", []):
        flag = "  [needs human approval]" if s.get("requires_human_approval") else ""
        a(f"  {s['step_id']} ({s['phase']}) {s['text']}{flag}   <{(s.get('citation') or {}).get('document')}>")
    a("\nALTERNATIVE EXPLANATIONS")
    L += [f"  - {h['title']} ({h['label']}, {h['evidence_score']})" for h in r.get("alternative_explanations", [])]
    a("\nMISSING INFORMATION")
    L += [f"  - {m}" for m in r.get("missing_information", [])]
    v = r.get("verification") or {}
    a(f"\nVERIFICATION: {v.get('status')}")
    L += [f"  [{'x' if c['passed'] else ' '}] {c['check']}" for c in v.get("checks", [])]
    a("\nNOTES")
    L += [f"  - {n}" for n in r.get("notes", [])]
    return "\n".join(L)
