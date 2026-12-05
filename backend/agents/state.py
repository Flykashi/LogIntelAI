"""Shared LangGraph state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    incident_id: str
    selected_log_ids: List[int]
    mode: str                       # "llm" | "deterministic"
    iteration: int                  # loops back from verification
    max_iterations: int
    started_at: float
    deadline_s: float
    investigation_round: int
    investigation: Dict[str, Any]
    related_ids: List[int]
    queries: List[str]
    retrieval_attempts: int
    evidence: List[Dict[str, Any]]
    history: List[Dict[str, Any]]
    retrieval_sufficient: bool
    hypotheses: List[Dict[str, Any]]
    recommendations: List[Dict[str, Any]]
    kb_recommendations: List[Dict[str, Any]]
    missing_information: List[str]
    verification: Dict[str, Any]
    llm_note: Optional[str]
    report: Dict[str, Any]
    status: str
    fatal: bool
    trace: Annotated[List[Dict[str, Any]], operator.add]
    errors: Annotated[List[str], operator.add]
