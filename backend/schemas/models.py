"""Pydantic v2 request/response schemas."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from backend.classifiers.taxonomy import CATEGORIES

Strategy = Literal["enhanced", "reference"]


class LogIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)
    source: str = Field("unknown", max_length=100)
    service: Optional[str] = Field(None, max_length=100)
    timestamp: Optional[str] = None
    trace_id: Optional[str] = Field(None, max_length=100)
    level: Optional[str] = Field(None, max_length=20)
    error_code: Optional[str] = Field(None, max_length=50)

    @field_validator("message")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be blank")
        return v


class ClassificationResult(BaseModel):
    log_id: Optional[int] = None
    message: str
    source: Optional[str] = None
    service: Optional[str] = None
    timestamp: Optional[str] = None
    category: str
    method: Literal["regex", "ml", "llm", "abstain"]
    confidence: Optional[float] = None
    confidence_type: Optional[Literal["rule", "calibrated_probability", "uncalibrated_probability"]] = None
    severity: str
    explanation: Optional[str] = None
    suggested_action: Optional[str] = None
    status: Literal["classified", "abstained", "llm_unavailable", "llm_error"] = "classified"
    latency_ms: float = 0.0
    model_used: Optional[str] = None
    model_version: Optional[str] = None
    ml_suggestion: Optional[str] = None
    routing_strategy: str = "enhanced"
    injection_flag: bool = False

    @field_validator("category")
    @classmethod
    def _cat(cls, v: str) -> str:
        if v not in CATEGORIES:
            raise ValueError(f"unsupported category {v}")
        return v


class ClassifyRequest(BaseModel):
    log: LogIn
    strategy: Strategy = "enhanced"
    persist: bool = False


class BatchRequest(BaseModel):
    logs: List[LogIn] = Field(..., min_length=1)
    strategy: Strategy = "enhanced"
    persist: bool = True


class BatchResponse(BaseModel):
    batch_id: Optional[str] = None
    count: int
    results: List[ClassificationResult]
    summary: Dict[str, Any]
    ingestion: Optional[Dict[str, Any]] = None


class InvestigateRequest(BaseModel):
    log_ids: List[int] = Field(default_factory=list, max_length=50)
    logs: List[LogIn] = Field(default_factory=list, max_length=50)  # alternative: raw logs (classified + stored first)
    title: Optional[str] = Field(None, max_length=200)
    wait: bool = True


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"


class FeedbackRequest(BaseModel):
    resolved: bool = False
    confirmed_root_cause: Optional[str] = Field(None, max_length=2000)
    resolution_notes: Optional[str] = Field(None, max_length=4000)
    rating: Optional[int] = Field(None, ge=1, le=5)
    reviewer: Optional[str] = Field(None, max_length=100)


class ApproveRequest(BaseModel):
    step_id: str
    decision: Literal["approve", "reject"]
    approver: Optional[str] = Field(None, max_length=100)
    comment: Optional[str] = Field(None, max_length=1000)
