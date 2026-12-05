"""Hybrid router: regex -> ML -> LLM with an explicit abstention policy.

Policy: a log is answered by the first tier that is sure. If the ML confidence is below the threshold and the LLM is
unavailable, fails, or reports insufficient evidence, the result is category "Unknown" with method "abstain"; the ML
top guess is kept in ``ml_suggestion`` but is NOT presented as the prediction.
Strategies: "enhanced" (confidence-based) and "reference" (logs from legacy sources go straight to the LLM, as in the
reference tutorial; other logs use regex -> ML).
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence

from backend.classifiers.llm_classifier import LLMLogClassifier
from backend.classifiers.regex_classifier import RegexClassifier
from backend.classifiers.taxonomy import SEV_RANK, infer_severity
from backend.classifiers.transformer_classifier import TransformerLogClassifier
from backend.core.logging import get_logger
from backend.schemas.models import ClassificationResult, LogIn
from backend.services.llm_client import LLMError, LLMUnavailable

log = get_logger("hybrid")
DEFAULT_THRESHOLD = 0.60


class HybridClassifier:
    def __init__(self, regex: RegexClassifier, ml: TransformerLogClassifier, llm: Optional[LLMLogClassifier] = None,
                 threshold: Optional[float] = None, legacy_sources: Optional[set] = None, reference_threshold: float = 0.5):
        self.regex, self.ml, self.llm = regex, ml, llm
        self._threshold = threshold
        self.reference_threshold = reference_threshold
        self.legacy_sources = legacy_sources or {"LegacyCRM"}

    @property
    def threshold(self) -> float:
        if self._threshold is not None:
            return self._threshold
        return self.ml.recommended_threshold or DEFAULT_THRESHOLD

    def _ml_label(self) -> str:
        d = self.ml.describe()
        return f"{d['model']} v{d['version']} [{d['embedding_backend']}]"

    def _llm_label(self) -> str:
        return f"groq:{self.llm.client.s.groq_model}" if self.llm else "llm"

    def _finish(self, log_in: LogIn, category: str, method: str, conf: Optional[float], ctype: Optional[str], t0: float, strategy: str,
                status: str = "classified", model_used: Optional[str] = None, explanation: Optional[str] = None, action: Optional[str] = None,
                ml_suggestion: Optional[str] = None, flagged: bool = False, llm_sev: Optional[str] = None) -> ClassificationResult:
        sev = infer_severity(category, log_in.message, log_in.level)
        if llm_sev and category != "Unknown" and SEV_RANK[llm_sev] > SEV_RANK[sev]:
            sev = llm_sev
        return ClassificationResult(
            message=log_in.message, source=log_in.source, service=log_in.service, timestamp=log_in.timestamp, category=category, method=method,
            confidence=None if conf is None else round(float(conf), 4), confidence_type=ctype, severity=sev, explanation=explanation,
            suggested_action=action, status=status, latency_ms=round((time.perf_counter() - t0) * 1000, 3), model_used=model_used,
            model_version=self.ml.version if method == "ml" else None, ml_suggestion=ml_suggestion, routing_strategy=strategy, injection_flag=flagged)

    def _via_llm(self, log_in: LogIn, t0: float, strategy: str, ml_label: Optional[str]) -> ClassificationResult:
        if not (self.llm and self.llm.available):
            return self._finish(log_in, "Unknown", "abstain", None, None, t0, strategy, status="llm_unavailable", ml_suggestion=ml_label,
                                explanation="Confidence too low and the LLM tier is unavailable; abstained instead of guessing.")
        try:
            res, flagged = self.llm.classify(log_in.message)
        except (LLMUnavailable, LLMError) as exc:
            log.warning("LLM tier failed: %s", str(exc)[:160])
            return self._finish(log_in, "Unknown", "abstain", None, None, t0, strategy, status="llm_error", ml_suggestion=ml_label,
                                explanation=f"LLM tier failed ({type(exc).__name__}); abstained.")
        if res.status == "insufficient_evidence":
            return self._finish(log_in, "Unknown", "abstain", None, None, t0, strategy, status="abstained", model_used=self._llm_label(),
                                ml_suggestion=ml_label, explanation=res.explanation or "LLM reported insufficient evidence.", flagged=flagged)
        return self._finish(log_in, res.category, "llm", None, None, t0, strategy, model_used=self._llm_label(), explanation=res.explanation or None,
                            action=res.suggested_action or None, ml_suggestion=ml_label, flagged=flagged, llm_sev=res.severity)

    def classify_batch(self, logs: Sequence[LogIn], strategy: str = "enhanced") -> List[ClassificationResult]:
        """Per-log latency = own regex time + amortised share of the batched ML call (+ the LLM call when used)."""
        n = len(logs)
        results: List[Optional[ClassificationResult]] = [None] * n
        reg_ms = [0.0] * n
        need_ml: List[int] = []
        llm_direct: List[int] = []

        def started(extra_ms: float) -> float:
            return time.perf_counter() - extra_ms / 1000.0

        for i, lg in enumerate(logs):
            t0 = time.perf_counter()
            if strategy == "reference" and lg.source in self.legacy_sources:
                llm_direct.append(i)
                continue
            hit = self.regex.classify(lg.message)
            reg_ms[i] = (time.perf_counter() - t0) * 1000
            if hit:
                results[i] = self._finish(lg, hit[0], "regex", 1.0, "rule", started(reg_ms[i]), strategy, model_used=f"regex-rules:{hit[1]}",
                                          explanation=f"Matched rule '{hit[1]}'")
            else:
                need_ml.append(i)
        if need_ml and self.ml.available:
            t_ml = time.perf_counter()
            preds = self.ml.predict([logs[i].message for i in need_ml])
            share = (time.perf_counter() - t_ml) * 1000 / len(need_ml)
            thr = self.reference_threshold if strategy == "reference" else self.threshold
            ctype = "calibrated_probability" if self.ml.bundle.get("calibrated") else "uncalibrated_probability"
            label = self._ml_label()
            for i, p in zip(need_ml, preds):
                t0 = started(reg_ms[i] + share)
                if p.confidence >= thr:
                    results[i] = self._finish(logs[i], p.label, "ml", p.confidence, ctype, t0, strategy, model_used=label,
                                              explanation=f"{self.ml.kind} probability {p.confidence:.2f} >= threshold {thr:.2f}")
                else:
                    results[i] = self._via_llm(logs[i], t0, strategy, p.label)
        else:
            for i in need_ml:
                results[i] = self._via_llm(logs[i], started(reg_ms[i]), strategy, None)
        for i in llm_direct:
            results[i] = self._via_llm(logs[i], started(0.0), strategy, None)
        return [r for r in results if r is not None]

    def classify_one(self, log_in: LogIn, strategy: str = "enhanced") -> ClassificationResult:
        return self.classify_batch([log_in], strategy)[0]
