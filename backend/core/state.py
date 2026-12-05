"""Process-wide application state (models loaded once in the FastAPI lifespan)."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

from backend.classifiers.hybrid_classifier import HybridClassifier
from backend.classifiers.llm_classifier import LLMLogClassifier
from backend.classifiers.regex_classifier import RegexClassifier
from backend.classifiers.transformer_classifier import TransformerLogClassifier
from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.database.db import Database
from backend.rag.embeddings import get_embedder
from backend.rag.pipeline import RagPipeline
from backend.services.llm_client import LLMClient

log = get_logger("state")


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


@dataclass
class AppState:
    settings: Settings
    db: Database
    llm: LLMClient
    regex: RegexClassifier
    ml: TransformerLogClassifier
    hybrid: HybridClassifier
    rag: Optional[RagPipeline] = None
    rag_error: Optional[str] = None
    started: float = field(default_factory=time.time)
    limiter: Optional[RateLimiter] = None


def build_state(settings: Settings, llm: Optional[LLMClient] = None) -> AppState:
    settings.models_path.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_path)
    llm = llm or LLMClient(settings)
    ml = TransformerLogClassifier(settings)
    ml.load_selected(settings)
    if not ml.available:
        log.warning("ML tier unavailable: %s", ml.load_error)
    regex = RegexClassifier()
    hybrid = HybridClassifier(regex, ml, LLMLogClassifier(llm), settings.ml_confidence_threshold, settings.legacy_sources)
    st = AppState(settings, db, llm, regex, ml, hybrid, limiter=RateLimiter(settings.rate_limit_per_minute))
    try:
        st.rag = RagPipeline(settings, db, get_embedder(settings))
        if st.db.count("documents") == 0 and settings.kb_path.exists():
            st.rag.ingest_directory(settings.kb_path)  # first start: index bundled sample knowledge base
    except Exception as exc:  # graceful degradation: classification keeps working
        st.rag_error = f"{type(exc).__name__}: {exc}"
        log.error("RAG unavailable: %s", st.rag_error)
    return st
