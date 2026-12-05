"""Hybrid retrieval: dense (Chroma) + BM25, fused with Reciprocal Rank Fusion; optional cross-encoder rerank."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.rag.vector_store import VectorStore

log = get_logger("retriever")
_TOK = re.compile(r"[A-Za-z0-9_]+")
STOP = set("a an the of to in on at for and or is are was were be by with from as it this that has have had not no do does did into out up".split())


def tokenize(t: str) -> List[str]:
    return [w for w in (x.lower() for x in _TOK.findall(t or "")) if w not in STOP and len(w) > 1]


def keyword_overlap(query: str, text: str) -> float:
    q = set(tokenize(query))
    if not q:
        return 0.0
    return len(q & set(tokenize(text))) / len(q)


class HybridRetriever:
    def __init__(self, store: VectorStore, settings: Settings):
        self.store, self.s = store, settings
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ver = -1
        self._rows: Dict[str, Any] = {"ids": [], "documents": [], "metadatas": []}
        self._reranker = None
        if settings.reranker_model:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(settings.reranker_model)
            except Exception as exc:
                log.warning("reranker unavailable: %s", str(exc)[:100])

    def _ensure_bm25(self) -> None:
        if self._bm25_ver == self.store.version and self._bm25 is not None:
            return
        self._rows = self.store.all()
        docs = [tokenize(d) for d in self._rows["documents"]]
        self._bm25 = BM25Okapi(docs) if docs else None
        self._bm25_ver = self.store.version

    def _bm25_hits(self, query: str, k: int) -> List[Dict[str, Any]]:
        self._ensure_bm25()
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{"chunk_id": self._rows["ids"][i], "text": self._rows["documents"][i], "metadata": self._rows["metadatas"][i],
                 "bm25_score": float(scores[i])} for i in order if scores[i] > 0]

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid", doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        pool = max(top_k * 4, 12)
        dense = self.store.query(query, pool) if mode in ("hybrid", "semantic") else []
        sparse = self._bm25_hits(query, pool) if mode in ("hybrid", "bm25") else []
        fused: Dict[str, Dict[str, Any]] = {}
        k = self.s.rrf_k
        for rank, h in enumerate(dense):
            e = fused.setdefault(h["chunk_id"], {**h, "rrf_score": 0.0})
            e["rrf_score"] += 1.0 / (k + rank + 1)
            e["dense_similarity"] = h["dense_similarity"]
        for rank, h in enumerate(sparse):
            e = fused.setdefault(h["chunk_id"], {**h, "rrf_score": 0.0})
            e["rrf_score"] += 1.0 / (k + rank + 1)
            e["bm25_score"] = h["bm25_score"]
        hits = sorted(fused.values(), key=lambda x: -x["rrf_score"])
        if doc_type:
            hits = [h for h in hits if h["metadata"].get("doc_type") == doc_type]
        hits = hits[: max(top_k * 2, top_k)] if self._reranker else hits[:top_k]
        if self._reranker and hits:
            sc = self._reranker.predict([(query, h["text"]) for h in hits])
            for h, s in zip(hits, sc):
                h["rerank_score"] = float(s)
            hits = sorted(hits, key=lambda x: -x["rerank_score"])[:top_k]
        for h in hits:
            h["keyword_overlap"] = round(keyword_overlap(query, h["text"]), 3)
            h.setdefault("dense_similarity", None)
            h.setdefault("bm25_score", None)
        return hits
