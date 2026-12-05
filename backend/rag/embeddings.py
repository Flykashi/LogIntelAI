"""Embedding backends.

``SentenceTransformerEmbedder`` produces genuine transformer embeddings (default all-MiniLM-L6-v2).
``HashingEmbedder`` is a lexical n-gram fallback used only by the RAG layer so the API still starts without the
transformer. It is never reported as a transformer: every embedder exposes ``kind`` ("transformer" | "lexical").
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Dict, Optional, Sequence

import joblib
import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.logging import get_logger

log = get_logger("embeddings")
_lock = threading.Lock()
_instances: Dict[tuple, "Embedder"] = {}
_failures: Dict[tuple, str] = {}


class Embedder:
    name: str = "base"
    kind: str = "lexical"
    dim: int = 0

    @property
    def is_transformer(self) -> bool:
        return self.kind == "transformer"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "kind": self.kind, "dim": self.dim}


class HashingEmbedder(Embedder):
    name = "lexical-hashing-ngram-v1"
    kind = "lexical"

    def __init__(self, word_dim: int = 384, char_dim: int = 640):
        from sklearn.feature_extraction.text import HashingVectorizer

        self._w = HashingVectorizer(n_features=word_dim, analyzer="word", ngram_range=(1, 2), alternate_sign=False,
                                    norm="l2", token_pattern=r"(?u)\b\w+\b")
        self._c = HashingVectorizer(n_features=char_dim, analyzer="char_wb", ngram_range=(3, 5), alternate_sign=False, norm="l2")
        self.dim = word_dim + char_dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        m = np.hstack([self._w.transform(texts).toarray(), self._c.transform(texts).toarray()]).astype(np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return m / n


class SentenceTransformerEmbedder(Embedder):
    kind = "transformer"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = f"sentence-transformers/{model_name}"
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.asarray(self.model.encode(list(texts), batch_size=64, show_progress_bar=False, normalize_embeddings=True), dtype=np.float32)


def load_transformer(settings: Optional[Settings] = None) -> Optional[Embedder]:
    """Genuine transformer embedder, or None (failure is remembered so downloads are not retried per call)."""
    s = settings or get_settings()
    key = ("transformer", s.embedding_model)
    with _lock:
        if key in _instances:
            return _instances[key]
        if key in _failures:
            return None
        try:
            _instances[key] = SentenceTransformerEmbedder(s.embedding_model)
            log.info("Loaded %s (dim=%s)", _instances[key].name, _instances[key].dim)
            return _instances[key]
        except Exception as exc:
            _failures[key] = f"{type(exc).__name__}: {str(exc)[:160]}"
            log.warning("Transformer embeddings unavailable: %s", _failures[key])
            return None


def transformer_error(settings: Optional[Settings] = None) -> Optional[str]:
    s = settings or get_settings()
    return _failures.get(("transformer", s.embedding_model))


def get_embedder(settings: Optional[Settings] = None) -> Embedder:
    """Embedder for retrieval: transformer when available (backend auto/sentence-transformers), else lexical fallback."""
    s = settings or get_settings()
    backend = (s.embedding_backend or "auto").lower()
    if backend in ("auto", "sentence-transformers"):
        emb = load_transformer(s)
        if emb is not None:
            return emb
        if backend == "sentence-transformers":
            raise RuntimeError(f"sentence-transformers backend requested but unavailable: {transformer_error(s)}")
    with _lock:
        return _instances.setdefault(("lexical", ""), HashingEmbedder())


class EmbeddingCache:
    """Disk cache of text -> embedding, keyed by the embedder name, so repeated training runs do not re-encode."""

    def __init__(self, embedder: Embedder, directory: Path):
        self.embedder = embedder
        safe = "".join(c if c.isalnum() else "_" for c in embedder.name)
        self.path = Path(directory) / f"{safe}.joblib"
        self.store: Dict[str, np.ndarray] = joblib.load(self.path) if self.path.exists() else {}

    @staticmethod
    def _key(t: str) -> str:
        return hashlib.sha1(t.encode("utf-8")).hexdigest()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.store]
        if missing:
            uniq = {keys[i]: texts[i] for i in missing}
            vecs = self.embedder.encode(list(uniq.values()))
            self.store.update(dict(zip(uniq.keys(), vecs)))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.store, self.path)
        return np.vstack([self.store[k] for k in keys]) if keys else np.zeros((0, self.embedder.dim), dtype=np.float32)
