"""Tier 2: text -> features -> scikit-learn classifier with class probabilities (loaded once, batch inference).

A bundle (``models/<run>/<name>.joblib``) is one of tfidf_lr, tfidf_svm or minilm_lr. The minilm bundle only loads when
the genuine all-MiniLM-L6-v2 embedder named in the bundle is available; lexical fallback vectors are never substituted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.rag.embeddings import EmbeddingCache, load_transformer, transformer_error
from backend.services.text import normalize_for_model

log = get_logger("ml")


@dataclass
class MLPrediction:
    label: str
    confidence: float
    probs: Dict[str, float]


class TransformerLogClassifier:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings
        self.bundle: Optional[Dict[str, Any]] = None
        self.load_error: Optional[str] = None
        self.path: Optional[Path] = None
        self._embedder = None
        self._cache: Optional[EmbeddingCache] = None

    def load(self, path: str | Path) -> bool:
        self.path, self.bundle, self._embedder, self._cache = Path(path), None, None, None
        try:
            bundle = joblib.load(self.path)
            if bundle["kind"] == "minilm_lr":
                emb = load_transformer(self.settings)
                if emb is None or emb.name != bundle["embedder_name"]:
                    raise RuntimeError(f"model needs {bundle['embedder_name']} but it is unavailable ({transformer_error(self.settings)})")
                self._embedder = emb
            self.bundle, self.load_error = bundle, None
            log.info("Loaded classifier %s", self.version)
            return True
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("Could not load %s: %s", path, self.load_error)
            return False

    def load_selected(self, settings: Settings) -> bool:
        """Resolve CLASSIFIER_RUN / CLASSIFIER_MODEL; 'auto' picks the best validated model that can actually run."""
        self.settings = settings
        root = settings.models_path
        run = settings.classifier_run
        if run == "auto":
            run = next((r for r in ("combined", "synthetic") if (root / r / "training_report.json").exists()), "")
        run_dir = root / run
        if not run or not run_dir.exists():
            self.load_error = f"no trained model run found under {root}; run: python -m training.train --dataset data/processed/synthetic_logs.csv"
            return False
        choice = settings.classifier_model
        if choice != "auto":
            return self.load(run_dir / f"{choice}.joblib")
        report = json.loads((run_dir / "training_report.json").read_text())
        for name in report.get("ranking_by_validation_macro_f1", []):
            if (run_dir / f"{name}.joblib").exists() and self.load(run_dir / f"{name}.joblib"):
                return True
        return False

    @property
    def available(self) -> bool:
        return self.bundle is not None

    @property
    def version(self) -> Optional[str]:
        return self.bundle.get("version") if self.bundle else None

    @property
    def kind(self) -> Optional[str]:
        return self.bundle.get("kind") if self.bundle else None

    @property
    def classes(self) -> List[str]:
        return list(self.bundle["classes"]) if self.bundle else []

    @property
    def recommended_threshold(self) -> Optional[float]:
        return self.bundle.get("recommended_threshold") if self.bundle else None

    def describe(self) -> Dict[str, Any]:
        if not self.bundle:
            return {"available": False, "error": self.load_error}
        b = self.bundle
        return {"available": True, "model": b["kind"], "version": b["version"], "run": self.path.parent.name if self.path else None,
                "embedding_backend": b.get("embedder_name") or "tfidf (no embeddings)", "embedding_kind": b.get("embedding_kind", "none"),
                "calibrated": b.get("calibrated"), "recommended_threshold": b.get("recommended_threshold"), "trained_at": b.get("trained_at"),
                "dataset_sha256": b.get("dataset_sha256"), "classes": b["classes"], "training_rows": b.get("training_rows")}

    def _proba(self, texts: List[str]) -> np.ndarray:
        assert self.bundle is not None
        if self.bundle["kind"] == "minilm_lr":
            if self._cache is None and self.settings is not None:
                self._cache = EmbeddingCache(self._embedder, self.settings.embedding_cache_path)
            enc = self._cache or self._embedder
            return self.bundle["pipeline"].predict_proba(enc.encode(texts))
        return self.bundle["pipeline"].predict_proba(texts)

    def predict(self, messages: Sequence[str]) -> List[MLPrediction]:
        if not self.available:
            raise RuntimeError(f"classifier not loaded: {self.load_error}")
        if not len(messages):
            return []
        P = self._proba([normalize_for_model(m) for m in messages])
        classes = self.classes
        out = []
        for row in P:
            i = int(np.argmax(row))
            out.append(MLPrediction(str(classes[i]), float(row[i]), {str(c): float(p) for c, p in zip(classes, row)}))
        return out
