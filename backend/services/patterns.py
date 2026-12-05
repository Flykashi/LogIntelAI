"""DBSCAN-based exploratory pattern discovery over (masked) log messages."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.cluster import DBSCAN

from backend.rag.embeddings import get_embedder
from backend.services.text import template_of


def discover_patterns(messages: Sequence[str], eps: float = 0.35, min_samples: int = 3, max_items: int = 3000) -> Dict[str, Any]:
    msgs = list(messages)[:max_items]
    if len(msgs) < min_samples:
        return {"n_messages": len(msgs), "n_clusters": 0, "noise": len(msgs), "clusters": [], "note": "not enough messages"}
    emb = get_embedder()
    X = emb.encode([template_of(m) for m in msgs])
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(X)
    clusters: List[Dict[str, Any]] = []
    for lab in sorted(set(labels) - {-1}):
        idx = np.where(labels == lab)[0]
        tmpl: Dict[str, int] = {}
        for i in idx:
            t = template_of(msgs[i])
            tmpl[t] = tmpl.get(t, 0) + 1
        clusters.append({"cluster": int(lab), "size": int(len(idx)), "representative_template": max(tmpl, key=tmpl.get),
                         "examples": [msgs[i] for i in idx[:3]]})
    clusters.sort(key=lambda c: -c["size"])
    return {"n_messages": len(msgs), "n_clusters": len(clusters), "noise": int((labels == -1).sum()), "clusters": clusters[:25],
            "embedder": emb.name, "embedder_kind": emb.kind, "eps": eps, "min_samples": min_samples,
            "note": "Unsupervised exploration: cluster ids are NOT verified semantic categories and must not be used as labels."}
