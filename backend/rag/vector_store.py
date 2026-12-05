"""Persistent ChromaDB store. Embeddings are computed by our Embedder and passed in explicitly, so Chroma never
downloads its own default model."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List

import chromadb

from backend.rag.embeddings import Embedder


class VectorStore:
    def __init__(self, persist_dir: str | Path, embedder: Embedder, collection: str = "knowledge"):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.embedder = embedder
        # collection name encodes the embedder so vectors from different models are never mixed
        safe = "".join(ch if ch.isalnum() else "_" for ch in embedder.name)[-40:]
        self.name = f"{collection}_{safe}"
        self.col = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine", "embedder": embedder.name, "embedder_kind": embedder.kind})
        if self.col.metadata.get("embedder") != embedder.name:  # name collision guard: never reuse vectors from another model
            self.client.delete_collection(self.name)
            self.col = self.client.create_collection(self.name, metadata={"hnsw:space": "cosine", "embedder": embedder.name, "embedder_kind": embedder.kind})
        self._lock = threading.Lock()
        self.version = 0

    def add(self, ids: List[str], texts: List[str], metadatas: List[Dict[str, Any]]) -> None:
        if not ids:
            return
        emb = self.embedder.encode(texts).tolist()
        clean = [{k: v for k, v in m.items() if v is not None} for m in metadatas]
        with self._lock:
            self.col.add(ids=ids, documents=texts, embeddings=emb, metadatas=clean)
            self.version += 1

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            self.col.delete(where={"document_id": document_id})
            self.version += 1

    def query(self, text: str, k: int) -> List[Dict[str, Any]]:
        n = self.col.count()
        if n == 0:
            return []
        with self._lock:
            r = self.col.query(query_embeddings=self.embedder.encode([text]).tolist(), n_results=min(k, n),
                               include=["documents", "metadatas", "distances"])
        return [{"chunk_id": i, "text": d, "metadata": m, "dense_similarity": 1.0 - float(dist)}
                for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]

    def all(self) -> Dict[str, Any]:
        with self._lock:
            return self.col.get(include=["documents", "metadatas"])

    def stale_collections(self) -> List[str]:
        return [c.name for c in self.client.list_collections() if c.name != self.name and c.name.startswith("knowledge_")]

    def drop_collections(self, names: List[str]) -> None:
        for n in names:
            self.client.delete_collection(n)

    def clear(self) -> None:
        with self._lock:
            self.client.delete_collection(self.name)
            self.col = self.client.create_collection(self.name, metadata={"hnsw:space": "cosine", "embedder": self.embedder.name, "embedder_kind": self.embedder.kind})
            self.version += 1

    def count(self) -> int:
        return self.col.count()
