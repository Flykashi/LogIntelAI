"""RAG pipeline: ingest, de-duplicate, delete, hybrid search with citations, incident memory and safe reindexing.

The vector collection is bound to one embedding model. If the configured embedder changes, the new (empty) collection is
rebuilt from the stored original documents and the old collection is dropped, so vectors from different models never mix.
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.core.security import safe_filename
from backend.database.db import Database
from backend.rag.document_loader import DocumentError, chunk_sections, parse_document, sha256
from backend.rag.embeddings import Embedder
from backend.rag.retriever import HybridRetriever
from backend.rag.vector_store import VectorStore

log = get_logger("rag")


class RagPipeline:
    def __init__(self, settings: Settings, db: Database, embedder: Embedder):
        self.s, self.db, self.embedder = settings, db, embedder
        self.store = VectorStore(settings.chroma_dir, embedder)
        self.retriever = HybridRetriever(self.store, settings)
        self.index_status: Dict[str, Any] = {"reindexed": False, "stale_collections_removed": []}
        self.sync_index()

    def _expected_chunks(self) -> int:
        return sum(int(d.get("chunks") or 0) for d in self.db.list_documents()) + len(self.db.promoted_incidents())

    def sync_index(self) -> None:
        """Rebuild the collection from stored originals when it does not match the registry (e.g. embedder changed)."""
        if self.store.count() != self._expected_chunks():
            self.reindex()
        stale = self.store.stale_collections()
        if stale:
            self.store.drop_collections(stale)
            self.index_status["stale_collections_removed"] = stale
            log.info("dropped collections built with other embedders: %s", stale)

    def _chunks(self, filename: str, data: bytes):
        secs, pages, kind = parse_document(filename, data)
        chunks = chunk_sections(secs, self.s.chunk_size, self.s.chunk_overlap, title=Path(filename).stem)
        if not chunks:
            raise DocumentError("no indexable text after chunking")
        return chunks, pages, kind

    def _index(self, did: str, filename: str, chunks: List[Dict[str, Any]], doc_type: str = "document") -> None:
        self.store.add([f"{did}:{i}" for i in range(len(chunks))], [c["text"] for c in chunks],
                       [{"document_id": did, "filename": filename, "page": c["page"], "section": c["section"], "chunk_index": i, "doc_type": doc_type}
                        for i, c in enumerate(chunks)])

    def reindex(self) -> Dict[str, Any]:
        self.store.clear()
        n_docs = n_chunks = 0
        for d in self.db.list_documents():
            path = Path(d.get("stored_path") or "")
            if not path.exists():
                log.warning("cannot reindex %s: stored file missing", d["filename"])
                continue
            chunks, _, _ = self._chunks(d["filename"], path.read_bytes())
            self._index(d["document_id"], d["filename"], chunks)
            n_docs, n_chunks = n_docs + 1, n_chunks + len(chunks)
        for inc in self.db.promoted_incidents():
            self.index_resolved_incident(inc["incident_id"], inc.get("title") or inc["incident_id"], inc["confirmed_root_cause"], inc.get("resolution_notes") or "",
                                         inc.get("category") or "", _db_only=False)
        self.index_status.update(reindexed=True, documents=n_docs, chunks=self.store.count(), embedder=self.embedder.name)
        log.info("reindexed %d documents (%d chunks) with %s", n_docs, self.store.count(), self.embedder.name)
        return dict(self.index_status)

    def ingest(self, filename: str, data: bytes, doc_type: str = "document") -> Dict[str, Any]:
        filename = safe_filename(filename)
        digest = sha256(data)
        dup = self.db.find_document_by_hash(digest)
        if dup:
            return {**dup, "status": "duplicate", "message": f"Identical content already indexed as {dup['filename']}"}
        chunks, pages, kind = self._chunks(filename, data)
        did = "DOC-" + uuid.uuid4().hex[:10]
        folder = self.s.kb_store_path / did
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(data)
        self._index(did, filename, chunks, doc_type)
        rec = {"document_id": did, "filename": filename, "sha256": digest, "kind": kind, "size_bytes": len(data), "chunks": len(chunks), "pages": pages,
               "status": "indexed", "stored_path": str(folder / filename)}
        self.db.add_document(rec)
        return rec

    def ingest_directory(self, folder: Path) -> List[Dict[str, Any]]:
        out = []
        for p in sorted(Path(folder).glob("*")):
            if p.suffix.lower() in (".md", ".txt", ".pdf"):
                try:
                    out.append(self.ingest(p.name, p.read_bytes()))
                except DocumentError as exc:
                    out.append({"filename": p.name, "status": "error", "message": str(exc)})
        return out

    def delete(self, document_id: str) -> bool:
        ok = self.db.delete_document(document_id)
        self.store.delete_document(document_id)
        shutil.rmtree(self.s.kb_store_path / document_id, ignore_errors=True)
        return ok

    def search(self, query: str, top_k: Optional[int] = None, mode: str = "hybrid", doc_type: Optional[str] = None) -> List[Dict[str, Any]]:
        hits = self.retriever.search(query, top_k or self.s.retrieval_top_k, mode, doc_type)
        for h in hits:
            m = h["metadata"]
            h["citation"] = {"chunk_id": h["chunk_id"], "document": m.get("filename"), "document_id": m.get("document_id"), "page": m.get("page"),
                             "section": m.get("section"), "chunk_index": m.get("chunk_index")}
        return hits

    def index_resolved_incident(self, incident_id: str, title: str, root_cause: str, notes: str, category: str, _db_only: bool = True) -> None:
        """Human-confirmed resolutions only (the caller enforces review)."""
        text = f"Resolved incident {incident_id}: {title}\nConfirmed root cause: {root_cause}\nResolution notes: {notes or 'n/a'}\nCategory: {category}"
        self.store.delete_document(f"incident:{incident_id}")
        self.store.add([f"incident:{incident_id}:0"], [text], [{"document_id": f"incident:{incident_id}", "filename": f"incident {incident_id}",
                                                              "section": "resolved incident", "chunk_index": 0, "doc_type": "resolved_incident"}])

    def stats(self) -> Dict[str, Any]:
        return {"chunks": self.store.count(), "documents": self.db.count("documents"), "embedder": self.embedder.name, "embedder_kind": self.embedder.kind,
                "genuine_transformer_embeddings": self.embedder.is_transformer, "collection": self.store.name, "index_status": self.index_status}
