"""Parse PDF / TXT / Markdown into sections and chunk them with metadata."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

ALLOWED_EXT = (".pdf", ".txt", ".md", ".markdown")


class DocumentError(ValueError):
    pass


@dataclass
class Section:
    text: str
    page: int | None = None
    heading: str | None = None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_document(filename: str, data: bytes) -> Tuple[List[Section], int | None, str]:
    name = (filename or "").lower()
    if not name.endswith(ALLOWED_EXT):
        raise DocumentError(f"Unsupported document type '{filename}'. Allowed: {', '.join(ALLOWED_EXT)}")
    if not data:
        raise DocumentError("empty file")
    if name.endswith(".pdf"):
        if not data.startswith(b"%PDF"):
            raise DocumentError("file does not look like a valid PDF")
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            secs = [Section(t, page=i + 1) for i, p in enumerate(reader.pages) if (t := (p.extract_text() or "").strip())]
        except Exception as exc:
            raise DocumentError(f"could not read PDF: {exc}") from exc
        if not secs:
            raise DocumentError("PDF contains no extractable text (scanned PDFs need OCR)")
        return secs, len(reader.pages), "pdf"
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise DocumentError("document has no text")
    if name.endswith((".md", ".markdown")):
        secs: List[Section] = []
        heading, buf = None, []
        for line in text.splitlines():
            m = re.match(r"^(#{1,3})\s+(.*)", line)
            if m:
                if "\n".join(buf).strip():
                    secs.append(Section("\n".join(buf).strip(), heading=heading))
                heading, buf = m.group(2).strip(), []
            else:
                buf.append(line)
        if "\n".join(buf).strip():
            secs.append(Section("\n".join(buf).strip(), heading=heading))
        return secs, None, "markdown"
    return [Section(text)], None, "text"


def chunk_sections(secs: List[Section], chunk_size: int, overlap: int, title: str = "") -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=min(overlap, chunk_size // 2),
                                              separators=["\n\n", "\n", ". ", " ", ""])
    out: List[Dict[str, Any]] = []
    for s in secs:
        for piece in splitter.split_text(s.text):
            piece = piece.strip()
            if len(piece) < 20:
                continue
            body = f"[{title} / {s.heading}] {piece}" if (title and s.heading) else piece
            out.append({"text": body, "page": s.page, "section": s.heading})
    return out
