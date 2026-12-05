"""Secret redaction, prompt-injection hygiene and filename helpers."""
from __future__ import annotations

import re
from typing import Tuple

REDACTION_PATTERNS = [
    (re.compile(r"gsk_[A-Za-z0-9]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{10,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|authorization)\b(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"), r"\1\2[REDACTED]"),
    (re.compile(r"(?i)(postgres(?:ql)?|mysql|mongodb|redis|amqp)://[^:\s/]+:[^@\s]+@"), r"\1://[REDACTED_CREDENTIALS]@"),
    (re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.\-]+\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[REDACTED_NUMBER]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
]

INJECTION_HINTS = re.compile(
    r"(?i)(ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)|disregard .{0,30}instructions|"
    r"you are now|system prompt|reveal your (prompt|instructions)|act as (an? )?(admin|root)|"
    r"</?(system|assistant|instruction)s?>|\bBEGIN (SYSTEM|INSTRUCTIONS)\b|run (the )?(following )?(shell|command)|rm -rf)"
)


def redact_secrets(text: str) -> str:
    """Mask credentials / PII before text leaves the process (e.g. to an external LLM)."""
    if not text:
        return text
    out = text
    for pat, repl in REDACTION_PATTERNS:
        out = pat.sub(repl, out)
    return out


def detect_injection(text: str) -> bool:
    return bool(text and INJECTION_HINTS.search(text))


def sanitize_untrusted(text: str, max_len: int = 1000) -> Tuple[str, bool]:
    """Return (safe_text, injection_flag). Control chars stripped, length bounded, role-tag-like markup
    neutralised. The result must still be placed inside a clearly delimited data block."""
    if text is None:
        return "", False
    flagged = detect_injection(text)
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text))
    t = re.sub(r"</?\s*(system|assistant|user|instruction)s?\s*>", "[tag]", t, flags=re.I)
    t = t.replace("```", "'''")
    return t[:max_len], flagged


def wrap_untrusted(label: str, text: str, max_len: int = 4000) -> str:
    safe, _ = sanitize_untrusted(text, max_len)
    return f"<untrusted_{label}>\n{safe}\n</untrusted_{label}>"


def safe_filename(name: str) -> str:
    name = re.sub(r"[\\/]+", "_", name or "upload")
    name = re.sub(r"[^A-Za-z0-9._\- ]", "_", name).strip(". ")
    return (name or "upload")[:120]
