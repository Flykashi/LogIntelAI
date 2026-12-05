"""Shared label taxonomy and severity logic."""
from __future__ import annotations

import re
from typing import Dict, Optional

CATEGORIES = [
    "User Action", "HTTP Status", "System Notification", "Security Alert", "Resource Usage",
    "System Error", "Workflow Error", "Deprecation Warning", "Unknown",
]
SEVERITIES = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
SEV_RANK: Dict[str, int] = {s: i for i, s in enumerate(SEVERITIES)}

CATEGORY_DESCRIPTIONS = {
    "User Action": "A user performed an action (login, logout, create, update, export...).",
    "HTTP Status": "An HTTP request/response record with a status code.",
    "System Notification": "Routine informational system event (backup, update, deploy, maintenance, scheduled job).",
    "Security Alert": "Suspicious or malicious activity, authentication abuse, intrusion indicators.",
    "Resource Usage": "CPU / memory / disk / connection-pool / thread / bandwidth utilisation or exhaustion.",
    "System Error": "Software or infrastructure failure: crash, exception, refused connection, I/O failure.",
    "Workflow Error": "A business process or pipeline step failed or stalled (invoice, ticket, ETL, approval).",
    "Deprecation Warning": "A feature, API, option or runtime is deprecated or approaching end of life.",
    "Unknown": "Not enough evidence to assign any other category (noise, chit-chat, ambiguous).",
}

_DEFAULT_SEV = {
    "User Action": "INFO", "HTTP Status": "LOW", "System Notification": "INFO", "Security Alert": "HIGH",
    "Resource Usage": "MEDIUM", "System Error": "HIGH", "Workflow Error": "MEDIUM",
    "Deprecation Warning": "LOW", "Unknown": "LOW",
}
_CRIT = re.compile(r"(?i)kernel panic|out of memory|\boom\b|no space left|exhausted|segfault|segmentation fault|data loss|corrupt|crash(ed)?|100\s*%|9[5-9]\s*%")
_HTTP_CODE = re.compile(r"(?<!\d)([1-5]\d{2})(?!\d)")


def normalize_declared_level(level: Optional[str]) -> Optional[str]:
    if not level:
        return None
    mapping = {"DEBUG": "INFO", "TRACE": "INFO", "INFO": "INFO", "NOTICE": "INFO", "WARN": "MEDIUM", "WARNING": "MEDIUM",
               "ERROR": "HIGH", "ERR": "HIGH", "SEVERE": "HIGH", "CRITICAL": "CRITICAL", "FATAL": "CRITICAL",
               "EMERGENCY": "CRITICAL", "ALERT": "CRITICAL", "LOW": "LOW", "MEDIUM": "MEDIUM", "HIGH": "HIGH"}
    return mapping.get(str(level).strip().upper())


def infer_severity(category: str, message: str, declared: Optional[str] = None) -> str:
    """Severity from the category, adjusted by message evidence. A declared level can raise (never lower) it."""
    sev = _DEFAULT_SEV.get(category, "LOW")
    if category == "HTTP Status":
        codes = [int(c) for c in _HTTP_CODE.findall(message or "")]
        if any(500 <= c <= 599 for c in codes):
            sev = "HIGH"
        elif any(c in (401, 403, 429) for c in codes):
            sev = "MEDIUM"
        elif any(400 <= c < 500 for c in codes):
            sev = "LOW"
        else:
            sev = "INFO"
    elif category in ("System Error", "Resource Usage", "Security Alert") and _CRIT.search(message or ""):
        sev = "CRITICAL" if category != "Security Alert" else "HIGH"
    d = normalize_declared_level(declared)
    if d and SEV_RANK[d] > SEV_RANK[sev]:
        sev = d
    return sev
