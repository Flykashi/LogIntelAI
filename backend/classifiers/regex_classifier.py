"""Tier 1 – prioritised, conservative regular-expression rules.

Only highly predictable patterns are covered. Ambiguous text (e.g. generic "failed", "error") is deliberately
NOT matched so it is routed to the ML tier instead of being mislabelled by an over-broad rule.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: str
    category: str
    priority: int = 100  # lower number = evaluated first

    def compiled(self) -> "re.Pattern[str]":
        return re.compile(self.pattern)


DEFAULT_RULES: List[Rule] = [
    Rule("security_attack_terms", r"(?i)\b(brute[- ]?force|sql injection|xss attempt|port scan(ning)?|potential attack|multiple (failed )?login failures?|unauthori[sz]ed access|privilege escalation|malware signature|intrusion detected)\b", "Security Alert", 10),
    Rule("deprecation_terms", r"(?i)\b(deprecated|deprecation|end[- ]of[- ]life|will be removed|scheduled for removal|is retiring|will be dropped)\b", "Deprecation Warning", 20),
    Rule("http_request_line", r"(?i)\"?\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+/\S*\s+HTTP/\d(?:\.\d)?\"?\s+(?:RCODE\s+|status:?\s*)?[1-5]\d{2}\b", "HTTP Status", 30),
    Rule("http_status_phrase", r"(?i)\b(?:http\s+|status(?:\s+code)?[:=\s]+|rcode\s+|responded with (?:status(?: code)?\s+)?)[1-5]\d{2}\b", "HTTP Status", 31),
    Rule("resource_percent", r"(?i)\b(cpu|memory|mem|disk|swap|heap|inode|bandwidth)\b[^.\n]{0,40}?\b\d{2,3}(?:\.\d+)?\s*%", "Resource Usage", 40),
    Rule("resource_exhaustion", r"(?i)\b(oom[- ]?killer|out of memory|(connection|thread) pool (is )?(exhausted|saturated)|file descriptor limit)\b", "Resource Usage", 41),
    Rule("backup_events", r"(?i)^backup (started|ended|completed)\b", "System Notification", 50),
    Rule("system_updated", r"(?i)^system updated to version\b", "System Notification", 51),
    Rule("cleanup_done", r"(?i)^(disk|cache) cleanup completed\b", "System Notification", 52),
    Rule("maintenance_window", r"(?i)\bscheduled maintenance window\b", "System Notification", 53),
    Rule("user_login_logout", r"(?i)^user\s?\S+ (logged (in|out)|changed password)\b", "User Action", 60),
    Rule("account_created", r"(?i)^account with id \S+ created by\b", "User Action", 61),
]


class RegexClassifier:
    def __init__(self, rules: Optional[Sequence[Rule]] = None):
        self.rules: List[Tuple[Rule, "re.Pattern[str]"]] = [
            (r, r.compiled()) for r in sorted(rules or DEFAULT_RULES, key=lambda r: r.priority)
        ]

    @classmethod
    def from_json(cls, path: str | Path) -> "RegexClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Rule(**d) for d in data])

    def classify(self, message: str) -> Optional[Tuple[str, str]]:
        """Return (category, rule_name) for the first (highest-priority) matching rule, else None."""
        text = message or ""
        for rule, pat in self.rules:
            if pat.search(text):
                return rule.category, rule.name
        return None
