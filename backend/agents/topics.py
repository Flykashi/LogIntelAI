"""Deterministic domain signals used by the investigation / resolution agents."""
from __future__ import annotations

import re
from typing import Dict, List

TOPICS: Dict[str, Dict] = {
    "database_connection": {"title": "Database unavailable or connection pool exhausted", "doc": "database_connection",
        "re": r"(?i)database|postgres|mysql|sql|db-\d|connection (refused|pool)|pool exhausted|too many connections|deadlock|replica|replication",
        "query": "database connection refused pool exhausted max_connections failover",
        "missing": ["Database server metrics (connections, memory) for the incident window", "Recent credential or connection-string changes"]},
    "memory_exhaustion": {"title": "Memory exhaustion (leak or undersized limit)", "doc": "memory_exhaustion",
        "re": r"(?i)out of memory|oom|memory (usage|limit)|heap|garbage collection|\bgc\b|swap|memory (leak|exhaust|pressure)|low memory",
        "query": "memory exhaustion OOM killer heap leak container memory limit",
        "missing": ["Memory time series / heap dump for the affected process", "Recent deployment or batch-size changes"]},
    "cpu_overload": {"title": "CPU saturation or retry storm", "doc": "cpu_overload",
        "re": r"(?i)\bcpu\b|load average|throttl|quota exceeded|thread (count|pool)",
        "query": "CPU overload load average throttling retry storm runaway job",
        "missing": ["CPU per-process breakdown", "Request-rate graph to separate load growth from regression"]},
    "disk_exhaustion": {"title": "Disk or inode exhaustion", "doc": "disk_storage",
        "re": r"(?i)disk|no space left|inode|volume .* (full|mount)|input/output error|smart failure|i/o error",
        "query": "disk storage exhaustion no space left inode log rotation",
        "missing": ["Largest directories / fastest-growing files", "Disk hardware health report"]},
    "authentication": {"title": "Authentication abuse or token/credential failure", "doc": "authentication",
        "re": r"(?i)login fail|brute|credential|unauthori[sz]ed|invalid token|password|\b40[13]\b|two-factor|account .* locked|ssh login",
        "query": "authentication failures brute force credential stuffing invalid token lockout",
        "missing": ["Source IP distribution of failed logins", "Whether any attempt eventually succeeded"]},
    "network_timeout": {"title": "Network or dependency timeouts", "doc": "network_timeouts",
        "re": r"(?i)time[sd]? ?out|timeout|dns|connection reset|handshake|unreachable|packet drop|broken pipe",
        "query": "network timeout DNS resolution connection reset TLS handshake dependency slow",
        "missing": ["Network path diagnostics (latency, packet loss)", "Recent firewall or DNS changes"]},
    "microservice_cascade": {"title": "Cascading failure between services", "doc": "microservice",
        "re": r"(?i)circuit breaker|upstream|unavailable|grpc|\b50[234]\b|gateway|dependency|consecutive failures",
        "query": "microservice cascading failure circuit breaker upstream unavailable earliest failing service",
        "missing": ["Distributed trace spanning the failing services", "Deployment history of the earliest failing service"]},
    "http_5xx": {"title": "Application errors returning HTTP 5xx", "doc": "http_500",
        "re": r"(?i)\b5\d\d\b|internal server error|unhandled exception|nullpointer|panic|segmentation fault|crash",
        "query": "HTTP 500 503 internal server error unhandled exception deployment rollback",
        "missing": ["Application stack traces for the failing endpoint", "Deployment / configuration change history"]},
    "workflow_failure": {"title": "Business workflow or data-pipeline step failure", "doc": "http_500",
        "re": r"(?i)workflow|pipeline|etl|batch|approval|stalled at step|stuck in state|reconcil|retry limit|schema mismatch|invoice|payroll|rejected",
        "query": "workflow pipeline job failed retry limit schema mismatch upstream dependency",
        "missing": ["Job configuration and input data for the failed step", "Upstream dependency status"]},
    "deprecation": {"title": "Deprecated feature or end-of-life dependency", "doc": "reference",
        "re": r"(?i)deprecat|end[- ]of[- ]life|will be removed|sunset|obsolete|legacy",
        "query": "deprecated API end of life migration upgrade",
        "missing": ["Inventory of callers still using the deprecated feature"]},
}
COMPILED = {k: re.compile(v["re"]) for k, v in TOPICS.items()}
RISKY = re.compile(r"(?i)\b(restart|reboot|fail ?over|promote|kill|terminate|scale|roll ?back|delete|remove|drop|truncate|flush|revoke|block|expand|raise|increase|stop)\b")
SYNONYMS = {"refused": "connection refused unreachable", "timed": "timeout", "oom": "out of memory", "503": "service unavailable", "500": "internal server error",
            "401": "unauthorized", "403": "forbidden", "cpu": "cpu load throttling", "disk": "disk space storage"}


def topics_for(text: str) -> List[str]:
    return [k for k, pat in COMPILED.items() if pat.search(text or "")]
