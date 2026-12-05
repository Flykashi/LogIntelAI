"""Message normalisation shared by training and inference (so features match)."""
from __future__ import annotations

import re

_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX = re.compile(r"\b(?:0x)?[0-9a-fA-F]{8,}\b")
_LONGNUM = re.compile(r"\b\d{5,}\b")
_USERID = re.compile(r"\b(?i:user)\s?\d+\b")
_TS = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\b")
_WS = re.compile(r"\s+")


def normalize_for_model(msg: str) -> str:
    """Light masking of volatile tokens (ids, IPs, hashes). Short numbers such as HTTP codes are kept."""
    t = str(msg or "")
    t = _TS.sub("<TS>", t)
    t = _UUID.sub("<UUID>", t)
    t = _IP.sub("<IP>", t)
    t = _HEX.sub("<HEX>", t)
    t = _LONGNUM.sub("<NUM>", t)
    t = _USERID.sub("User<ID>", t)
    return _WS.sub(" ", t).strip()


_TMPL_NUM = re.compile(r"\d+(?:\.\d+)?")
_TMPL_PATHID = re.compile(r"(?<=/)[A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*")


def template_of(msg: str) -> str:
    """Aggressive template extraction (all numbers / ids masked) for clustering and de-duplication."""
    t = normalize_for_model(msg)
    t = _TMPL_PATHID.sub("<ID>", t)
    t = _TMPL_NUM.sub("<N>", t)
    return t.lower()
