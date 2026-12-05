"""Groq chat client: timeouts, exponential-backoff retries, response cache, graceful unavailability."""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional

from backend.core.config import Settings, get_settings
from backend.core.logging import get_logger

log = get_logger("llm")


class LLMUnavailable(RuntimeError):
    """No API key / model configured, demo mode, or provider unreachable."""


class LLMError(RuntimeError):
    """Provider returned an unusable response after retries."""


_RETRYABLE = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError", "APIStatusError")


class LLMClient:
    def __init__(self, settings: Optional[Settings] = None, client: Any = None, sleep: Callable[[float], None] = time.sleep):
        self.s = settings or get_settings()
        self._client = client
        self._sleep = sleep
        self._cache: "OrderedDict[str, str]" = OrderedDict()
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self._client is not None or self.s.llm_enabled

    def status(self) -> Dict[str, Any]:
        reason = None
        if self.s.app_mode.lower() != "live":
            reason = "APP_MODE is not 'live' (demo mode: no LLM calls)"
        elif not self.s.groq_api_key.strip():
            reason = "GROQ_API_KEY not set"
        elif not self.s.groq_model.strip():
            reason = "GROQ_MODEL not set"
        return {"enabled": self.enabled, "provider": "groq", "model": self.s.groq_model or None, "reason_disabled": None if self.enabled else reason,
                "calls": self.calls, "cache_hits": self.cache_hits, "approx_prompt_tokens": self.tokens_in, "approx_completion_tokens": self.tokens_out,
                "last_error": self.last_error}

    def _get(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.s.llm_enabled:
            raise LLMUnavailable("LLM disabled: " + (self.status()["reason_disabled"] or "unknown"))
        try:
            from groq import Groq
        except ImportError as exc:
            raise LLMUnavailable("groq package not installed") from exc
        self._client = Groq(api_key=self.s.groq_api_key, timeout=self.s.llm_timeout_s, max_retries=0)
        return self._client

    def chat(self, system: str, user: str, json_mode: bool = True, max_tokens: int = 600, use_cache: bool = True) -> str:
        key = hashlib.sha256(json.dumps([self.s.groq_model, system, user, json_mode], sort_keys=True).encode()).hexdigest()
        if use_cache:
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    return self._cache[key]
        client = self._get()
        last: Optional[Exception] = None
        attempts = max(1, self.s.llm_max_retries)
        use_json = json_mode
        for i in range(attempts):
            try:
                kw: Dict[str, Any] = dict(model=self.s.groq_model, temperature=0, max_tokens=max_tokens,
                                          messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                if use_json:
                    kw["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kw)
                self.calls += 1
                content = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                self.tokens_in += int(getattr(usage, "prompt_tokens", 0) or (len(system) + len(user)) // 4)
                self.tokens_out += int(getattr(usage, "completion_tokens", 0) or len(content) // 4)
                self.last_error = None
                if use_cache:
                    with self._lock:
                        self._cache[key] = content
                        while len(self._cache) > self.s.llm_cache_size:
                            self._cache.popitem(last=False)
                return content
            except Exception as exc:  # provider SDK errors differ by version; classify by name
                last = exc
                name = type(exc).__name__
                msg = str(exc)[:200]
                self.last_error = f"{name}: {msg}"
                if name == "BadRequestError" and use_json:
                    use_json = False  # model may not support JSON mode; retry once without it
                    continue
                if name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"):
                    raise LLMUnavailable(f"{name}: {msg}") from exc
                if i < attempts - 1:
                    delay = min(8.0, (2 ** i)) + random.uniform(0, 0.25)
                    log.warning("LLM call failed (%s); retry %d/%d in %.1fs", name, i + 1, attempts - 1, delay)
                    self._sleep(delay)
        raise LLMError(f"LLM failed after {attempts} attempts: {self.last_error}") from last

    def list_models(self) -> List[str]:
        client = self._get()
        return sorted(m.id for m in client.models.list().data)


def extract_json(text: str) -> Dict[str, Any]:
    """Parse a JSON object from model output (tolerates code fences / surrounding prose)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m:
            raise LLMError("no JSON object in model output")
        try:
            v = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(v, dict):
        raise LLMError("model output is not a JSON object")
    return v
