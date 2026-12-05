import json

import pytest

from backend.classifiers.llm_classifier import LLMLogClassifier
from backend.services.llm_client import LLMClient, LLMError, LLMUnavailable, extract_json
from tests.conftest import FakeGroq, make_settings


class RateLimitError(Exception):
    pass


class AuthenticationError(Exception):
    pass


def client(tmp_path, responses):
    s = make_settings(tmp_path, app_mode="live", groq_api_key="gsk_x", groq_model="fake")
    fake, waits = FakeGroq(responses), []
    return LLMClient(s, client=fake, sleep=waits.append), fake, waits


def test_missing_key_or_model_is_unavailable(tmp_path):
    c = LLMClient(make_settings(tmp_path, app_mode="live"))
    assert not c.enabled and "GROQ_API_KEY" in c.status()["reason_disabled"]
    with pytest.raises(LLMUnavailable):
        c.chat("s", "u")
    assert "GROQ_MODEL" in LLMClient(make_settings(tmp_path, app_mode="live", groq_api_key="k")).status()["reason_disabled"]


def test_demo_mode_never_calls_llm_even_with_key(tmp_path):
    assert not LLMClient(make_settings(tmp_path, app_mode="demo", groq_api_key="gsk_x", groq_model="m")).enabled


def test_backoff_retries_and_giving_up(tmp_path):
    c, f, waits = client(tmp_path, [RateLimitError("429"), RateLimitError("429"), "{}"])
    assert c.chat("s", "u") == "{}" and f.calls == 3 and waits[1] > waits[0]
    c, f, _ = client(tmp_path, [RateLimitError("x")] * 5)
    with pytest.raises(LLMError):
        c.chat("s", "u")
    assert f.calls == 3


def test_auth_error_is_not_retried(tmp_path):
    c, f, _ = client(tmp_path, [AuthenticationError("bad key")])
    with pytest.raises(LLMUnavailable):
        c.chat("s", "u")
    assert f.calls == 1


def test_response_cache(tmp_path):
    c, f, _ = client(tmp_path, ['{"a":1}', '{"a":2}'])
    assert c.chat("s", "u") == c.chat("s", "u") and f.calls == 1 and c.cache_hits == 1


def test_extract_json():
    assert extract_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert extract_json("here: {\"a\": 2} thanks") == {"a": 2}
    with pytest.raises(LLMError):
        extract_json("nothing")


def test_pydantic_rejects_unknown_category_then_reasks(tmp_path):
    bad, good = json.dumps({"category": "Made Up", "status": "classified"}), json.dumps({"category": "Security Alert", "status": "classified"})
    c, f, _ = client(tmp_path, [bad, good])
    assert LLMLogClassifier(c).classify("x")[0].category == "Security Alert" and f.calls == 2


def test_prompt_is_redacted_and_marked_untrusted(tmp_path):
    seen = {}
    c, f, _ = client(tmp_path, [json.dumps({"category": "Unknown", "status": "insufficient_evidence"})])
    orig = f.chat.completions.create
    f.chat.completions.create = lambda **kw: (seen.update(kw), orig(**kw))[1]
    LLMLogClassifier(c).classify("login failed password=hunter2 key gsk_abcdefghijklmnopqrstuvwx")
    sent = json.dumps(seen["messages"])
    assert "hunter2" not in sent and "gsk_abcdefghijklmnopqrstuvwx" not in sent and "<untrusted_log>" in sent


def test_connectivity_lists_models(tmp_path):
    c, _, _ = client(tmp_path, [])
    assert c.list_models() == ["fake-model"]
