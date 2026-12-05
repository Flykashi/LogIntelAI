import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.core.config import Settings  # noqa: E402
from backend.core.state import build_state  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.services.llm_client import LLMClient  # noqa: E402

SYN_MODEL = ROOT / "models" / "synthetic" / "tfidf_lr.joblib"


class FakeGroq:
    """Scripted stand-in for the Groq SDK client (no network)."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="fake-model")]))

    def _create(self, **kw):
        self.calls += 1
        r = self.responses.pop(0) if self.responses else json.dumps({"category": "Unknown", "status": "insufficient_evidence"})
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def make_settings(tmp_path, **kw):
    base = dict(database_path=str(tmp_path / "t.db"), chroma_persist_directory=str(tmp_path / "chroma"), embedding_backend="hashing",
                rate_limit_per_minute=100000, model_dir=str(ROOT / "models"), classifier_run="synthetic", classifier_model="tfidf_lr",
                knowledge_base_dir=str(ROOT / "data/knowledge_base"), samples_dir=str(ROOT / "data/samples"), reports_dir=str(tmp_path / "reports"))
    base.update(kw)
    return Settings(_env_file=None, **base)


def sleepless(_):
    return None


def make_llm(settings, responses):
    return LLMClient(settings, client=FakeGroq(responses), sleep=sleepless)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def rs(settings):
    return build_state(settings)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def seeded(rs):
    """Demo logs classified and stored; returns (state, find) where find(fragment, n) gives matching log ids."""
    from backend.services.ingestion import parse_file
    p = ROOT / "data/samples/demo_incident_logs.csv"
    logs, _ = parse_file(p.name, p.read_bytes())
    res = rs.hybrid.classify_batch(logs)
    rows = [{**l.model_dump(), **r.model_dump(exclude={"source", "service", "timestamp", "message"}), "message": l.message, "source": l.source,
             "service": l.service, "timestamp": l.timestamp} for l, r in zip(logs, res)]
    ids = rs.db.insert_logs(rows, "B-test")

    def find(frag, n=1):
        return [i for i, r in zip(ids, rows) if frag in r["message"]][:n]
    return rs, find
