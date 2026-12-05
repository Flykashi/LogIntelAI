import json

import joblib
import pytest

from backend.classifiers.transformer_classifier import TransformerLogClassifier
from backend.rag import embeddings
from backend.rag.embeddings import EmbeddingCache, HashingEmbedder, get_embedder
from tests.conftest import make_settings
from training import train as trainmod
from training.generate_dataset import build


class FakeTransformer(HashingEmbedder):
    """Stand-in for MiniLM used only to exercise the transformer code path offline."""
    kind = "transformer"
    name = "sentence-transformers/fake-minilm"


@pytest.fixture
def small(tmp_path, monkeypatch):
    path = tmp_path / "tiny_logs.csv"
    build(per_template=5).to_csv(path, index=False)
    monkeypatch.setattr(trainmod, "MODELS", tmp_path / "models")
    monkeypatch.setattr(trainmod, "SPLITS", tmp_path / "splits")
    monkeypatch.setattr(trainmod, "GRID_C", [1.0, 8.0])
    return path


def settings_for(tmp_path, **kw):
    return make_settings(tmp_path, model_dir=str(tmp_path / "models"), classifier_run="tiny", **kw)


def test_embedder_kinds_are_never_confused(tmp_path):
    assert HashingEmbedder().kind == "lexical" and not HashingEmbedder().is_transformer
    s = make_settings(tmp_path, embedding_backend="hashing")
    e = get_embedder(s)
    assert e.kind == "lexical" and "lexical" in e.name and e.describe()["kind"] == "lexical"


def test_transformer_backend_without_package_fails_loudly(tmp_path):
    with pytest.raises(RuntimeError):
        get_embedder(make_settings(tmp_path, embedding_backend="sentence-transformers", embedding_model="does-not-exist"))


def test_minilm_recorded_pending_when_transformer_unavailable(small, tmp_path, monkeypatch):
    monkeypatch.setattr(trainmod, "load_transformer", lambda s=None: None)
    trainmod.main(["--dataset", str(small), "--run-name", "tiny"])
    rep = json.loads((tmp_path / "models" / "tiny" / "training_report.json").read_text())
    assert rep["models"]["minilm_lr"]["status"] == "pending" and rep["embedding"]["genuine_transformer"] is False
    assert not (tmp_path / "models" / "tiny" / "minilm_lr.joblib").exists()
    assert "minilm_lr" not in rep["ranking_by_validation_macro_f1"] and rep["split_leakage"]["any_overlap"] is False
    assert (tmp_path / "models" / "tiny" / "tfidf_lr.joblib").exists() and (tmp_path / "models" / "tiny" / "tfidf_svm.joblib").exists()
    assert (tmp_path / "splits" / "tiny" / "test.csv").exists()


def test_genuine_transformer_path_saves_separate_model_and_identifies_backend(small, tmp_path, monkeypatch):
    fake = FakeTransformer()
    s = settings_for(tmp_path)
    monkeypatch.setattr(trainmod, "load_transformer", lambda st=None: fake)
    monkeypatch.setattr(trainmod, "get_settings", lambda: s)
    monkeypatch.setattr("backend.classifiers.transformer_classifier.load_transformer", lambda st=None: fake)
    trainmod.main(["--dataset", str(small), "--run-name", "tiny"])
    run = tmp_path / "models" / "tiny"
    rep = json.loads((run / "training_report.json").read_text())
    assert rep["embedding"]["backend"] == "sentence-transformers/fake-minilm" and rep["models"]["minilm_lr"]["status"] == "trained"
    assert {p.name for p in run.glob("*.joblib")} == {"tfidf_lr.joblib", "tfidf_svm.joblib", "minilm_lr.joblib"}
    b = joblib.load(run / "minilm_lr.joblib")
    assert b["embedding_kind"] == "transformer" and b["embedder_name"] == fake.name and b["calibrated"] and b["recommended_threshold"] > 0
    assert list(s.embedding_cache_path.glob("*.joblib"))  # embedding cache written
    clf = TransformerLogClassifier(s)
    assert clf.load(run / "minilm_lr.joblib") and clf.describe()["embedding_backend"] == fake.name
    assert clf.predict(["Disk usage at 99% on host-1"])[0].confidence > 0


def test_model_selection_auto_explicit_and_unavailable_transformer(small, tmp_path, monkeypatch):
    fake = FakeTransformer()
    s = settings_for(tmp_path)
    monkeypatch.setattr(trainmod, "load_transformer", lambda st=None: fake)
    monkeypatch.setattr(trainmod, "get_settings", lambda: s)
    monkeypatch.setattr("backend.classifiers.transformer_classifier.load_transformer", lambda st=None: fake)
    trainmod.main(["--dataset", str(small), "--run-name", "tiny"])
    rep = json.loads((tmp_path / "models" / "tiny" / "training_report.json").read_text())
    best = rep["ranking_by_validation_macro_f1"][0]
    auto = TransformerLogClassifier()
    assert auto.load_selected(settings_for(tmp_path, classifier_model="auto")) and auto.kind == best
    explicit = TransformerLogClassifier()
    assert explicit.load_selected(settings_for(tmp_path, classifier_model="tfidf_svm")) and explicit.kind == "tfidf_svm"
    monkeypatch.setattr("backend.classifiers.transformer_classifier.load_transformer", lambda st=None: None)
    gone = TransformerLogClassifier()
    assert not gone.load_selected(settings_for(tmp_path, classifier_model="minilm_lr")) and "unavailable" in gone.load_error
    fallback = TransformerLogClassifier()  # auto skips a transformer model that cannot run
    assert fallback.load_selected(settings_for(tmp_path, classifier_model="auto")) and fallback.kind != "minilm_lr" or best != "minilm_lr"


def test_embedding_cache_reuses_vectors(tmp_path):
    class Counting(HashingEmbedder):
        calls = 0
        def encode(self, texts):
            Counting.calls += len(texts)
            return super().encode(texts)

    cache = EmbeddingCache(Counting(), tmp_path)
    a = cache.encode(["x y z", "a b c"])
    cache2 = EmbeddingCache(Counting(), tmp_path)
    b = cache2.encode(["x y z", "a b c"])
    assert Counting.calls == 2 and (a == b).all()


def test_missing_run_reports_how_to_train(tmp_path):
    clf = TransformerLogClassifier()
    assert not clf.load_selected(make_settings(tmp_path, model_dir=str(tmp_path / "none"), classifier_run="auto")) and "training.train" in clf.load_error
    assert embeddings.transformer_error is not None
