import json

import pytest

from backend.agents.graph import run_investigation
from backend.core.state import build_state
from backend.rag.document_loader import DocumentError
from backend.rag.embeddings import HashingEmbedder
from backend.rag.pipeline import RagPipeline
from backend.tools.log_tools import TOOL_SPECS, LogTools
from tests.conftest import make_llm, make_settings


class OtherModel(HashingEmbedder):
    kind = "transformer"
    name = "sentence-transformers/other-model"


def new_incident(st, ids):
    return st.db.create_incident("t", ids)


def test_rag_ingest_dedupe_search_delete_and_stored_original(rs):
    md = b"# Redis runbook\n\n## Symptoms\nRedis eviction storms cause cache misses and latency.\n\n## Remediation steps\n- Increase maxmemory and review eviction policy for keys.\n"
    r = rs.rag.ingest("redis.md", md)
    assert r["status"] == "indexed" and r["chunks"] >= 1 and (rs.settings.kb_store_path / r["document_id"] / "redis.md").exists()
    assert rs.rag.ingest("copy.md", md)["status"] == "duplicate"
    hit = rs.rag.search("redis eviction maxmemory", 3)[0]
    assert hit["citation"]["document"] == "redis.md" and hit["citation"]["section"]
    assert rs.rag.delete(r["document_id"]) and not (rs.settings.kb_store_path / r["document_id"]).exists()
    assert not any(h["metadata"]["document_id"] == r["document_id"] for h in rs.rag.search("redis eviction", 5))


def test_rag_rejects_bad_documents(rs):
    for name, data in (("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.txt", b"   "), ("a.md", b"")):
        with pytest.raises(DocumentError):
            rs.rag.ingest(name, data)


@pytest.mark.parametrize("mode", ["hybrid", "semantic", "bm25"])
def test_rag_modes_find_the_right_runbook(rs, mode):
    assert "memory" in rs.rag.search("OOM killer terminated process java heap", 3, mode)[0]["citation"]["document"]
    assert rs.rag.search("circuit breaker opened upstream unavailable", 3, mode)[0]["citation"]["document"].startswith("runbook_microservice")


def test_embedding_change_reindexes_and_never_mixes_vectors(tmp_path):
    s = make_settings(tmp_path)
    first = build_state(s)
    before = first.rag.store.name
    first.rag.ingest("note.md", b"# Kafka lag\n\n## Symptoms\nConsumer lag grows when partitions are skewed.\n")
    total = first.rag.store.count()
    other = RagPipeline(s, first.db, OtherModel())
    assert other.store.name != before and other.index_status["reindexed"] and other.store.count() == total
    assert other.store.col.metadata["embedder"] == "sentence-transformers/other-model"
    assert other.index_status["stale_collections_removed"] == [before]
    assert before not in [c.name for c in other.store.client.list_collections()]
    assert other.search("kafka consumer lag partitions", 1)[0]["citation"]["document"] == "note.md"
    again = RagPipeline(s, first.db, OtherModel())
    assert not again.index_status["reindexed"]


def test_promoted_incident_survives_reindex(tmp_path):
    s = make_settings(tmp_path)
    st = build_state(s)
    iid = st.db.create_incident("db outage", [])
    st.db.update_incident(iid, resolved=1, confirmed_root_cause="primary ran out of memory", promoted=1, category="System Error")
    st.rag.index_resolved_incident(iid, "db outage", "primary ran out of memory", "", "System Error")
    other = RagPipeline(s, st.db, OtherModel())
    assert any(h["metadata"]["doc_type"] == "resolved_incident" for h in other.search("primary ran out of memory", 3))


def test_tools_whitelisted_and_traced(seeded):
    st, find = seeded
    t = LogTools(st.db, st.rag)
    with pytest.raises(ValueError):
        t.run("rm_rf", path="/")
    assert set(TOOL_SPECS) == {"search_logs", "find_related_errors", "get_logs_by_category", "get_logs_by_service", "get_logs_by_time_range",
                               "count_error_frequency", "search_knowledge_base", "retrieve_similar_incidents", "analyze_log_patterns"}
    ids = find("Connection pool exhausted", 1)
    assert t.run("find_related_errors", anchor_ids=ids, window_minutes=5) and t.calls[-1]["tool"] == "find_related_errors"
    assert t.run("get_logs_by_service", service="payment-service") and t.run("search_logs", query="circuit breaker")


def test_agent_end_to_end_with_citations_and_persistence(seeded):
    st, find = seeded
    ids = find("Connection pool exhausted", 1)
    rep = run_investigation(st.db, st.rag, st.llm, st.settings, new_incident(st, ids), ids)
    assert rep["status"] == "completed" and "no LLM" in rep["analysis_mode"] and rep["probable_root_cause"]["verified"] is False
    assert "database" in rep["probable_root_cause"]["title"].lower() and rep["recommended_steps"] and all(s["citation"]["chunk_id"] for s in rep["recommended_steps"])
    nodes = [t["node"] for t in rep["trace"]]
    assert nodes[0] == "investigate" and nodes[-1] == "finalize" and {"retrieve", "verify"} <= set(nodes)
    assert st.db.list_incidents()[0]["report"]["incident_id"] == rep["incident_id"]


def test_tool_selection_depends_on_log_metadata(rs):
    ids = rs.db.insert_logs([{"message": "Unhandled exception in app: KeyError", "category": "System Error", "severity": "HIGH", "method": "ml"}], "B")
    rep = run_investigation(rs.db, rs.rag, rs.llm, rs.settings, new_incident(rs, ids), ids)
    used = {tc["tool"] for t in rep["trace"] for tc in t["tool_calls"]}
    assert "find_related_errors" not in used and any("timestamps" in m.lower() for m in rep["missing_information"])


def test_informational_logs_stop_early(rs):
    ids = rs.db.insert_logs([{"message": "User U1 logged in", "category": "User Action", "severity": "INFO", "method": "regex"}], "B")
    rep = run_investigation(rs.db, rs.rag, rs.llm, rs.settings, new_incident(rs, ids), ids)
    assert rep["status"] == "no_investigation_needed" and [t["node"] for t in rep["trace"]] == ["investigate", "finalize"]


@pytest.mark.parametrize("message", ["Kafka consumer group billing-sync lag is 1204331 messages", "GPU kernel launch failed: CUDA error illegal memory access", "Print job 4412 cancelled by spooler"])
def test_no_relevant_documentation_gives_inconclusive_not_a_confident_cause(rs, message):
    ids = rs.db.insert_logs([{"message": message, "category": "System Error", "severity": "HIGH", "method": "ml", "service": "x", "timestamp": "2026-01-01T00:00:00Z"}], "B")
    rep = run_investigation(rs.db, rs.rag, rs.llm, rs.settings, new_incident(rs, ids), ids)
    assert rep["status"] == "inconclusive" and rep["probable_root_cause"] is None and rep["missing_information"]


def test_empty_knowledge_base_is_inconclusive_and_loops_are_bounded(tmp_path):
    st = build_state(make_settings(tmp_path, knowledge_base_dir=str(tmp_path / "empty"), agent_max_iterations=1))
    ids = st.db.insert_logs([{"message": "Disk /var usage at 99% on h1", "category": "Resource Usage", "severity": "HIGH", "method": "regex", "service": "x", "timestamp": "2026-01-01T00:00:00Z"}], "B")
    rep = run_investigation(st.db, st.rag, st.llm, st.settings, new_incident(st, ids), ids)
    nodes = [t["node"] for t in rep["trace"]]
    assert rep["status"] == "inconclusive" and nodes.count("retrieve") <= 2 + st.settings.agent_max_iterations and nodes[-1] == "finalize"
    assert any("runbook" in m.lower() or "document" in m.lower() for m in rep["missing_information"])


def test_contradictory_evidence_is_flagged_and_not_confident(rs):
    rows = [{"message": "Unhandled service hiccup zeta", "category": "System Error", "severity": "HIGH", "method": "ml", "service": "a", "timestamp": "2026-02-01T10:00:00Z"}]
    for i in range(3):
        rows.append({"message": f"Memory usage {90 + i}% exceeds threshold on host-1", "category": "Resource Usage", "severity": "HIGH", "method": "regex", "service": "a", "timestamp": f"2026-02-01T10:0{i + 1}:00Z"})
        rows.append({"message": f"CPU usage at {90 + i}% on host host-1", "category": "Resource Usage", "severity": "HIGH", "method": "regex", "service": "a", "timestamp": f"2026-02-01T10:0{i + 1}:30Z"})
    ids = rs.db.insert_logs(rows, "B")
    rep = run_investigation(rs.db, rs.rag, rs.llm, rs.settings, new_incident(rs, ids[:1]), ids[:1])
    top = rep["hypotheses"][0]
    assert top.get("ambiguous") and top["label"] != "probable" and rep["verification"]["status"] != "supported"
    assert any("more than one cause" in m for m in rep["missing_information"])


def test_irrelevant_chunks_are_not_cited(seeded):
    st, find = seeded
    ids = find("Connection pool exhausted", 1)
    rep = run_investigation(st.db, st.rag, st.llm, st.settings, new_incident(st, ids), ids)
    cited = {s["document"] for s in rep["knowledge_sources"] if s["kind"] == "document"}
    assert cited and not any(x in d for d in cited for x in ("memory", "cpu", "disk", "authentication"))
    assert "retrieved_chunks_judged_irrelevant" in rep


def test_node_failure_is_recovered(seeded, monkeypatch):
    st, find = seeded
    ids = find("Connection pool exhausted", 1)
    monkeypatch.setattr(st.rag, "search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("chroma down")))
    rep = run_investigation(st.db, st.rag, st.llm, st.settings, new_incident(st, ids), ids)
    assert any(t["status"] == "error" for t in rep["trace"]) and rep["trace"][-1]["node"] == "finalize"


def test_timeout_gives_partial_report(tmp_path):
    st = build_state(make_settings(tmp_path, agent_timeout_s=-1))
    ids = st.db.insert_logs([{"message": "Disk /var usage at 99%", "category": "Resource Usage", "severity": "HIGH", "method": "regex"}], "B")
    rep = run_investigation(st.db, st.rag, st.llm, st.settings, new_incident(st, ids), ids)
    assert rep["status"] == "timed_out" and rep["trace"][0]["status"] == "timeout"


def test_llm_synthesis_strips_invented_references(tmp_path, seeded):
    st, find = seeded
    ids = find("Connection pool exhausted", 1)
    good = [r["id"] for r in LogTools(st.db, st.rag).run("find_related_errors", anchor_ids=ids)[:3]]
    resp = json.dumps({"hypotheses": [{"title": "Database outage cascades", "rationale": "x", "supporting_log_ids": good + [999999], "cited_chunk_ids": ["FAKE:1"], "confidence": "probable"},
                                      {"title": "Hallucinated cause", "rationale": "y", "supporting_log_ids": [888888], "cited_chunk_ids": [], "confidence": "probable"}],
                       "recommendations": [{"step": "Restart everything now", "phase": "remediate", "source_chunk_id": "NOPE:9"}], "missing_information": ["db metrics"]})
    s2 = make_settings(tmp_path, app_mode="live", groq_api_key="gsk_x", groq_model="fake")
    rep = run_investigation(st.db, st.rag, make_llm(s2, [resp]), s2, new_incident(st, ids), ids)
    assert rep["analysis_mode"].startswith("llm+rag") and "Hallucinated cause" not in [h["title"] for h in rep["hypotheses"]]
    assert 999999 not in rep["hypotheses"][0]["supporting_log_ids"] and "FAKE:1" not in rep["hypotheses"][0]["supporting_citations"]
    assert all(r["citation"]["chunk_id"] != "NOPE:9" for r in rep["recommended_steps"]) and rep["verification"]["unsupported_claims"]


def test_llm_failure_falls_back_and_is_labelled(tmp_path, seeded):
    st, find = seeded
    ids = find("Connection pool exhausted", 1)
    s2 = make_settings(tmp_path, app_mode="live", groq_api_key="gsk_x", groq_model="fake")
    rep = run_investigation(st.db, st.rag, make_llm(s2, ["garbage"] * 5), s2, new_incident(st, ids), ids)
    assert "no LLM" in rep["analysis_mode"] and rep["llm_note"] and rep["status"] == "completed"
