import json
import time

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import create_app
from tests.conftest import make_settings
from training import evaluate as evalmod


def test_startup_health_ready_and_swagger(client):
    assert client.get("/health").json()["status"] == "ok"
    body = client.get("/ready").json()
    assert body["ready"] and body["components"]["classifier"] and "transformer_embeddings" in body["degraded"] and body["embeddings"]["kind"] == "lexical"
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200


def test_validation_errors(client):
    assert client.post("/api/v1/classify", json={"log": {"message": ""}}).status_code == 422
    assert client.post("/api/v1/classify/batch", json={"logs": []}).status_code == 422
    assert client.post("/api/v1/classify/file", files={"file": ("a.exe", b"x")}).status_code == 422
    assert client.post("/api/v1/investigate", json={}).status_code == 422
    assert client.post("/api/v1/investigate", json={"log_ids": [99999]}).status_code == 404
    assert client.get("/api/v1/investigations/INC-NOPE").status_code == 404


def test_classify_reports_model_used_and_method(client):
    r = client.post("/api/v1/classify", json={"log": {"message": "Disk /var usage at 95% on db-01"}}).json()
    assert r["category"] == "Resource Usage" and r["method"] == "regex" and r["model_used"].startswith("regex-rules")
    r = client.post("/api/v1/classify", json={"log": {"message": "zork frobnicated the gizmo"}}).json()
    assert r["method"] in ("ml", "abstain") and (r["method"] == "abstain" or "tfidf_lr" in r["model_used"])
    b = client.post("/api/v1/classify/batch", json={"logs": [{"message": "User U1 logged out"}, {"message": "Backup completed successfully."}]}).json()
    assert b["count"] == 2 and all(x["log_id"] for x in b["results"])


def test_file_upload_and_limit(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, max_upload_mb=1))) as c:
        ok = c.post("/api/v1/classify/file", files={"file": ("l.csv", b"message,service\nUser U1 logged in,auth\nDisk /var usage at 99% on h,db\n")})
        assert ok.status_code == 200 and ok.json()["ingestion"]["valid"] == 2
        assert c.post("/api/v1/classify/file", files={"file": ("l.txt", b"x" * (1024 * 1024 + 10))}).status_code == 413


def test_full_workflow_feedback_and_report_download(client):
    assert client.post("/api/v1/samples/demo_incident_logs.csv/load").status_code == 200
    lid = client.get("/api/v1/logs", params={"q": "OOM killer", "limit": 1}).json()[0]["id"]
    inv = client.post("/api/v1/investigate", json={"log_ids": [lid]}).json()
    iid = inv["incident_id"]
    assert inv["report"]["status"] in ("completed", "inconclusive")
    assert "OBSERVED FACTS" in client.get(f"/api/v1/incidents/{iid}/report", params={"format": "text"}).text
    assert client.post(f"/api/v1/incidents/{iid}/feedback", json={"resolved": True}).status_code == 422
    fb = client.post(f"/api/v1/incidents/{iid}/feedback", json={"resolved": True, "confirmed_root_cause": "Memory leak in report-service"}).json()
    assert fb["promoted_to_knowledge_base"]
    hits = client.post("/api/v1/knowledge/search", json={"query": "memory leak report-service resolved", "top_k": 5}).json()["results"]
    assert any(h["metadata"].get("doc_type") == "resolved_incident" for h in hits)
    steps = client.get(f"/api/v1/incidents/{iid}/report").json()["recommended_steps"]
    if steps:
        assert client.post(f"/api/v1/incidents/{iid}/approve", json={"step_id": steps[0]["step_id"], "decision": "approve"}).json()["executed"] is False
    assert any(i["incident_id"] == iid for i in client.get("/api/v1/incidents").json())


def test_background_investigation_can_be_polled(client):
    client.post("/api/v1/samples/demo_incident_logs.csv/load")
    lid = client.get("/api/v1/logs", params={"q": "Disk /var", "limit": 1}).json()[0]["id"]
    iid = client.post("/api/v1/investigate", json={"log_ids": [lid], "wait": False}).json()["incident_id"]
    for _ in range(50):
        st = client.get(f"/api/v1/investigations/{iid}").json()
        if st["status"] != "running":
            break
        time.sleep(0.1)
    assert st["status"] != "running" and st["report"]


def test_knowledge_endpoints_and_insufficient_evidence(client):
    up = client.post("/api/v1/knowledge/upload", files={"file": ("n.md", b"# Kafka lag\n\n## Symptoms\nConsumer lag grows when partitions are skewed.\n")})
    assert up.status_code == 200 and up.json()["status"] == "indexed"
    did = up.json()["document_id"]
    assert client.post("/api/v1/knowledge/upload", files={"file": ("bad.pdf", b"nope")}).status_code == 422
    assert any(d["document_id"] == did for d in client.get("/api/v1/knowledge/documents").json()["documents"])
    assert client.post("/api/v1/knowledge/search", json={"query": "kafka consumer lag partitions"}).json()["insufficient_evidence"] is False
    assert client.post("/api/v1/knowledge/search", json={"query": "zzzqqq xxyyzz"}).json()["insufficient_evidence"] is True
    assert client.post("/api/v1/knowledge/reindex").json()["reindexed"] is True
    assert client.delete(f"/api/v1/knowledge/documents/{did}").status_code == 200 and client.delete(f"/api/v1/knowledge/documents/{did}").status_code == 404


def test_missing_api_key_behaviour_and_secret_masking(client, tmp_path):
    s = client.get("/api/v1/settings").json()
    assert s["llm"]["enabled"] is False and s["embeddings"]["kind"] == "lexical"
    chk = client.post("/api/v1/settings/llm-check").json()
    assert chk["connected"] is False and "reason" in chk
    live = make_settings(tmp_path / "x", app_mode="live", groq_api_key="gsk_test_not_real_key_123456", groq_model="m")
    with TestClient(create_app(live)) as c:
        assert "gsk_test_not_real_key_123456" not in json.dumps(c.get("/api/v1/settings").json())


def test_rate_limit_and_degradation_without_model(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, rate_limit_per_minute=3))) as c:
        assert 429 in [c.get("/api/v1/metrics").status_code for _ in range(5)] and c.get("/health").status_code == 200
    with TestClient(create_app(make_settings(tmp_path / "b", model_dir=str(tmp_path / "nomodels")))) as c:
        rd = c.get("/ready").json()
        assert rd["ready"] and "classifier" in rd["degraded"]
        assert c.post("/api/v1/classify", json={"log": {"message": "User U1 logged in"}}).json()["method"] == "regex"


def test_persistence_across_restart_and_patterns(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s)) as c:
        c.post("/api/v1/samples/demo_incident_logs.csv/load")
        p = c.post("/api/v1/patterns/discover").json()
        assert p["n_messages"] > 50 and p["n_clusters"] >= 1 and "NOT verified" in p["note"]
    with TestClient(create_app(s)) as c:
        assert c.get("/api/v1/metrics").json()["total_logs"] > 50


def test_evaluation_endpoint_reads_reports_and_flags_pending(tmp_path):
    (tmp_path / "reports").mkdir()
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert "No evaluation results" in c.get("/api/v1/evaluation/results").json()["note"]
    (tmp_path / "reports" / "evaluation_results.json").write_text(json.dumps({"E2_synthetic_to_real": {"status": "pending", "reason": "x"}}))
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get("/api/v1/evaluation/results").json()["classification_experiments"]["E2_synthetic_to_real"]["status"] == "pending"


def test_evaluate_marks_pending_without_reviewed_data_or_live_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(evalmod, "REPORTS", tmp_path)
    empty = tmp_path / "ind.csv"
    pd.DataFrame(columns=["source", "log_message", "target_label", "template_id", "rare_template", "provenance", "label_review_status"]).to_csv(empty, index=False)
    evalmod.main(["--dataset", str(empty), "--output", "r.json"])
    res = json.loads((tmp_path / "r.json").read_text())
    assert res["E2_synthetic_to_real"]["status"] == "pending" and "review" in res["E2_synthetic_to_real"]["reason"]
    assert res["E3_combined_to_real"]["status"] == "pending" and res["E4_hybrid_live_llm_to_real"]["status"] == "pending"
    e1 = res["E1_synthetic_to_synthetic"]
    assert e1["minilm_lr"]["status"] == "pending" and e1["llm_only"]["status"] == "pending" and e1["tfidf_lr"]["embedding_backend"].startswith("tfidf")
    assert {"coverage", "accuracy_on_accepted", "macro_f1", "weighted_f1", "overall_correct_rate", "abstention_rate", "mean_latency_ms"} <= set(e1["hybrid_enhanced_local_no_llm"])


def test_evaluate_runs_real_set_path(tmp_path, monkeypatch):
    monkeypatch.setattr(evalmod, "REPORTS", tmp_path)
    split = evalmod.ROOT / "data" / "processed" / "splits" / "synthetic" / "test.csv"
    evalmod.main(["--dataset", str(split), "--experiments", "2", "--output", "r2.json", "--provisional"])
    r = json.loads((tmp_path / "r2.json").read_text())["E2_synthetic_to_real"]
    assert r["tfidf_svm"]["label_status"].startswith("PROVISIONAL") and r["tfidf_svm"]["dataset_sha256"] and r["regex_only"]["coverage"] < 1
