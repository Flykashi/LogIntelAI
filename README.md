# LogIntel AI — Agentic Log Classification & Intelligence System (backend)

FastAPI backend that classifies raw logs with a hybrid pipeline (**regex → SentenceTransformer + Logistic Regression → Groq LLM fallback**),
retrieves troubleshooting knowledge with hybrid RAG (ChromaDB + BM25), and runs a 3-agent LangGraph investigation that produces cited,
evidence-checked reports. It analyses uploaded logs; it is **not** an infrastructure-monitoring system. There is no frontend: use Swagger at `http://localhost:8000/docs`.

Developed with AI assistance (Claude). Architecture inspired by the educational project *codebasics/project-nlp-log-classification*
(no code or data copied; see `THIRD_PARTY_NOTICES.md`).

## Status you should know before running anything
| Item | Status |
|---|---|
| Automated tests | **88 passed** (`python -m pytest -q tests`), executed in a Linux sandbox with Python 3.12 |
| all-MiniLM-L6-v2 (genuine transformer) | **Not verified.** The sandbox could not reach Hugging Face. The code path is tested with a stand-in embedder only. MiniLM training/evaluation is **pending** until you run it locally |
| Groq LLM tier | **Not verified live.** Tested with a mocked client only. No live LLM evaluation was run |
| LogHub-2k download | Verified: all 8 files downloaded (4 × 2,000 logs) |
| Independent real-world evaluation (E2–E4) | **Pending** your manual review of `data/labels/template_mapping.csv` |
| PowerShell `setup.ps1`, Docker | Written but **not executed** (no PowerShell/Docker in the sandbox) |

## What you must do manually after downloading
1. Create the environment and install (below). Needs internet once for PyPI and for the MiniLM download from Hugging Face.
2. Download LogHub and **review `data/labels/template_mapping.csv`** (instructions below), then merge.
3. Train with real MiniLM: `python -m training.train ...` for both runs (the shipped models are TF-IDF only).
4. Optionally configure Groq in `.env` and rerun the evaluation to get Experiment 4.

## Commands (Windows 11, PowerShell, Python 3.12, CPU)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env

python -m training.prepare_dataset --download           # LogHub-2k (Apache, Linux, OpenSSH, HDFS) + refreshes the template mapping
# ... review data/labels/template_mapping.csv (see below) ...
python -m training.prepare_dataset --merge-reviewed     # real_logs / combined_logs / independent_test_logs from APPROVED rows only

python -m training.train --dataset data/processed/synthetic_logs.csv --run-name synthetic   # Experiments 1 and 2 models
python -m training.train --dataset data/processed/combined_logs.csv                         # Experiment 3 models (run name: combined)
python -m training.evaluate --dataset data/processed/independent_test_logs.csv              # experiments E1-E4 -> reports/
python -m uvicorn backend.main:app --reload                                                  # http://localhost:8000/docs
```
`.\setup.ps1` does the venv/install/.env/baseline-training part (`-PrepareData` also downloads LogHub). Tests: `python -m pytest -q tests`.
Shipped, ready to use without any of the above: synthetic dataset, TF-IDF models in `models/synthetic/`, sample logs, knowledge base, template mapping (all `unreviewed`).

## Architecture
```mermaid
flowchart LR
  A[Logs: CSV/JSON/TXT/single] --> B[Ingestion: normalise, dedupe, mask]
  B --> C{Hybrid classifier}
  C -->|rule hit| R[Tier 1 regex]
  C --> M[Tier 2 embeddings/TF-IDF + sklearn]
  M -->|p >= threshold| OK[category, severity, method, model used]
  M -->|low confidence| L[Tier 3 Groq LLM, Pydantic-validated]
  L -->|unavailable / insufficient| AB[abstain: Unknown]
  OK --> S[(SQLite)]
  S --> G[LangGraph investigation] --> KB[(ChromaDB + BM25)]
  G --> RP[Report JSON/TXT]
```
**Classification tiers.** (1) prioritised regex rules (`backend/classifiers/regex_classifier.py`); (2) `minilm_lr` (all-MiniLM-L6-v2 + Logistic Regression), or the TF-IDF baselines
`tfidf_lr` / `tfidf_svm`, all calibrated (sigmoid on a group-disjoint half of validation); (3) Groq LLM with JSON-only output validated against the nine-category enum,
retries with exponential backoff, timeout, cache and prompt-injection hygiene (secrets redacted first). Two routers are kept for comparison: `enhanced` (confidence-based) and
`reference` (logs from `LegacyCRM`-style sources go straight to the LLM, as in the tutorial).
**Response fields:** message, category, severity, `method` (regex|ml|llm|abstain), `model_used` (e.g. `tfidf_lr v… [tfidf (no embeddings)]`, `groq:<model>`), `confidence` + `confidence_type`
(`rule`, `calibrated_probability`; **never** invented for the LLM), explanation, latency.
**Abstention policy:** if ML confidence < threshold and the LLM is unavailable / errors / reports insufficient evidence → category `Unknown`, method `abstain`, with the ML guess in `ml_suggestion`.
The threshold is tuned on validation data and stored in the model; override with `ML_CONFIDENCE_THRESHOLD`.
**Model selection:** `CLASSIFIER_RUN` (`auto`|`combined`|`synthetic`) and `CLASSIFIER_MODEL` (`auto`|`minilm_lr`|`tfidf_lr`|`tfidf_svm`). `auto` takes the best validation macro-F1 among models that can actually run.
A MiniLM model never silently degrades to TF-IDF or lexical vectors: if the transformer is missing the model fails to load and the failure is reported in `/ready` and `/api/v1/settings`.
**DBSCAN** (`POST /api/v1/patterns/discover`) is exploratory only; cluster ids are not labels.

**RAG.** PDF/TXT/MD → section-aware chunking → embeddings → persistent ChromaDB; dense + BM25 fused by Reciprocal Rank Fusion; every hit has a citation (document, section/page, chunk id).
Original uploads are stored so the index can be rebuilt: the vector collection is bound to one embedding model, and when the embedder changes the collection is rebuilt automatically from the stored originals and the old one is deleted
(`POST /api/v1/knowledge/reindex` forces it). Searches with no term overlap return `insufficient_evidence: true`. Documents and logs are treated as untrusted data in every prompt.

**Agents (LangGraph).** Log Investigation Agent (deterministic planner picks among 9 read-only tools from the logs' trace id/timestamp/service/severity; widens the window on a second pass) →
Knowledge Retrieval Agent (query building and refinement; a chunk counts as evidence only if it shares ≥2 terms and ≥25 % of the logs' own terms) →
Resolution & Verification Agent (hypotheses with contradicting evidence, cited steps; LLM synthesis only when configured; references to non-existent log/chunk ids are stripped; ties between causes are flagged ambiguous and never "probable").
Conditional edges loop back to retrieval/investigation, bounded by `AGENT_MAX_ITERATIONS` and `AGENT_TIMEOUT_S`. Tools only read stored logs, incidents and the knowledge base; nothing is executed.
Reports separate observed facts from a *probable* (never "verified") root cause and return `inconclusive` when evidence is insufficient. `analysis_mode` states whether an LLM was used.

## Datasets and labelling
* **Synthetic** (`data/processed/synthetic_logs.csv`, 4,147 rows, 252 templates; kept unchanged — the generator refuses to overwrite it without `--force`).
* **LogHub-2k** (https://github.com/logpai/loghub, official `*_2k.log_structured.csv` and `*_2k.log_templates.csv`, downloaded from `raw.githubusercontent.com/logpai/loghub/master/<Name>/`): Apache 2,000 logs / 6 templates, Linux 2,000 / 118, OpenSSH 2,000 / 27, HDFS 2,000 / 14 (verified download, 8,000 logs, 165 templates).
  Candidate total before cleaning: 4,147 + 8,000 = **12,147**. After exact-duplicate removal (Apache −1,145, Linux −1,733, OpenSSH −1,355, HDFS 0) and a per-template cap of 150 (Apache −685, OpenSSH −231, HDFS −796): **2,055 real rows**. IPv4/e-mail addresses are masked.
  LogHub is for research/academic use: cite the LogHub papers; raw LogHub files are **not** included in this repository (download them with the command above).
* **Labels:** LogHub EventIds/anomaly labels are never used as targets. `data/labels/template_mapping.csv` (165 templates) holds heuristic *suggested* categories for 92 templates (all `unreviewed`);
  LogHub has no Resource Usage, HTTP Status, Workflow Error, Deprecation Warning or Unknown logs, so those classes come from the synthetic data.
* **Schema:** `source, log_message, target_label, template_id, rare_template, provenance, label_review_status`; real template ids are source-prefixed (`openssh:E5`), synthetic ones `syn:T012` in the combined file.
* **Splits:** grouped by template (connected components of template id and masked message template) and stratified by category; persisted in `data/processed/splits/<run>/`. The independent real test set is reserved (30 % of real template groups) **before** training or threshold tuning, and any combined-training row whose masked template matches it is removed. Thresholds are tuned on validation only.

### How to review `data/labels/template_mapping.csv`
Open it in Excel/VS Code. For each template row look at `event_template`, `representative_log` and `extra_examples` (different instances; some templates are ambiguous, e.g. "Connection closed by <IP> [preauth]"), decide the category from the nine in the taxonomy, then fill
`reviewed_category` (exact spelling: User Action, HTTP Status, System Notification, Security Alert, Resource Usage, System Error, Workflow Error, Deprecation Warning, Unknown) and set `review_status` to `approved`.
Set `rejected` to exclude a template; leave `unreviewed` to skip it. `suggested_category` is only a hint. Re-running `--download`/`--build-mapping` never overwrites your reviews. `--merge-reviewed` validates the file and stops with a list of errors if anything is invalid.
Only `approved` rows enter verified datasets. (`--merge-reviewed --provisional` is a smoke-test mode that uses the unreviewed suggestions and writes to `data/processed/provisional/`; never use it for reported results.)

## Measured results (what exists today)
**Experiment 1** — synthetic-trained models → held-out synthetic test (903 logs; unseen templates; embedding: TF-IDF only, no transformer; labels: synthetic):
| Method | Coverage | Accuracy on accepted | Overall correct | Macro-P / R / F1 (accepted) | Weighted F1 | Latency ms/log |
|---|---|---|---|---|---|---|
| Regex only | 0.172 | 1.000 | 0.172 | 0.444 / 0.444 / 0.444 | 1.000 | 0.009 |
| TF-IDF + Logistic Regression | 1.000 | 0.752 | 0.752 | 0.803 / 0.731 / 0.738 | 0.739 | 0.048 |
| TF-IDF + Linear SVM | 1.000 | 0.764 | 0.764 | 0.789 / 0.747 / 0.742 | 0.746 | 0.047 |
| MiniLM + Logistic Regression | **pending** (transformer unavailable in the build environment) | | | | | |
| LLM only | **pending** (no API key) | | | | | |
| Hybrid, reference routing (no LLM available) | 0.852 | 0.831 | 0.708 | 0.894 / 0.817 / 0.802 | 0.813 | 0.045 |
| Hybrid, enhanced routing (no LLM; threshold 0.80) | 0.589 | **0.914** | 0.538 | 0.828 / 0.862 / 0.840 | 0.899 | 0.049 |

The 95 % target is not met on overall correctness; accuracy on accepted predictions is 91.4 % at 59 % coverage. Notable failure: *System Error* has F1 0.0 among accepted hybrid predictions (misrouted to Resource Usage/Workflow Error); see `reports/confusion_E1_*.csv`, `reports/misclassified_E1.csv`.
These numbers describe generalisation to unseen *synthetic* templates only. **Experiments 2, 3 and 4 are pending** (need reviewed real labels; E4 also needs a live LLM). Run the evaluate command above after review; results go to `reports/evaluation_results.json` and `evaluation_summary.csv` with dataset hash, classifier, embedding backend and label status per result.
Smoke-testing the real-data path with *unreviewed* suggestions showed synthetic-only models transfer very poorly to LogHub-style logs, so expect Experiment 2 to be low and Experiment 3 to matter.

**RAG / agent benchmark** (`python -m evaluation.benchmark`, 60 synthetic scenarios, offline, lexical retrieval embeddings, no LLM) — *synthetic and circular: scenarios and agent topic signals were written by the same author, so treat as an upper bound*:
Basic RAG Recall@5 0.911, MRR 0.902, citation correctness (top-3) 0.458; Agentic RAG Recall@5 0.982, MRR 0.982, citation correctness 1.000, root-cause accuracy 0.982, tool-selection 1.000, correct "inconclusive" when no runbook exists 4/4, false "inconclusive" when a runbook exists 1/56, mean latency 36 ms.
**Not executed:** standalone-LLM baseline, faithfulness, answer relevancy (RAGAS-style) — need a Groq key (`python -m evaluation.benchmark --live` runs the standalone-LLM topic baseline only).

## API (Swagger: `/docs`)
`GET /health`, `GET /ready` · `POST /api/v1/classify`, `/classify/batch`, `/classify/file` (multipart), `GET /api/v1/logs`, `POST /api/v1/patterns/discover`, `GET /api/v1/samples`, `POST /api/v1/samples/{name}/load` ·
`POST /api/v1/investigate` (`{"log_ids":[…]}`; `wait:false` to poll `GET /api/v1/investigations/{id}`), `GET /api/v1/incidents`, `GET /api/v1/incidents/{id}/report?format=json|text`, `POST /api/v1/incidents/{id}/feedback` (only human-resolved incidents enter the knowledge base), `POST /api/v1/incidents/{id}/approve` (records a decision; nothing is executed) ·
`POST /api/v1/knowledge/upload|search|reindex`, `GET /api/v1/knowledge/documents`, `DELETE /api/v1/knowledge/documents/{id}` · `GET /api/v1/evaluation/results`, `GET /api/v1/metrics`, `GET /api/v1/settings`, `POST /api/v1/settings/llm-check` (lists the models your key can use).
Quick start: `POST /api/v1/samples/demo_incident_logs.csv/load`, then `GET /api/v1/logs?q=pool exhausted`, then `POST /api/v1/investigate`.

**Enable the LLM:** set `APP_MODE=live`, `GROQ_API_KEY`, and `GROQ_MODEL` in `.env` (choose an id returned by `llm-check`; none is hard-coded). Without a key all local classification works and low-confidence logs abstain.

## Known limitations
Synthetic labels dominate until you approve real ones; heuristic regex/topic signals bias the benchmark; lexical retrieval fallback is not semantic (it is flagged in `/ready`); `evidence_score` is a ranking heuristic, not a probability;
single-node SQLite; scanned PDFs need OCR (not included); no authentication (add it before exposing the API); torch/sentence-transformers version ranges and the PowerShell/Docker files are unverified.

## References
LogHub: Zhu et al., *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics* (cite via https://github.com/logpai/loghub) · codebasics/project-nlp-log-classification · Sentence-Transformers all-MiniLM-L6-v2 (Apache-2.0) · LangGraph, ChromaDB, FastAPI, scikit-learn.
