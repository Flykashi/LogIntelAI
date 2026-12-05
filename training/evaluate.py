"""Four experiments, every result tagged with dataset, classifier, embedding backend and label status.

    python -m training.evaluate --dataset data/processed/independent_test_logs.csv

 E1  synthetic-trained models  -> held-out synthetic test split
 E2  synthetic-trained models  -> independent real-world test set (human-reviewed labels only)
 E3  combined (synthetic + reviewed real) models -> same independent real-world test set
 E4  full hybrid with live LLM fallback (+ LLM-only) -> same independent real-world test set

Experiments that cannot run (no reviewed labels, no transformer, no API key) are reported as 'pending' with the reason;
nothing is estimated or simulated. Use --provisional to evaluate against UNREVIEWED heuristic labels (pipeline smoke test only).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

from backend.classifiers.hybrid_classifier import HybridClassifier
from backend.classifiers.llm_classifier import LLMLogClassifier
from backend.classifiers.regex_classifier import RegexClassifier
from backend.classifiers.taxonomy import CATEGORIES
from backend.classifiers.transformer_classifier import TransformerLogClassifier
from backend.core.config import Settings, get_settings
from backend.schemas.models import LogIn
from backend.services.llm_client import LLMClient
from training.preprocess import ROOT, file_sha256, load_dataset

REPORTS = ROOT / "reports"
ABSTAIN = "ABSTAIN"
ML_KINDS = ("tfidf_lr", "tfidf_svm", "minilm_lr")


def score(y: List[str], pred: List[str], latencies: List[float], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Macro metrics average only over classes present in the evaluated truth labels (listed in classes_in_test)."""
    y, pred = np.array(y), np.array(pred)
    labs = [c for c in CATEGORIES if c in set(y)]
    acc = pred != ABSTAIN
    out: Dict[str, Any] = {"n": int(len(y)), "classes_in_test": labs, "coverage": float(acc.mean()), "abstention_rate": float(1 - acc.mean()),
                           "overall_correct_rate": float((y == pred).mean())}
    if acc.any():
        ya, pa = y[acc], pred[acc]
        p, r, f, _ = precision_recall_fscore_support(ya, pa, labels=labs, average="macro", zero_division=0)
        out.update({"accuracy_on_accepted": float((ya == pa).mean()), "precision_macro": float(p), "recall_macro": float(r), "macro_f1": float(f),
                    "weighted_f1": float(f1_score(ya, pa, labels=labs, average="weighted", zero_division=0))})
    out["macro_f1_overall_abstain_wrong"] = float(f1_score(y, np.where(acc, pred, "_"), labels=labs, average="macro", zero_division=0))
    out["mean_latency_ms"] = float(np.mean(latencies)) if latencies else None
    out["p95_latency_ms"] = float(np.percentile(latencies, 95)) if latencies else None
    out.update(extra or {})
    return out


def detail(y: List[str], pred: List[str], tag: str) -> Dict[str, Any]:
    keep = [i for i, p in enumerate(pred) if p != ABSTAIN]
    if not keep:
        return {}
    ya, pa = [y[i] for i in keep], [pred[i] for i in keep]
    labs = [c for c in CATEGORIES if c in set(y)]
    rep = classification_report(ya, pa, labels=labs, output_dict=True, zero_division=0)
    cm = confusion_matrix(ya, pa, labels=CATEGORIES)
    pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES).to_csv(REPORTS / f"confusion_{tag}.csv")
    return {"per_class": {k: {m: round(v[m], 4) for m in ("precision", "recall", "f1-score", "support")} for k, v in rep.items() if k in labs},
            "confusion_matrix_file": f"reports/confusion_{tag}.csv", "confusion_labels": CATEGORIES}


def run_ml_only(bundle: TransformerLogClassifier, df: pd.DataFrame) -> tuple[List[str], List[float]]:
    t0 = time.perf_counter()
    preds = bundle.predict(df.log_message.tolist())
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(df))
    return [p.label for p in preds], [ms] * len(df)


def evaluate_set(df: pd.DataFrame, run_dir: Path, settings: Settings, llm: LLMClient, meta: Dict[str, Any], tag: str, with_llm: bool, llm_max: int) -> Dict[str, Any]:
    """All methods on one test set with one model run."""
    y = df.target_label.tolist()
    res: Dict[str, Any] = {}
    rx = RegexClassifier()
    t0 = time.perf_counter()
    hits = [rx.classify(m) for m in df.log_message]
    lat = (time.perf_counter() - t0) * 1000 / len(df)
    res["regex_only"] = score(y, [h[0] if h else ABSTAIN for h in hits], [lat] * len(df), {**meta, "classifier": "regex rules", "embedding_backend": None})
    report = json.loads((run_dir / "training_report.json").read_text()) if (run_dir / "training_report.json").exists() else {}
    loaded: Dict[str, TransformerLogClassifier] = {}
    for kind in ML_KINDS:
        info = report.get("models", {}).get(kind, {"status": "missing"})
        clf = TransformerLogClassifier(settings)
        if info.get("status") == "trained" and clf.load(run_dir / f"{kind}.joblib"):
            pred, lats = run_ml_only(clf, df)
            loaded[kind] = clf
            res[kind] = score(y, pred, lats, {**meta, "classifier": kind, "embedding_backend": clf.describe()["embedding_backend"], "calibrated": clf.bundle.get("calibrated"),
                                              "training_run": run_dir.name, "model_version": clf.version})
            res[kind]["detail"] = detail(y, pred, f"{tag}_{kind}")
        else:
            res[kind] = {"status": "pending", "reason": info.get("reason") or clf.load_error or "model not trained", **meta, "classifier": kind}
    llm_only = LLMLogClassifier(llm)
    if with_llm and llm_only.available:
        sub = df.sample(min(llm_max, len(df)), random_state=1)
        calls0, preds, lats = llm.calls, [], []
        for m in sub.log_message:
            t = time.perf_counter()
            try:
                preds.append(llm_only.classify(m)[0].category)
            except Exception:
                preds.append(ABSTAIN)
            lats.append((time.perf_counter() - t) * 1000)
        res["llm_only"] = score(sub.target_label.tolist(), preds, lats, {**meta, "classifier": f"groq:{settings.groq_model}", "sample_size": int(len(sub)), "api_calls": llm.calls - calls0,
                                                                          "approx_tokens": llm.tokens_in + llm.tokens_out})
    else:
        res["llm_only"] = {"status": "pending", "reason": llm.status()["reason_disabled"] or "live LLM evaluation not requested", **meta}
    best = next((k for k in report.get("ranking_by_validation_macro_f1", []) if k in loaded), None)
    if best:
        logs = [LogIn(message=m, source=s) for m, s in zip(df.log_message, df.source)]
        for strat in ("reference", "enhanced"):
            h = HybridClassifier(rx, loaded[best], LLMLogClassifier(llm) if with_llm else None, settings.ml_confidence_threshold, settings.legacy_sources)
            c0, t = llm.calls, time.perf_counter()
            if with_llm:
                logs_run, idx = logs[:llm_max * 3], slice(0, llm_max * 3)
            else:
                logs_run, idx = logs, slice(None)
            out = h.classify_batch(logs_run, strat)
            wall = (time.perf_counter() - t) * 1000 / len(out)
            pred = [r.category if r.method != "abstain" else ABSTAIN for r in out]
            methods = pd.Series([r.method for r in out]).value_counts().to_dict()
            name = f"hybrid_{strat}" + ("_with_llm" if with_llm else "_local_no_llm")
            res[name] = score(y[idx], pred, [r.latency_ms for r in out], {
                **meta, "classifier": f"regex -> {best} -> " + (f"groq:{settings.groq_model}" if with_llm else "abstain"), "embedding_backend": loaded[best].describe()["embedding_backend"],
                "confidence_threshold": h.reference_threshold if strat == "reference" else h.threshold, "method_counts": methods, "llm_fallback_rate": methods.get("llm", 0) / len(out),
                "llm_api_calls": llm.calls - c0, "wall_ms_per_log": wall, "n_evaluated": len(out)})
            res[name]["detail"] = detail(y[idx], pred, f"{tag}_{name}")
            if strat == "enhanced":
                wrong = pd.DataFrame({"log_message": df.log_message.iloc[idx], "true": y[idx], "pred": [r.category for r in out], "method": [r.method for r in out]})
                wrong[(wrong.method != "abstain") & (wrong.true != wrong.pred)].head(100).to_csv(REPORTS / f"misclassified_{tag}.csv", index=False)
    else:
        res["hybrid_enhanced"] = {"status": "pending", "reason": "no trained ML model could be loaded", **meta}
    return res


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/processed/independent_test_logs.csv", help="independent real-world test set")
    ap.add_argument("--synthetic-run", default="synthetic")
    ap.add_argument("--combined-run", default="combined")
    ap.add_argument("--experiments", default="1,2,3,4")
    ap.add_argument("--llm-max", type=int, default=300, help="cap on LLM calls per live experiment")
    ap.add_argument("--provisional", action="store_true", help="independent set carries UNREVIEWED labels (smoke test only)")
    ap.add_argument("--output", default="evaluation_results.json")
    a = ap.parse_args(argv)
    settings = get_settings()
    REPORTS.mkdir(exist_ok=True)
    llm = LLMClient(settings)
    todo = {int(x) for x in a.experiments.split(",")}
    prefix = "provisional_" if a.provisional else ""
    ind_path = ROOT / a.dataset if not Path(a.dataset).is_absolute() else Path(a.dataset)
    label_status = "PROVISIONAL unreviewed heuristic labels - not verified" if a.provisional else "human-reviewed (approved) labels"
    ind = load_dataset(ind_path) if ind_path.exists() and ind_path.stat().st_size > 0 else pd.DataFrame()
    results: Dict[str, Any] = {"label_status_independent_set": label_status, "llm": llm.status(), "settings": {"threshold_override": settings.ml_confidence_threshold},
                               "note": "Synthetic results measure generalisation to unseen template families of synthetic data only."}

    def pending(reason: str) -> Dict[str, Any]:
        return {"status": "pending", "reason": reason}

    syn_dir, comb_dir = ROOT / "models" / a.synthetic_run, ROOT / "models" / a.combined_run
    if 1 in todo:
        sp = ROOT / "data" / "processed" / "splits" / a.synthetic_run / "test.csv"
        if sp.exists() and syn_dir.exists():
            df = load_dataset(sp)
            meta = {"dataset": str(sp.relative_to(ROOT)), "dataset_sha256": file_sha256(sp), "label_status": "synthetic generated labels", "test_kind": "held-out synthetic templates"}
            results["E1_synthetic_to_synthetic"] = evaluate_set(df, syn_dir, settings, llm, meta, prefix + "E1", False, a.llm_max)
        else:
            results["E1_synthetic_to_synthetic"] = pending("run: python -m training.train --dataset data/processed/synthetic_logs.csv")
    ind_meta = {"dataset": str(ind_path.name), "label_status": label_status, "test_kind": "independent real-world (LogHub-2k) held-out template groups"}
    if len(ind):
        ind_meta["dataset_sha256"] = file_sha256(ind_path)
    reason = None if len(ind) else "independent_test_logs.csv has no human-approved rows: review data/labels/template_mapping.csv and rerun --merge-reviewed"
    for exp, key, run_dir in ((2, "E2_synthetic_to_real", syn_dir), (3, "E3_combined_to_real", comb_dir)):
        if exp in todo:
            if reason:
                results[key] = pending(reason)
            elif not run_dir.exists():
                results[key] = pending(f"model run {run_dir.name} not trained: python -m training.train --dataset ...")
            else:
                results[key] = evaluate_set(ind, run_dir, settings, llm, ind_meta, prefix + key.split("_")[0], False, a.llm_max)
    if 4 in todo:
        if reason:
            results["E4_hybrid_live_llm_to_real"] = pending(reason)
        elif not llm.enabled:
            results["E4_hybrid_live_llm_to_real"] = pending(f"live LLM not configured: {llm.status()['reason_disabled']}. Set APP_MODE=live, GROQ_API_KEY, GROQ_MODEL")
        else:
            results["E4_hybrid_live_llm_to_real"] = evaluate_set(ind, comb_dir if comb_dir.exists() else syn_dir, settings, llm, ind_meta, prefix + "E4", True, a.llm_max)
    (REPORTS / a.output).write_text(json.dumps(results, indent=2, default=float))
    rows = []
    for exp, block in results.items():
        if not exp.startswith("E") or "status" in block:
            continue
        for m, v in block.items():
            if isinstance(v, dict) and "coverage" in v:
                rows.append({"experiment": exp, "method": m, **{k: v.get(k) for k in ("classifier", "embedding_backend", "label_status", "n", "coverage", "accuracy_on_accepted", "overall_correct_rate",
                                                                                      "abstention_rate", "precision_macro", "recall_macro", "macro_f1", "weighted_f1", "llm_fallback_rate", "mean_latency_ms")}})
    pd.DataFrame(rows).to_csv(REPORTS / "evaluation_summary.csv", index=False)
    for exp, block in results.items():
        if exp.startswith("E"):
            print("==", exp, block.get("status", ""), block.get("reason", ""))
            for m, v in (block.items() if "status" not in block else []):
                if isinstance(v, dict) and "coverage" in v:
                    print(f"  {m:28s} n={v['n']:5d} cov={v['coverage']:.3f} acc_acc={v.get('accuracy_on_accepted', float('nan')):.3f} macroF1={v.get('macro_f1', float('nan')):.3f} overall={v['overall_correct_rate']:.3f}")
                elif isinstance(v, dict) and v.get("status") == "pending":
                    print(f"  {m:28s} PENDING: {str(v.get('reason'))[:90]}")


if __name__ == "__main__":
    main()
