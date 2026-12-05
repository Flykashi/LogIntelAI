"""Train and compare TF-IDF+LR, TF-IDF+LinearSVM and MiniLM+LR on grouped splits.

    python -m training.train --dataset data/processed/combined_logs.csv
    python -m training.train --dataset data/processed/synthetic_logs.csv --run-name synthetic

Hyper-parameters (C) are tuned on the validation split; probabilities are calibrated on one group-disjoint half of
validation and the confidence threshold is tuned on the other half. The test split is evaluated once at the end.
Each model is saved separately in models/<run-name>/. MiniLM is trained only with the genuine sentence-transformers model;
if it cannot be loaded the result is recorded as 'pending' - lexical fallback vectors are never substituted.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from backend.core.config import get_settings
from backend.rag.embeddings import EmbeddingCache, load_transformer, transformer_error
from training.preprocess import ROOT, assign_groups, eda, file_sha256, group_ids, grouped_split, leakage_report, load_dataset, save_splits

MODELS = ROOT / "models"
SPLITS = ROOT / "data" / "processed" / "splits"
GRID_C = [0.25, 1.0, 4.0, 16.0, 64.0]
KINDS = ["tfidf_lr", "tfidf_svm", "minilm_lr"]
THRESHOLDS = [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]


def tfidf_features() -> FeatureUnion:
    return FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                         ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))])


def make_estimator(kind: str, C: float, seed: int):
    if kind == "tfidf_lr":
        return Pipeline([("f", tfidf_features()), ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed))])
    if kind == "tfidf_svm":
        return Pipeline([("f", tfidf_features()), ("clf", LinearSVC(C=C / 8, class_weight="balanced", max_iter=5000, random_state=seed))])
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)


def ece(y_true, proba, classes, bins: int = 10) -> float:
    conf, pred = proba.max(1), np.array(classes)[proba.argmax(1)]
    ok = (pred == np.asarray(y_true)).astype(float)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(total)


def scores(y, pred, labels) -> Dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "precision_macro": float(p), "recall_macro": float(r), "macro_f1": float(f),
            "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0))}


def pick_threshold(y, proba, classes, target: float) -> Dict[str, Any]:
    pred, conf = np.array(classes)[proba.argmax(1)], proba.max(1)
    curve = []
    for t in THRESHOLDS:
        m = conf >= t
        curve.append({"threshold": t, "coverage": float(m.mean()), "accuracy_on_accepted": float((pred[m] == np.asarray(y)[m]).mean()) if m.any() else None})
    ok = [c for c in curve if c["accuracy_on_accepted"] is not None and c["accuracy_on_accepted"] >= target and c["coverage"] >= 0.3]
    chosen = ok[0]["threshold"] if ok else THRESHOLDS[-1]
    return {"recommended_threshold": chosen, "target_accepted_accuracy": target, "target_met": bool(ok), "curve": curve}


def feature_fn(kind: str, cache: Optional[EmbeddingCache]):
    return (lambda texts: cache.encode(list(texts))) if kind == "minilm_lr" else (lambda texts: list(texts))


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-name", help="models/<run-name>/ (default: dataset file name without _logs)")
    ap.add_argument("--models", default=",".join(KINDS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-accepted-accuracy", type=float, default=0.90)
    a = ap.parse_args(argv)
    np.random.seed(a.seed)
    path = Path(a.dataset) if Path(a.dataset).is_absolute() else ROOT / a.dataset
    run = a.run_name or path.stem.replace("_logs", "")
    out_dir = MODELS / run
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = get_settings()

    df = load_dataset(path)
    sp = grouped_split(df, a.seed)
    save_splits(sp, SPLITS / run)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    classes = sorted(df.target_label.unique())
    half = assign_groups(va, a.seed, {"thr": 0.5})
    is_thr = group_ids(va).map(half).eq("thr").to_numpy()
    cal_part, thr_part = va[~is_thr], va[is_thr]
    print(f"dataset={path.name} rows={len(df)} train/val/test={len(tr)}/{len(va)}/{len(te)} classes={len(classes)}")

    transformer = load_transformer(settings) if "minilm_lr" in a.models else None
    cache = EmbeddingCache(transformer, settings.embedding_cache_path) if transformer else None
    report: Dict[str, Any] = {"run": run, "dataset": path.name, "dataset_sha256": file_sha256(path),
                              "seed": a.seed, "trained_at": datetime.now(timezone.utc).isoformat(), "split_sizes": {k: len(v) for k, v in sp.items()},
                              "split_leakage": leakage_report(sp), "data_summary": eda(df), "models": {},
                              "embedding": {"model": settings.embedding_model, "genuine_transformer": transformer is not None,
                                            "backend": transformer.name if transformer else None, "unavailable_reason": None if transformer else transformer_error(settings)}}
    for kind in [k for k in a.models.split(",") if k]:
        if kind == "minilm_lr" and transformer is None:
            report["models"][kind] = {"status": "pending", "reason": transformer_error(settings) or "sentence-transformers not installed",
                                      "how_to_train": "pip install torch sentence-transformers  (internet needed once for the model download), then rerun this command"}
            print(f"[{kind}] PENDING - genuine transformer unavailable: {report['models'][kind]['reason']}")
            continue
        feats = feature_fn(kind, cache)
        Xtr, Xva = feats(tr.text), feats(va.text)
        best = None
        for C in GRID_C:
            t0 = time.perf_counter()
            est = make_estimator(kind, C, a.seed).fit(Xtr, tr.target_label)
            f1 = f1_score(va.target_label, est.predict(Xva), labels=classes, average="macro", zero_division=0)
            if best is None or f1 > best["val_macro_f1"]:
                best = {"C": C, "val_macro_f1": float(f1), "fit_seconds": time.perf_counter() - t0, "est": est}
        est = best["est"]
        try:
            model = CalibratedClassifierCV(FrozenEstimator(est), method="sigmoid").fit(feats(cal_part.text), cal_part.target_label)
            calibrated = True
        except ValueError as exc:
            print(f"[{kind}] calibration skipped: {exc}")
            model, calibrated = est, hasattr(est, "predict_proba")
        if not hasattr(model, "predict_proba"):
            raise RuntimeError(f"{kind} cannot output probabilities")
        cls = list(model.classes_)
        thr = pick_threshold(thr_part.target_label, model.predict_proba(feats(thr_part.text)), cls, a.target_accepted_accuracy)
        t1 = time.perf_counter()
        P = model.predict_proba(feats(te.text))
        lat = (time.perf_counter() - t1) * 1000 / len(te)
        Pv = model.predict_proba(Xva)
        entry = {"status": "trained", "C": best["C"], "calibrated": calibrated, "calibration": "sigmoid on group-disjoint half of validation" if calibrated else "none",
                 "val": scores(va.target_label, np.array(cls)[Pv.argmax(1)], classes), "val_macro_f1_for_selection": best["val_macro_f1"],
                 "test": scores(te.target_label, np.array(cls)[P.argmax(1)], classes), "test_ece": ece(te.target_label, P, cls),
                 "threshold": thr, "test_latency_ms_per_log": lat, "fit_seconds": best["fit_seconds"]}
        version = f"{run}-{kind}-C{best['C']}-s{a.seed}-{datetime.now(timezone.utc):%Y%m%d%H%M}"
        joblib.dump({"kind": kind, "classes": cls, "pipeline": model, "version": version, "trained_at": report["trained_at"], "seed": a.seed,
                     "calibrated": calibrated, "embedder_name": transformer.name if kind == "minilm_lr" else None,
                     "embedding_kind": "transformer" if kind == "minilm_lr" else "none", "training_rows": len(tr), "dataset_sha256": report["dataset_sha256"],
                     "hyperparameters": {"C": best["C"]}, "recommended_threshold": thr["recommended_threshold"]}, out_dir / f"{kind}.joblib", compress=3)
        entry["version"] = version
        report["models"][kind] = entry
        print(f"[{kind}] C={best['C']} val_macroF1={best['val_macro_f1']:.3f} test_acc={entry['test']['accuracy']:.3f} test_macroF1={entry['test']['macro_f1']:.3f} "
              f"ECE={entry['test_ece']:.3f} threshold={thr['recommended_threshold']}")
    trained = [k for k, v in report["models"].items() if v["status"] == "trained"]
    report["ranking_by_validation_macro_f1"] = sorted(trained, key=lambda k: (-report["models"][k]["val_macro_f1_for_selection"], report["models"][k]["test_latency_ms_per_log"]))
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2, default=float))
    reg = MODELS / "model_registry.json"
    hist = json.loads(reg.read_text()) if reg.exists() else []
    hist += [{"version": report["models"][k]["version"], "run": run, "model": k, "val_macro_f1": report["models"][k]["val_macro_f1_for_selection"],
              "embedding": report["models"][k] and (transformer.name if k == "minilm_lr" else "none"), "trained_at": report["trained_at"]} for k in trained]
    reg.write_text(json.dumps(hist, indent=2))
    print("ranking (validation macro-F1):", report["ranking_by_validation_macro_f1"], "| transformer genuine:", transformer is not None)


if __name__ == "__main__":
    main()
