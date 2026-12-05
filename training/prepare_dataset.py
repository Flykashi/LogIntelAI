"""LogHub-2k import, template mapping, reviewed-label merge.

    python -m training.prepare_dataset --download            fetch the official LogHub-2k files (Apache, Linux, OpenSSH, HDFS)
    python -m training.prepare_dataset --build-mapping       write data/labels/template_mapping.csv (suggestions only, all 'unreviewed')
    python -m training.prepare_dataset --merge-reviewed      build real_logs / combined_logs / independent_test_logs from APPROVED rows only
    python -m training.prepare_dataset --merge-reviewed --provisional   smoke-test only: use unreviewed suggestions (written to data/processed/provisional/)

LogHub: https://github.com/logpai/loghub (research/academic use; cite the LogHub papers). Raw files are downloaded locally and are
not redistributed with this repository. EventId / anomaly labels are never used as targets: categories come from the
human-reviewed mapping only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from backend.classifiers.taxonomy import CATEGORIES
from backend.services.text import template_of
from training.preprocess import PROCESSED, ROOT, assign_groups, eda, group_ids, load_dataset, mask_private

SOURCES = ["Apache", "Linux", "OpenSSH", "HDFS"]
RAW = ROOT / "data" / "raw" / "loghub"
LABELS = ROOT / "data" / "labels" / "template_mapping.csv"
URL_BASES = ["https://raw.githubusercontent.com/logpai/loghub/master/{n}/{n}_2k.log_{kind}.csv",
             "https://raw.githubusercontent.com/logpai/logparser/main/data/loghub_2k/{n}/{n}_2k.log_{kind}.csv"]
MAPPING_COLUMNS = ["source", "event_id", "event_template", "representative_log", "occurrences", "suggested_category", "reviewed_category",
                   "review_status", "extra_examples"]
REVIEW_STATUSES = {"unreviewed", "approved", "rejected"}

SUGGESTION_RULES: List[Tuple[str, str]] = [  # ordered; first match wins. Heuristics only - a human must approve.
    (r"authentication failure|failed password|invalid user|illegal user|break-in|user unknown|not allowed|denied|unauthori[sz]ed|forbidden|"
     r"reverse mapping checking|did not receive identification|bad protocol|failed publickey|attack", "Security Alert"),
    (r"deprecat|obsolete", "Deprecation Warning"),
    (r"\b(get|post|put|delete|head)\b.*http|status(?: code)?:? ?[1-5]\d\d", "HTTP Status"),
    (r"out of memory|no space left|too many open files|exhaust|threshold|swap|disk full", "Resource Usage"),
    (r"accepted (password|publickey)|session (opened|closed) for user|logged (in|out)|\blogin\b|ftp session", "User Action"),
    (r"error|exception|fail(ed|ure)?|fatal|abnormal|cannot|can't|unable|refused|timed out|timeout|crash|panic|abort|killed", "System Error"),
    (r"start(ed|up|ing)|succeeded|completed|terminating|initiali[sz]|init\(\)|found child|served block|receiving block|received block|"
     r"deleting block|allocateblock|addstoredblock|blockmap|verification succeeded|replicate|removing block|booting|loaded|registered|"
     r"mounted|listening|\bok\b|available", "System Notification"),
]


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def download(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in SOURCES:
        (RAW / name).mkdir(exist_ok=True)
        for kind in ("structured", "templates"):
            dest = RAW / name / f"{name}_2k.log_{kind}.csv"
            if dest.exists() and not force:
                print(f"  exists  {rel(dest)}")
            else:
                last = None
                for tpl in URL_BASES:
                    url = tpl.format(n=name, kind=kind)
                    for attempt in range(3):
                        try:
                            with urllib.request.urlopen(url, timeout=60) as r:
                                data = r.read()
                            dest.write_bytes(data)
                            print(f"  fetched {url}")
                            last = None
                            break
                        except (urllib.error.URLError, TimeoutError) as exc:
                            last = exc
                            time.sleep(1.5 * (attempt + 1))
                    if last is None:
                        break
                if last is not None:
                    sys.exit(f"ERROR: could not download {name} {kind}: {last}. Download manually from https://github.com/logpai/loghub into {dest.parent}")
            rows = len(pd.read_csv(dest))
            manifest.append({"source": name, "file": dest.name, "rows": rows, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
    (RAW / "MANIFEST.json").write_text(json.dumps({"retrieved_utc": datetime.now(timezone.utc).isoformat(), "origin": "https://github.com/logpai/loghub",
                                                    "files": manifest}, indent=2))
    (RAW / "ATTRIBUTION.md").write_text("LogHub (https://github.com/logpai/loghub): freely available for research or academic work. Cite the LogHub papers "
                                        "(see the repository CITATION file). Do not redistribute these files from this project.\n")
    for m in manifest:
        print(f"  {m['source']:8s} {m['file']:34s} {m['rows']:5d} rows")


def read_source(name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    s, t = RAW / name / f"{name}_2k.log_structured.csv", RAW / name / f"{name}_2k.log_templates.csv"
    if not s.exists() or not t.exists():
        sys.exit(f"Missing LogHub files for {name}. Run: python -m training.prepare_dataset --download")
    return pd.read_csv(s, dtype=str, keep_default_na=False), pd.read_csv(t, dtype=str, keep_default_na=False)


def suggest(template: str) -> str:
    t = template.lower()
    for pat, cat in SUGGESTION_RULES:
        if re.search(pat, t):
            return cat
    return ""


def build_mapping() -> None:
    """Create/refresh the mapping. Existing human review fields are preserved."""
    old = pd.read_csv(LABELS, dtype=str, keep_default_na=False) if LABELS.exists() else pd.DataFrame(columns=MAPPING_COLUMNS)
    reviewed = {(r.source, r.event_id): (r.reviewed_category, r.review_status) for r in old.itertuples()}
    rows = []
    for name in SOURCES:
        logs, tmpl = read_source(name)
        for t in tmpl.itertuples():
            sub = logs[logs.EventId == t.EventId]
            if sub.empty:
                continue
            msgs = list(dict.fromkeys(mask_private(m) for m in sub.Content))
            pick = [msgs[0]] + [msgs[i] for i in (len(msgs) // 2, len(msgs) - 1) if i > 0 and msgs[i] != msgs[0]]
            cat, status = reviewed.get((name, t.EventId), ("", "unreviewed"))
            rows.append({"source": name, "event_id": t.EventId, "event_template": mask_private(t.EventTemplate), "representative_log": pick[0],
                         "occurrences": len(sub), "suggested_category": suggest(t.EventTemplate), "reviewed_category": cat, "review_status": status,
                         "extra_examples": " || ".join(dict.fromkeys(pick[1:3]))})
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=MAPPING_COLUMNS).to_csv(LABELS, index=False)
    df = pd.DataFrame(rows)
    print(f"wrote {rel(LABELS)}: {len(df)} templates ({df.occurrences.sum()} logs); suggestions for "
          f"{(df.suggested_category != '').sum()}/{len(df)}; approved so far: {(df.review_status == 'approved').sum()}")


def validate_mapping(df: pd.DataFrame) -> List[str]:
    errs = []
    if list(df.columns[:8]) != MAPPING_COLUMNS[:8]:
        errs.append(f"unexpected columns: {list(df.columns)}")
        return errs
    for r in df.itertuples():
        key = f"{r.source}/{r.event_id}"
        if r.review_status not in REVIEW_STATUSES:
            errs.append(f"{key}: review_status '{r.review_status}' must be one of {sorted(REVIEW_STATUSES)}")
        elif r.review_status == "approved" and r.reviewed_category not in CATEGORIES:
            errs.append(f"{key}: approved rows need reviewed_category in {CATEGORIES}, got '{r.reviewed_category}'")
        elif r.review_status != "approved" and r.reviewed_category and r.reviewed_category not in CATEGORIES:
            errs.append(f"{key}: invalid reviewed_category '{r.reviewed_category}'")
    if df.duplicated(["source", "event_id"]).any():
        errs.append("duplicate (source, event_id) rows")
    return errs


def clean_real(mapping: pd.DataFrame, provisional: bool, seed: int, max_per_template: int) -> Tuple[pd.DataFrame, Dict]:
    rep: Dict[str, Dict] = {}
    frames = []
    for name in SOURCES:
        logs, tmpl = read_source(name)
        m = mapping[mapping.source == name].set_index("event_id")
        r = {"raw_rows": len(logs)}
        logs = logs.assign(Content=logs.Content.str.strip())
        miss = logs.Content.eq("") | logs.EventId.eq("")
        r["dropped_missing"] = int(miss.sum())
        logs = logs[~miss]
        unk = ~logs.EventId.isin(tmpl.EventId)
        r["dropped_unknown_event"] = int(unk.sum())
        logs = logs[~unk]
        occ = logs.EventId.value_counts()
        out = pd.DataFrame({"source": name, "log_message": logs.Content.map(mask_private), "template_id": f"{name.lower()}:" + logs.EventId,
                            "rare_template": logs.EventId.map(lambda e: bool(occ.get(e, 0) < 10)), "event_id": logs.EventId})
        before = len(out)
        out = out.drop_duplicates(["source", "log_message"])
        r["exact_duplicates_removed"] = before - len(out)
        before = len(out)
        out = out.sample(frac=1.0, random_state=seed).groupby("template_id").head(max_per_template).sort_index()
        r["capped_per_template_removed"] = before - len(out)
        cat, status = [], []
        for e in out.event_id:
            row = m.loc[e] if e in m.index else None
            if row is not None and row.review_status == "approved":
                cat.append(row.reviewed_category); status.append("approved")
            elif row is not None and row.review_status == "rejected":
                cat.append(""); status.append("rejected")
            elif provisional and row is not None and row.suggested_category:
                cat.append(row.suggested_category); status.append("provisional_unreviewed")
            else:
                cat.append(""); status.append("unreviewed")
        out["target_label"], out["label_review_status"] = cat, status
        out["provenance"] = f"loghub_2k:{name}"
        r["final_rows"] = len(out)
        rep[name] = r
        frames.append(out.drop(columns="event_id"))
    return pd.concat(frames, ignore_index=True), rep


def merge_reviewed(provisional: bool, seed: int, test_fraction: float, max_per_template: int) -> None:
    if not LABELS.exists():
        sys.exit("Run --build-mapping first.")
    mapping = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    errs = validate_mapping(mapping)
    if errs:
        sys.exit("template_mapping.csv has errors:\n  " + "\n  ".join(errs[:30]))
    real, creport = clean_real(mapping, provisional, seed, max_per_template)
    out_dir = PROCESSED / ("provisional" if provisional else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["source", "log_message", "target_label", "template_id", "rare_template", "provenance", "label_review_status"]
    real[cols].to_csv(out_dir / "real_logs.csv", index=False)
    usable = real[real.label_review_status.isin(["approved", "provisional_unreviewed"])].reset_index(drop=True)
    syn = pd.read_csv(PROCESSED / "synthetic_logs.csv")
    syn = syn.assign(template_id="syn:" + syn.template_id.astype(str), provenance="synthetic", label_review_status="synthetic_generated")[cols]
    if usable.empty:
        test, train_real = usable, usable
        print("WARNING: no approved real labels yet -> independent_test_logs.csv is empty and combined_logs.csv contains synthetic data only.\n"
              "         Review data/labels/template_mapping.csv, then re-run --merge-reviewed.")
    else:
        assign = assign_groups(usable, seed, {"test": test_fraction})
        is_test = group_ids(usable).map(assign).eq("test")
        test, train_real = usable[is_test], usable[~is_test]
    combined = pd.concat([syn, train_real[cols]], ignore_index=True)
    leaked = combined.log_message.map(template_of).isin(set(test.log_message.map(template_of))) if len(test) else pd.Series(False, index=combined.index)
    combined = combined[~leaked]
    test[cols].to_csv(out_dir / "independent_test_logs.csv", index=False)
    combined.to_csv(out_dir / "combined_logs.csv", index=False)
    summary = {"seed": seed, "label_status": "PROVISIONAL (unreviewed heuristic suggestions - NOT verified)" if provisional else "human-approved only",
               "candidate_records_before_cleaning": int(len(syn) + sum(v["raw_rows"] for v in creport.values())),
               "synthetic_rows": int(len(syn)), "real_cleaning": creport, "real_rows_after_cleaning": int(len(real)),
               "real_status_counts": real.label_review_status.value_counts().to_dict(), "independent_test_rows": int(len(test)),
               "combined_rows": int(len(combined)), "combined_rows_removed_for_template_overlap_with_test": int(leaked.sum()), "combined": eda(load_dataset(out_dir / "combined_logs.csv")),
               "independent_test": eda(load_dataset(out_dir / "independent_test_logs.csv")) if len(test) else None,
               "independent_test_groups_held_out": sorted(set(group_ids(test)))[:50] if len(test) else []}
    (out_dir / "dataset_report.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ("label_status", "candidate_records_before_cleaning", "real_rows_after_cleaning", "real_status_counts",
                                              "independent_test_rows", "combined_rows")}, indent=1))
    for n, r in creport.items():
        print(f"  {n:8s} {r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    ap.add_argument("--build-mapping", action="store_true")
    ap.add_argument("--merge-reviewed", action="store_true")
    ap.add_argument("--provisional", action="store_true", help="use unreviewed suggestions (smoke tests only; output in data/processed/provisional/)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-fraction", type=float, default=0.3, help="fraction of real template groups reserved as the independent test set")
    ap.add_argument("--max-per-template", type=int, default=150)
    a = ap.parse_args()
    if not (a.download or a.build_mapping or a.merge_reviewed):
        ap.print_help()
        return
    if a.download:
        download(a.force)
        a.build_mapping = True  # keep template_mapping.csv in sync (existing reviews are preserved)
    if a.build_mapping:
        build_mapping()
    if a.merge_reviewed:
        merge_reviewed(a.provisional, a.seed, a.test_fraction, a.max_per_template)


if __name__ == "__main__":
    main()
