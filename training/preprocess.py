"""Dataset loading, cleaning, template grouping and persisted grouped splits."""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import Dict

import pandas as pd

from backend.classifiers.taxonomy import CATEGORIES
from backend.services.text import normalize_for_model, template_of

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_EMAIL = re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.\-]+\b")


def mask_private(text: str) -> str:
    """Privacy masking applied to imported real-world logs (IPv4 addresses and e-mail addresses)."""
    return _EMAIL.sub("<EMAIL>", _IPV4.sub("<IP>", str(text)))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(path: Path | str) -> pd.DataFrame:
    """Load a dataset in the project schema; missing provenance columns get safe defaults, invalid rows are dropped."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])  # literal log text such as "N/A" or "null" must not become NaN
    for col, default in (("provenance", "synthetic"), ("label_review_status", "synthetic_generated"), ("rare_template", False)):
        if col not in df:
            df[col] = default
    df = df.dropna(subset=["log_message", "target_label", "template_id"])
    df = df[df.target_label.isin(CATEGORIES)].copy()
    df["log_message"] = df.log_message.astype(str).str.strip()
    df = df[df.log_message != ""].reset_index(drop=True)
    df["text"] = df.log_message.map(normalize_for_model)
    return df


def group_ids(df: pd.DataFrame) -> pd.Series:
    """Group key per row: connected components of rows sharing a template_id OR a masked message template.
    Source-prefixed template ids avoid collisions; the masked-template link stops near-duplicates of different
    event ids (or synthetic/real overlaps) from landing on both sides of a split."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tid, msg in zip(df.template_id, df.log_message):
        a, b = find(f"id:{tid}"), find(f"tpl:{template_of(msg)}")
        parent[a] = b
    return df.template_id.map(lambda t: find(f"id:{t}")).rename("group")


def assign_groups(df: pd.DataFrame, seed: int, fractions: Dict[str, float]) -> Dict[str, str]:
    """Deterministic, category-stratified assignment of whole groups to partitions (remainder = 'train')."""
    g = group_ids(df)
    major = df.assign(group=g).groupby("group").target_label.agg(lambda s: s.value_counts().idxmax())
    rng = random.Random(seed)
    assign: Dict[str, str] = {}
    for cat in sorted(major.unique()):
        groups = sorted(major[major == cat].index)
        rng.shuffle(groups)
        cursor = 0
        for part, frac in fractions.items():
            n = round(len(groups) * frac)
            n = max(1, n) if len(groups) >= 3 and frac > 0 else n
            for gid in groups[cursor:cursor + n]:
                assign[gid] = part
            cursor += n
        for gid in groups[cursor:]:
            assign[gid] = "train"
    return assign


def grouped_split(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.2, test_frac: float = 0.2) -> Dict[str, pd.DataFrame]:
    assign = assign_groups(df, seed, {"test": test_frac, "val": val_frac})
    part = group_ids(df).map(assign)
    out = {k: df[part == k].reset_index(drop=True) for k in ("train", "val", "test")}
    assert not leakage_report(out)["any_overlap"], "template leakage between splits"
    return out


def leakage_report(splits: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    ids = {k: set(v.template_id) for k, v in splits.items() if len(v)}
    tpl = {k: set(v.log_message.map(template_of)) for k, v in splits.items() if len(v)}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    rep = {f"{a}_{b}_template_id_overlap": len(ids.get(a, set()) & ids.get(b, set())) for a, b in pairs}
    rep.update({f"{a}_{b}_masked_template_overlap": len(tpl.get(a, set()) & tpl.get(b, set())) for a, b in pairs})
    rep["any_overlap"] = any(v for k, v in rep.items())
    return rep


def save_splits(splits: Dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.drop(columns=["text"], errors="ignore").to_csv(directory / f"{name}.csv", index=False)


def eda(df: pd.DataFrame) -> Dict[str, object]:
    counts = df.target_label.value_counts()
    return {"rows": int(len(df)), "templates": int(df.template_id.nunique()), "class_counts": {k: int(v) for k, v in counts.items()},
            "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 2) if len(counts) else None,
            "by_provenance": {k: int(v) for k, v in df.provenance.value_counts().items()},
            "by_label_review_status": {k: int(v) for k, v in df.label_review_status.value_counts().items()},
            "by_source": {k: int(v) for k, v in df.source.value_counts().items()},
            "classes_missing": [c for c in CATEGORIES if c not in set(df.target_label)]}
