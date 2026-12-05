import json
import random

import pandas as pd
import pytest

from backend.classifiers.taxonomy import CATEGORIES
from backend.services.text import template_of
from training import prepare_dataset as pdset
from training.generate_dataset import build
from training.preprocess import group_ids, grouped_split, leakage_report, load_dataset, mask_private, save_splits

FAKE = {  # invented log lines in the shape of LogHub structured files (NOT LogHub data)
    "Apache": ["workerEnv init ok /etc/conf/w{n}.properties", "mod_jk child workerEnv in error state {n}", "Directory index forbidden by rule: /var/www/{n}/"],
    "Linux": ["session opened for user cyrus{n} by (uid=0)", "authentication failure; logname= uid=0 euid=0 rhost={ip}", "klogd startup succeeded {n}"],
    "OpenSSH": ["Accepted password for user{n} from {ip} port {n} ssh2", "Failed password for invalid user u{n} from {ip} port {n} ssh2", "Connection closed by {ip} [preauth]"],
    "HDFS": ["Receiving block blk_{n} src: /{ip}:50010 dest: /{ip}:50010", "Exception in receiveBlock for block blk_{n} java.io.IOException", "Verification succeeded for blk_{n}"],
}


def write_fake_loghub(raw, per_template=25):
    rng = random.Random(1)
    for src, tpls in FAKE.items():
        (raw / src).mkdir(parents=True, exist_ok=True)
        rows = []
        for i, t in enumerate(tpls):
            for _ in range(per_template):
                rows.append({"LineId": len(rows) + 1, "Content": t.format(n=rng.randint(1000, 99999), ip=f"10.{rng.randint(0, 9)}.{rng.randint(0, 9)}.{rng.randint(1, 250)}"),
                             "EventId": f"E{i + 1}", "EventTemplate": tpls[i]})
        rows.append({"LineId": 0, "Content": "", "EventId": "E1", "EventTemplate": tpls[0]})
        rows.append({"LineId": 0, "Content": "orphan line", "EventId": "E99", "EventTemplate": "x"})
        rows.append(dict(rows[0]))
        pd.DataFrame(rows).to_csv(raw / src / f"{src}_2k.log_structured.csv", index=False)
        pd.DataFrame({"EventId": [f"E{i + 1}" for i in range(len(tpls))], "EventTemplate": tpls}).to_csv(raw / src / f"{src}_2k.log_templates.csv", index=False)


@pytest.fixture
def ds(tmp_path, monkeypatch):
    raw, proc = tmp_path / "raw", tmp_path / "processed"
    proc.mkdir()
    write_fake_loghub(raw)
    build(per_template=6).to_csv(proc / "synthetic_logs.csv", index=False)
    monkeypatch.setattr(pdset, "RAW", raw)
    monkeypatch.setattr(pdset, "LABELS", tmp_path / "labels" / "template_mapping.csv")
    monkeypatch.setattr(pdset, "PROCESSED", proc)
    return pdset, proc


def approve_all(path):
    m = pd.read_csv(path, dtype=str, keep_default_na=False)
    ok = m.suggested_category != ""
    m.loc[ok, "reviewed_category"] = m.loc[ok, "suggested_category"]
    m.loc[ok, "review_status"] = "approved"
    m.to_csv(path, index=False)
    return m


def test_download_uses_official_urls_and_writes_manifest(tmp_path, monkeypatch):
    seen = []

    class Resp:
        def __init__(self, data):
            self.data = data
        def read(self):
            return self.data
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_open(url, timeout=0):
        seen.append(url)
        return Resp(b"EventId,EventTemplate\nE1,hello <*>\n")

    monkeypatch.setattr(pdset, "RAW", tmp_path / "raw")
    monkeypatch.setattr(pdset.urllib.request, "urlopen", fake_open)
    pdset.download()
    assert len(seen) == 8 and all(u.startswith("https://raw.githubusercontent.com/logpai/loghub/master/") for u in seen)
    assert {u.split("/")[-2] for u in seen} == set(pdset.SOURCES) and any(u.endswith("Linux_2k.log_templates.csv") for u in seen)
    man = json.loads((tmp_path / "raw" / "MANIFEST.json").read_text())
    assert len(man["files"]) == 8 and "ATTRIBUTION.md" in {p.name for p in (tmp_path / "raw").iterdir()}


def test_download_failure_exits_with_manual_instructions(tmp_path, monkeypatch):
    def boom(url, timeout=0):
        raise pdset.urllib.error.URLError("offline")

    monkeypatch.setattr(pdset, "RAW", tmp_path / "raw")
    monkeypatch.setattr(pdset.urllib.request, "urlopen", boom)
    monkeypatch.setattr(pdset.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit) as e:
        pdset.download()
    assert "manually" in str(e.value)


def test_template_mapping_is_unreviewed_masked_and_preserves_reviews(ds):
    p, proc = ds
    p.build_mapping()
    m = pd.read_csv(p.LABELS, dtype=str, keep_default_na=False)
    assert list(m.columns[:8]) == ["source", "event_id", "event_template", "representative_log", "occurrences", "suggested_category", "reviewed_category", "review_status"]
    assert (m.review_status == "unreviewed").all() and (m.reviewed_category == "").all()
    assert set(m.suggested_category) <= set(CATEGORIES) | {""} and (m.suggested_category != "").any()
    assert not m.representative_log.str.contains(r"\d+\.\d+\.\d+\.\d+").any()
    m.loc[0, ["reviewed_category", "review_status"]] = ["Security Alert", "approved"]
    m.to_csv(p.LABELS, index=False)
    p.build_mapping()
    again = pd.read_csv(p.LABELS, dtype=str, keep_default_na=False)
    assert again.loc[0, "review_status"] == "approved" and again.loc[0, "reviewed_category"] == "Security Alert"


def test_label_review_validation():
    base = dict(source="Apache", event_id="E1", event_template="t", representative_log="r", occurrences="3", suggested_category="", reviewed_category="", review_status="unreviewed")
    ok = pd.DataFrame([base])
    assert pdset.validate_mapping(ok) == []
    for patch, needle in [({"review_status": "approved"}, "approved rows need"), ({"review_status": "approved", "reviewed_category": "Nonsense"}, "approved rows need"),
                          ({"review_status": "done"}, "must be one of"), ({"reviewed_category": "Nonsense"}, "invalid reviewed_category")]:
        errs = pdset.validate_mapping(pd.DataFrame([{**base, **patch}]))
        assert errs and needle in errs[0]
    assert "duplicate" in pdset.validate_mapping(pd.DataFrame([base, base]))[0]


def test_unreviewed_labels_never_reach_verified_datasets(ds):
    p, proc = ds
    p.build_mapping()
    p.merge_reviewed(False, 42, 0.3, 50)
    assert len(pd.read_csv(proc / "independent_test_logs.csv")) == 0
    comb = pd.read_csv(proc / "combined_logs.csv")
    assert set(comb.provenance) == {"synthetic"}
    real = pd.read_csv(proc / "real_logs.csv", keep_default_na=False)
    assert set(real.label_review_status) == {"unreviewed"} and (real.target_label == "").all()


def test_merge_reviewed_schema_prefixes_and_no_leakage(ds):
    p, proc = ds
    p.build_mapping()
    approve_all(p.LABELS)
    p.merge_reviewed(False, 42, 0.4, 50)
    cols = ["source", "log_message", "target_label", "template_id", "rare_template", "provenance", "label_review_status"]
    comb, test = pd.read_csv(proc / "combined_logs.csv"), pd.read_csv(proc / "independent_test_logs.csv")
    assert list(comb.columns) == cols and list(test.columns) == cols and len(test) > 0
    assert (test.label_review_status == "approved").all() and set(test.target_label) <= set(CATEGORIES)
    assert test.template_id.str.contains(":").all() and test.template_id.str.split(":").str[0].isin([s.lower() for s in pdset.SOURCES]).all()
    real_in_comb = comb[comb.provenance.str.startswith("loghub")]
    assert not set(real_in_comb.template_id) & set(test.template_id)
    assert not set(comb.log_message.map(template_of)) & set(test.log_message.map(template_of))
    assert not real_in_comb.log_message.str.contains(r"\b10\.\d+\.\d+\.\d+\b").any()
    rep = json.loads((proc / "dataset_report.json").read_text())
    assert rep["candidate_records_before_cleaning"] == len(pd.read_csv(proc / "synthetic_logs.csv")) + 4 * (75 + 3)


def test_cleaning_counts(ds):
    p, _ = ds
    p.build_mapping()
    real, rep = p.clean_real(pd.read_csv(p.LABELS, dtype=str, keep_default_na=False), False, 42, 10)
    r = rep["Apache"]
    assert r["dropped_missing"] == 1 and r["dropped_unknown_event"] == 1 and r["exact_duplicates_removed"] >= 1
    assert real.groupby("template_id").size().max() <= 10


def test_provisional_goes_to_separate_folder(ds):
    p, proc = ds
    p.build_mapping()
    p.merge_reviewed(True, 42, 0.4, 50)
    assert (proc / "provisional" / "independent_test_logs.csv").exists() and not (proc / "independent_test_logs.csv").exists()
    assert set(pd.read_csv(proc / "provisional" / "real_logs.csv", keep_default_na=False).label_review_status) <= {"provisional_unreviewed", "unreviewed"}


def test_privacy_masking():
    assert mask_private("from 192.168.1.5 by a@b.com") == "from <IP> by <EMAIL>"


def test_grouped_split_is_leak_free_stratified_and_reproducible(tmp_path):
    df = build(per_template=8)
    df = load_dataset(_write(df, tmp_path))
    a, b = grouped_split(df, 7), grouped_split(df, 7)
    assert all(a[k].log_message.tolist() == b[k].log_message.tolist() for k in a)
    assert not leakage_report(a)["any_overlap"]
    assert set(a["train"].target_label) == set(a["test"].target_label) == set(CATEGORIES)
    save_splits(a, tmp_path / "splits")
    assert len(pd.read_csv(tmp_path / "splits" / "test.csv")) == len(a["test"])


def test_group_ids_merge_ids_sharing_a_masked_template():
    df = pd.DataFrame({"template_id": ["a:E1", "b:E2", "c:E3"], "log_message": ["Failed login for user 11", "Failed login for user 22", "something else"]})
    g = group_ids(df)
    assert g[0] == g[1] and g[0] != g[2]


def _write(df, tmp_path):
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    return p
