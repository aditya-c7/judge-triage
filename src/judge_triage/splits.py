"""Question-group splits with a held-out judge family.

Group definition: union-find over rows sharing (source, original_id) OR
sharing the normalised-question hash.  The text-hash union is the dedup
check: the same underlying question phrased identically across sources
must not straddle train/test either.

Split logic (deterministic, seed-hashed group order, greedy row-balanced):
  question groups -> train_q (60%) / dev_q (20%) / test_q (20%)
  train       : non-held-out judges on train_q groups
  dev         : non-held-out judges on dev_q groups (hyperparams/calibration)
  test_main   : non-held-out judges on test_q groups
  test_transfer: held-out judge family on test_q groups
                 (questions AND judge family both unseen in train/dev)
Rows of the held-out family on train_q/dev_q questions are labelled
'excluded_heldout_judge' and used for nothing except counting.
No question group appears in both {train,dev} and {test_main,test_transfer}.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .adapter import question_hash


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def compute_question_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``question_group`` (stable id = smallest row_id in the component)."""
    out = df.copy()
    out["question_hash"] = [question_hash(q) for q in out.get("question", [""] * len(out))]
    uf = _UnionFind(len(out))
    by_key: dict[str, int] = {}
    def link(key, i):
        if key in by_key:
            uf.union(by_key[key], i)
        else:
            by_key[key] = i
    for i, (_, r) in enumerate(out.iterrows()):
        src = str(r.get("source", "") or "").strip().lower()
        oid = str(r.get("original_id", "") or "").strip()
        if oid and oid not in ("nan", ""):
            link(f"src::{src}::{oid}", i)
        link(f"hash::{r['question_hash']}", i)
    comp_min_row: dict[int, str] = {}
    row_ids = [str(x) for x in out.get("row_id", [f"row-{i}" for i in range(len(out))])]
    groups = []
    for i in range(len(out)):
        root = uf.find(i)
        comp_min_row[root] = min(comp_min_row.get(root, row_ids[i]), row_ids[i])
        groups.append(root)
    out["question_group"] = [comp_min_row[g] for g in groups]
    return out


def _group_order(group_ids, seed: int):
    return sorted(group_ids, key=lambda g: hashlib.sha256(f"{seed}|{g}".encode()).hexdigest())


def assign_splits(df: pd.DataFrame, heldout_judge_family: str, seed: int = 42,
                  fractions=(0.60, 0.20, 0.20)) -> pd.DataFrame:
    """Add ``question_split`` and ``split`` columns. Requires question_group."""
    out = df.copy()
    if "question_group" not in out.columns:
        out = compute_question_groups(out)
    total = len(out)
    targets = {"train": fractions[0] * total, "dev": fractions[1] * total, "test": fractions[2] * total}
    counts = out.groupby("question_group").size()
    group_rows = counts.to_dict()
    assign: dict[str, str] = {}
    cur = {"train": 0, "dev": 0, "test": 0}
    for g in _group_order(list(group_rows), seed):
        # partition with the largest remaining deficit (deterministic)
        best = max(targets, key=lambda k: ((targets[k] - cur[k]) / max(1.0, targets[k]), -list(targets).index(k)))
        assign[g] = best
        cur[best] += group_rows[g]
    out["question_split"] = out["question_group"].map(assign)
    fam = out.get("judge_family", pd.Series([""] * len(out), index=out.index)).astype(str)
    held = fam == str(heldout_judge_family)
    def split_of(row, is_held):
        if is_held:
            return "test_transfer" if row == "test" else "excluded_heldout_judge"
        return {"train": "train", "dev": "dev", "test": "test_main"}[row]
    out["split"] = [split_of(qs, h) for qs, h in zip(out["question_split"], held)]
    return out


def split_report(df: pd.DataFrame) -> dict:
    counts = df["split"].value_counts().to_dict() if "split" in df.columns else {}
    report = {
        "rows": int(len(df)), "split_rows": {k: int(v) for k, v in counts.items()},
        "question_groups": int(df["question_group"].nunique()) if "question_group" in df else None,
        "excluded_heldout_judge_rows": int(counts.get("excluded_heldout_judge", 0)),
    }
    if "split" in df.columns and "question_group" in df.columns:
        train_dev_groups = set(df.loc[df["split"].isin(["train", "dev"]), "question_group"])
        test_groups = set(df.loc[df["split"].isin(["test_main", "test_transfer"]), "question_group"])
        report["train_dev_test_group_overlap"] = sorted(train_dev_groups & test_groups)
        report["judge_families_by_split"] = {
            s: sorted(map(str, df.loc[df["split"] == s, "judge_family"].unique()))
            for s in sorted(counts)}
    return report


def assert_split_isolation(df: pd.DataFrame):
    assert "split" in df.columns and "question_group" in df.columns
    td = set(df.loc[df["split"].isin(["train", "dev"]), "question_group"])
    te = set(df.loc[df["split"].isin(["test_main", "test_transfer"]), "question_group"])
    assert not (td & te), f"Question groups leak across train/dev vs test: {sorted(td & te)[:5]}"
    return True
