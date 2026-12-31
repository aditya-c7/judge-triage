"""Evaluation only. This is the ONLY layer that may read gold labels.

Review-budget rule (fixed before any evaluation, deterministic):
  n_review = clamp(floor(frac * N + 0.5), 1, N)     for N>0, frac>0
  i.e. round-half-up to the nearest row, at least one row.
Tie-break: sort by (-score, row_id) with row_id ascending lexicographic.
Identical scores therefore always yield identical reviewed sets.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

BUDGETS = (0.05, 0.10, 0.20)
PRIMARY_BUDGET = 0.10

ROUNDING_RULE = "n_review = clamp(floor(frac*N + 0.5), 1, N) (round-half-up)"
TIE_BREAK = "sort by (-score, row_id ascending lexicographic)"


def exact_review_count(n: int, frac: float) -> int:
    if n <= 0:
        return 0
    if frac <= 0:
        return 0
    return int(min(n, max(1, math.floor(frac * n + 0.5))))


def select_reviewed(df: pd.DataFrame, score_col: str, frac: float) -> pd.DataFrame:
    """Return the reviewed subset under the exact budget + tie-break rule."""
    n = exact_review_count(len(df), frac)
    if n == 0:
        return df.iloc[0:0].copy()
    ordered = df.sort_values([score_col, "row_id"], ascending=[False, True], kind="mergesort")
    return ordered.head(n).copy()


def _safe_div(a, b):
    return float(a / b) if b else float("nan")


def metrics_at_budgets(df: pd.DataFrame, score_col: str, budgets=BUDGETS,
                       error_col: str = "is_error") -> dict:
    """Recall/precision/unreviewed-error-rate per budget.

    ``wrong caught among order-consistent`` = recall restricted to rows
    where the two calls agree (order_consistent is True); NaN if no such
    wrong rows.  Requires columns: row_id, error_col, score_col and
    optionally order_consistent (True/False/NaN).
    """
    out = {}
    n = len(df)
    total_wrong = int(df[error_col].astype(bool).sum()) if n else 0
    consistent_mask = df["order_consistent"].astype("boolean") if "order_consistent" in df.columns else pd.Series([pd.NA] * n, index=df.index)
    wrong_consistent = int(((df[error_col].astype(bool)) & (consistent_mask == True)).sum()) if n else 0  # noqa: E712
    for frac in budgets:
        reviewed = select_reviewed(df, score_col, frac)
        k = len(reviewed)
        caught = int(reviewed[error_col].astype(bool).sum()) if k else 0
        caught_cons = int(((reviewed[error_col].astype(bool)) & (reviewed["order_consistent"].astype("boolean") == True)).sum()) if k and "order_consistent" in reviewed.columns else 0  # noqa: E712
        unreviewed_n = n - k
        out[f"{int(round(frac*100))}pct"] = {
            "budget_frac": float(frac), "n": int(n), "n_review": int(k),
            "total_wrong": total_wrong, "wrong_caught": caught,
            "recall_wrong_caught": _safe_div(caught, total_wrong),
            "precision_among_reviewed": _safe_div(caught, k),
            "error_rate_unreviewed": _safe_div(total_wrong - caught, unreviewed_n),
            "wrong_order_consistent_total": wrong_consistent,
            "wrong_caught_among_order_consistent": caught_cons,
            "recall_among_order_consistent_wrong": _safe_div(caught_cons, wrong_consistent),
        }
    return out


def recall_at(df: pd.DataFrame, score_col: str, frac: float = PRIMARY_BUDGET,
              error_col: str = "is_error") -> float:
    m = metrics_at_budgets(df, score_col, budgets=(frac,), error_col=error_col)
    return m[f"{int(round(frac*100))}pct"]["recall_wrong_caught"]


def _stable_uniform(row_id: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}|{row_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def add_baseline_scores(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deterministic baselines (same rows/budget as models).

    random_used: seeded hash uniform per row_id (order-invariant).
    length_rule: |word-length gap| / mean length (big disparity first) --
      uses answer columns only, no gold.
    confidence_only: 1-confidence when confidence_first exists else NaN.
    order_disagreement_first: disagree=3, unavailable=2, agree=1, plus a
      tiny deterministic hash jitter in [0,0.1) so ties are stable.
    """
    out = df.copy()
    ids = out["row_id"].astype(str).tolist()
    out["score_random"] = [_stable_uniform(r, seed) for r in ids]
    if {"ans_abs_word_diff_ratio"} <= set(out.columns):
        out["score_length_rule"] = out["ans_abs_word_diff_ratio"].astype(float)
    elif "response_a" in out.columns:
        wa = out["response_a"].astype(str).str.split().str.len()
        wb = out["response_b"].astype(str).str.split().str.len()
        out["score_length_rule"] = (wa - wb).abs() / ((wa + wb) / 2.0).replace(0, np.nan)
    else:
        out["score_length_rule"] = np.nan
    if "confidence_first" in out.columns:
        conf = pd.to_numeric(out["confidence_first"], errors="coerce")
        out["score_confidence_only"] = 1.0 - conf
    else:
        out["score_confidence_only"] = np.nan
    if "rev_available" in out.columns and "rev_agrees_with_first" in out.columns:
        agree = pd.to_numeric(out["rev_agrees_with_first"], errors="coerce")
        avail = pd.to_numeric(out["rev_available"], errors="coerce").fillna(0)
        base = np.where((avail > 0) & (agree == 0), 3.0, np.where(avail > 0, 1.0, 2.0))
    elif "judge_verdict_reversed_norm" in out.columns:
        first = out["judge_verdict_first"].astype(str)
        rev = out["judge_verdict_reversed_norm"].astype(str)
        base = np.array([3.0 if (r in ("A", "B") and r != f) else (1.0 if r in ("A", "B") else 2.0)
                         for f, r in zip(first, rev)])
    else:
        base = np.full(len(out), 2.0)
    jitter = np.array([_stable_uniform(r, seed + 7) * 0.1 for r in ids])
    out["score_order_disagreement_first"] = base + jitter
    return out


def add_error_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Eval-only derived labels. Decisive-first rows only are scoreable."""
    out = df.copy()
    out["is_first_decisive"] = out["judge_verdict_first"].isin(["A", "B"])
    both = out["is_first_decisive"] & out["judge_verdict_reversed_norm"].isin(["A", "B"])
    out["order_consistent"] = [
        (True if (f == r) else False) if b else pd.NA
        for f, r, b in zip(out["judge_verdict_first"], out["judge_verdict_reversed_norm"], both)]
    out["order_consistent"] = out["order_consistent"].astype("boolean")
    out["is_error"] = [
        (v != g) if (d and g in ("A", "B")) else pd.NA
        for v, g, d in zip(out["judge_verdict_first"], out["gold_label"], out["is_first_decisive"])]
    out["is_error"] = out["is_error"].astype("boolean")
    return out


def bootstrap_paired_diff(df: pd.DataFrame, score_a: str, score_b: str,
                          group_col: str = "question_group",
                          budget: float = PRIMARY_BUDGET, n_boot: int = 500,
                          seed: int = 42) -> dict:
    """Paired bootstrap grouped by question: recall@budget(A) - recall@budget(B).

    Resamples question groups with replacement; each resample is the
    multiset of its rows and the exact-budget rule is re-applied inside it.
    """
    sub = df[df["is_error"].notna()].copy()
    if len(sub) == 0 or score_a not in sub.columns or score_b not in sub.columns:
        return {"score_a": score_a, "score_b": score_b, "budget": budget,
                "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}
    point = recall_at(sub, score_a, budget) - recall_at(sub, score_b, budget)
    groups = sorted(sub[group_col].astype(str).unique())
    by_group = {g: sub[sub[group_col].astype(str) == g] for g in groups}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(int(n_boot)):
        picked = rng.choice(groups, size=len(groups), replace=True)
        sample = pd.concat([by_group[g] for g in picked], ignore_index=True) if picked.size else sub.iloc[0:0]
        # duplicated row_ids in a bootstrap multiset: make tie-break keys unique
        sample = sample.copy()
        sample["row_id"] = [f"{rid}#{i}" for i, rid in enumerate(sample["row_id"].astype(str))]
        try:
            diffs.append(recall_at(sample, score_a, budget) - recall_at(sample, score_b, budget))
        except Exception:
            continue
    arr = np.array([d for d in diffs if not (isinstance(d, float) and math.isnan(d))])
    if len(arr) == 0:
        return {"score_a": score_a, "score_b": score_b, "budget": budget, "diff": float(point),
                "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}
    return {"score_a": score_a, "score_b": score_b, "budget": float(budget),
            "diff": float(point), "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)), "n_boot": int(len(arr))}


def reliability_bins(df: pd.DataFrame, score_col: str, n_bins: int = 10) -> pd.DataFrame:
    """Quantile bins of calibrated score vs observed error rate, with counts."""
    sub = df[df["is_error"].notna()].copy()
    if len(sub) == 0 or score_col not in sub.columns:
        return pd.DataFrame(columns=["bin", "n", "mean_score", "observed_error_rate", "score_lo", "score_hi"])
    sub["error_f"] = sub["is_error"].astype(float)
    try:
        sub["bin"] = pd.qcut(sub[score_col], q=n_bins, duplicates="drop")
    except ValueError:
        edges = np.linspace(sub[score_col].min(), sub[score_col].max(), n_bins + 1)
        edges = np.unique(edges)
        if len(edges) < 3:
            sub["bin"] = pd.cut(sub[score_col], bins=2, include_lowest=True)
        else:
            sub["bin"] = pd.cut(sub[score_col], bins=edges, include_lowest=True)
    g = sub.groupby("bin", observed=True)
    out = g.agg(n=("error_f", "size"), mean_score=(score_col, "mean"),
                observed_error_rate=("error_f", "mean")).reset_index()
    out["bin"] = [str(b) for b in out["bin"]]
    out["score_lo"] = [float(b.left) for b in sub.groupby("bin", observed=True).size().index]
    out["score_hi"] = [float(b.right) for b in sub.groupby("bin", observed=True).size().index]
    return out
