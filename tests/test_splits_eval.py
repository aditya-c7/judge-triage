import numpy as np
import pandas as pd

from judge_triage.evaluate import (add_baseline_scores, bootstrap_paired_diff,
                                   exact_review_count, metrics_at_budgets,
                                   select_reviewed)
from judge_triage.splits import assert_split_isolation


def test_split_isolation_and_heldout(synthetic_scored):
    assert assert_split_isolation(synthetic_scored)
    transfer = synthetic_scored[synthetic_scored["split"] == "test_transfer"]
    if len(transfer):
        assert (transfer["judge_family"] == "google-gemini").all()
    train_fams = set(synthetic_scored.loc[synthetic_scored["split"] == "train", "judge_family"])
    assert "google-gemini" not in train_fams


def test_exact_budget_rounding():
    assert exact_review_count(100, 0.10) == 10
    assert exact_review_count(105, 0.10) == 11  # 10.5 half-up
    assert exact_review_count(4, 0.05) == 1
    assert exact_review_count(0, 0.10) == 0
    assert exact_review_count(10, 0.20) == 2


def test_tie_break_deterministic():
    df = pd.DataFrame({"row_id": ["b", "a", "c"], "score": [0.5, 0.5, 0.5], "is_error": [True, False, True]})
    reviewed = select_reviewed(df, "score", 1 / 3)  # n_review = floor(1.0+0.5)=1
    assert list(reviewed["row_id"]) == ["a"]


def test_metrics_at_budget_counts():
    df = pd.DataFrame({
        "row_id": [f"r{i}" for i in range(10)],
        "score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
        "is_error": [True, False, True, False, True, False, False, False, False, False],
        "order_consistent": [True] * 10,
    })
    m = metrics_at_budgets(df, "score", budgets=(0.10,))["10pct"]
    assert m["n_review"] == 1 and m["wrong_caught"] == 1 and m["total_wrong"] == 3
    assert m["recall_wrong_caught"] == 1 / 3
    assert m["error_rate_unreviewed"] == 2 / 9


def test_baselines_present(synthetic_feats):
    out = add_baseline_scores(synthetic_feats)
    for c in ("score_random", "score_length_rule", "score_order_disagreement_first"):
        assert out[c].notna().all()


def test_bootstrap_runs(synthetic_scored, synthetic_feats):
    df = synthetic_scored.copy()
    df["score_a"] = np.linspace(0.01, 0.99, len(df))
    df["score_b"] = 1.0 - df["score_a"]
    res = bootstrap_paired_diff(df, "score_a", "score_b", n_boot=20, seed=1)
    assert res["n_boot"] == 20
    assert res["ci_low"] <= res["ci_high"]
