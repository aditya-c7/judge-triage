import numpy as np
import pandas as pd

from judge_triage.adapter import flip_winner
from judge_triage.features import FEATURE_GROUPS, MODE_FEATURES, build_features


def _swap(frame):
    out = frame.copy()
    a = out["response_a"].copy()
    out["response_a"] = out["response_b"]
    out["response_b"] = a
    out["judge_verdict_first"] = [flip_winner(v) if v in ("A", "B") else v for v in out["judge_verdict_first"]]
    out["judge_verdict_reversed_norm"] = [flip_winner(v) if v in ("A", "B") else v for v in out["judge_verdict_reversed_norm"]]
    # gold flips too (orientation relabel) - features must not care
    out["gold_label"] = [flip_winner(v) if v in ("A", "B") else v for v in out["gold_label"]]
    return out


def test_swapped_order_features_invariant(synthetic):
    f1 = build_features(synthetic)
    f2 = build_features(_swap(synthetic))
    cols = [c for c in f1.columns if c != "row_id"]
    pd.testing.assert_frame_equal(f1[cols], f2[cols], check_dtype=False)


def test_gold_flip_does_not_change_features(synthetic):
    flipped = synthetic.copy()
    flipped["gold_label"] = [flip_winner(v) if v in ("A", "B") else v for v in flipped["gold_label"]]
    f1 = build_features(synthetic).drop(columns=["row_id"])
    f2 = build_features(flipped).drop(columns=["row_id"])
    pd.testing.assert_frame_equal(f1, f2, check_dtype=False)


def test_mode_visibility():
    assert not (set(MODE_FEATURES["single"]) & set(FEATURE_GROUPS["reversed"]))
    assert set(MODE_FEATURES["two"]) == (set(FEATURE_GROUPS["answer"]) | set(FEATURE_GROUPS["judge_output"]) | set(FEATURE_GROUPS["reversed"]))


def test_missing_confidence_is_nan_with_indicator(synthetic):
    f = build_features(synthetic)
    assert f["judge_confidence_first"].isna().any()
    assert (f["judge_confidence_first_missing"] == f["judge_confidence_first"].isna().astype(float)).all()
