import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

from judge_triage.adapter import make_synthetic
from judge_triage.evaluate import add_error_columns
from judge_triage.features import build_features
from judge_triage.splits import assign_splits, compute_question_groups


@pytest.fixture()
def synthetic():
    return make_synthetic(n=240, seed=7)


@pytest.fixture()
def synthetic_scored(synthetic):
    df = compute_question_groups(synthetic)
    df = assign_splits(df, heldout_judge_family="google-gemini", seed=7)
    return add_error_columns(df)


@pytest.fixture()
def synthetic_feats(synthetic_scored):
    feats = build_features(synthetic_scored)
    out = pd.concat([synthetic_scored.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    return out.loc[:, ~out.columns.duplicated()]
