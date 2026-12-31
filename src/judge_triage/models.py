"""Logistic regression + shallow HistGradientBoosting.

Hyperparameter selection and calibration use DEV only.  The fitted model
is trained on train, calibrated (sigmoid, prefit) on dev, and only then
touches test splits in cli.py.  Ranking score = calibrated probability
of judge error; calibration is monotone so budget selection is stable.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import PRIMARY_BUDGET, recall_at
from .features import ABLATIONS

LOREG_GRIDS = [{"C": 0.05}, {"C": 0.5}, {"C": 5.0}]
HGB_GRIDS = [
    {"learning_rate": 0.05, "max_leaf_nodes": 15, "max_iter": 200},
    {"learning_rate": 0.10, "max_leaf_nodes": 7, "max_iter": 150},
    {"learning_rate": 0.03, "max_leaf_nodes": 31, "max_iter": 300},
]


def _make_logreg(params, seed=42):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=params.get("C", 0.5),
                                   class_weight="balanced", random_state=seed)),
    ])


def _make_hgb(params, seed=42):
    # HGB handles NaN natively; missingness is still informative, keep NaN.
    return HistGradientBoostingClassifier(
        learning_rate=params.get("learning_rate", 0.05),
        max_leaf_nodes=params.get("max_leaf_nodes", 15),
        max_iter=params.get("max_iter", 200),
        max_depth=3,  # shallow by design
        min_samples_leaf=20,
        l2_regularization=0.1,
        random_state=seed,
    )


BUILDERS = {"logreg": (_make_logreg, LOREG_GRIDS), "hgb": (_make_hgb, HGB_GRIDS)}


def _prepare(frame: pd.DataFrame, cols):
    X = frame.reindex(columns=list(cols)).apply(pd.to_numeric, errors="coerce")
    return X


def _dev_score(model, dev_X, dev_meta, cols, score_title="score"):
    tmp = dev_meta.copy()
    proba = model.predict_proba(dev_X)
    # positive class = error (label 1)
    classes = list(model.classes_) if hasattr(model, "classes_") else [0, 1]
    idx = classes.index(1) if 1 in classes else -1
    tmp[score_title] = proba[:, idx]
    return recall_at(tmp, score_title, PRIMARY_BUDGET)


def train_select_calibrate(train: pd.DataFrame, dev: pd.DataFrame, feature_cols,
                           kind: str = "logreg", seed: int = 42) -> dict:
    """Select hyperparams on dev, refit-free calibrate on dev (prefit).

    train/dev must carry is_error and row_id.  Returns artifact dict with
    ``estimator`` (calibrated), ``raw_estimator``, params, dev metrics.
    Falls back gracefully to a constant model if train/dev are degenerate.
    """
    builder, grid = BUILDERS[kind]
    cols = list(feature_cols)
    Xtr, ytr = _prepare(train, cols), train["is_error"].astype(int).to_numpy()
    Xdv, ydv = _prepare(dev, cols), dev["is_error"].astype(int).to_numpy()
    dev_meta = dev[["row_id"]].copy()
    dev_meta["is_error"] = dev["is_error"].astype(bool)

    def degenerate(y):
        return len(np.unique(y)) < 2 or len(y) < 10

    if degenerate(ytr):
        from sklearn.dummy import DummyClassifier
        raw = DummyClassifier(strategy="prior")
        raw.fit(Xtr, ytr if len(np.unique(ytr)) else np.array([0, 1]))
        return {"estimator": raw, "raw_estimator": raw, "params": {"degenerate": True},
                "kind": kind, "features": cols,
                "dev_recall_at_10pct": float("nan"), "calibration": "none-degenerate"}
    best, best_params, best_raw = -np.inf, grid[0], None
    for params in grid:
        est = builder(params, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xtr, ytr)
            sc = _dev_score(est, Xdv, dev_meta, cols) if not degenerate(ydv) and len(ydv) else float("nan")
        if np.isnan(sc):
            sc = -np.inf
        if sc > best:
            best, best_params, best_raw = sc, params, est
    # calibrate on dev only (prefit); sigmoid suits small dev sets
    calibrated = best_raw
    calib = "none-degenerate"
    if not degenerate(ydv) and len(np.unique(ydv)) == 2 and len(ydv) >= 20:
        try:
            try:
                from sklearn.frozen import FrozenEstimator
                wrapped = FrozenEstimator(best_raw)
            except ImportError:  # older sklearn uses cv="prefit"
                wrapped = best_raw
            try:
                calibrated = CalibratedClassifierCV(wrapped, method="sigmoid")
            except TypeError:
                calibrated = CalibratedClassifierCV(best_raw, method="sigmoid", cv="prefit")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                calibrated.fit(Xdv, ydv)
            calib = "sigmoid-prefit-on-dev"
        except Exception:
            calibrated = best_raw
            calib = "failed-fallback-raw"
    dev_recall = best if best != -np.inf else float("nan")
    return {"estimator": calibrated, "raw_estimator": best_raw,
            "params": best_params, "kind": kind, "features": cols,
            "dev_recall_at_10pct": float(dev_recall), "calibration": calib}


def predict_score(artifact: dict, frame: pd.DataFrame) -> np.ndarray:
    est = artifact["estimator"]
    X = _prepare(frame, artifact["features"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = est.predict_proba(X)
    classes = list(est.classes_) if hasattr(est, "classes_") else [0, 1]
    idx = classes.index(1) if 1 in classes else proba.shape[1] - 1
    return proba[:, idx]


def train_ablation_suite(train, dev, blocks=("answer", "answer_judge", "answer_judge_reversed"),
                         kinds=("logreg", "hgb"), seed=42) -> dict:
    """Train one artifact per (kind, ablation block). Keys: f'{kind}:{block}'."""
    artifacts = {}
    for block in blocks:
        cols = ABLATIONS[block]
        for kind in kinds:
            artifacts[f"{kind}:{block}"] = train_select_calibrate(train, dev, cols, kind, seed)
    return artifacts


def method_judge_calls(block: str) -> int:
    return 2 if block == "answer_judge_reversed" else 1
