import json
import os

import pandas as pd

from judge_triage.evaluate import add_error_columns
from judge_triage.models import predict_score, train_ablation_suite


def test_train_predict_smoke(synthetic_scored, synthetic_feats):
    train = synthetic_feats[synthetic_feats["split"] == "train"]
    dev = synthetic_feats[synthetic_feats["split"] == "dev"]
    assert len(train) and len(dev)
    arts = train_ablation_suite(train, dev, blocks=("answer", "answer_judge"), kinds=("logreg",), seed=3)
    assert "logreg:answer" in arts
    scores = predict_score(arts["logreg:answer"], train)
    assert len(scores) == len(train) and ((scores >= 0) & (scores <= 1)).all()


def test_cli_synthetic_smoke_and_figure_regen(tmp_path):
    from judge_triage.cli import build_parser, main

    out = tmp_path / "model_eval"
    main(["train-eval", "--synthetic-smoke", "--synthetic-n", "240",
          "--out-dir", str(out), "--bootstrap", "20",
          "--heldout-judge-family", "google-gemini"])
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["synthetic"] is True and metrics["pilot"] is True
    assert (out / "predictions.csv").exists() and (out / "splits.csv").exists() and (out / "models.joblib").exists()
    preds = pd.read_csv(out / "predictions.csv")
    assert {"test_main", "test_transfer"} <= set(preds["split"])
    assert (preds.groupby(["split", "method"]).size() > 0).all()
    # regenerate figures from saved rows only
    figdir = tmp_path / "figs"
    main(["figures", "--predictions", str(out / "predictions.csv"),
          "--metrics", str(out / "metrics.json"), "--out-dir", str(figdir)])
    for name in ("cumulative_errors_caught", "four_category_audit", "heldout_judge_comparison",
                 "reliability", "ablation", "workflow"):
        assert (figdir / f"{name}.png").exists(), name
        assert (figdir / f"{name}.svg").exists(), name
        assert (figdir / f"{name}.alt.txt").exists(), name
