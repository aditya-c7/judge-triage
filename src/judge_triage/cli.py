"""Reproducible CLI: train -> frozen split -> predictions -> metrics -> figures.

  python -m judge_triage.cli train-eval --input joined.csv --out-dir results/model_eval
  python -m judge_triage.cli train-eval --judgebench-outputs-dir data/raw/JudgeBench_github/outputs
  python -m judge_triage.cli train-eval --synthetic-smoke        # labelled pilot only
  python -m judge_triage.cli figures --predictions results/model_eval/predictions.csv \
      --metrics results/model_eval/metrics.json --out-dir figures

Offline after input download; CPU / 8GB friendly (default bootstrap 500).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # src-layout fallback

from .adapter import (load_canonical, load_judgebench_outputs_dir,
                      load_rewardbench2_jsonl, make_synthetic)
from .evaluate import (PRIMARY_BUDGET, ROUNDING_RULE, TIE_BREAK,
                       add_baseline_scores, add_error_columns,
                       bootstrap_paired_diff, metrics_at_budgets)
from .features import ABLATIONS, MODE_FEATURES, MODE_JUDGE_CALLS, assert_mode_visibility, build_features
from .figures import make_all_figures
from .models import method_judge_calls, predict_score, train_ablation_suite
from .splits import assert_split_isolation, assign_splits, compute_question_groups, split_report


def _cons_value(cons):
    """Order-consistency cell for predictions rows (bool scalars are not `is True`)."""
    if cons is None:
        return np.nan
    try:
        if pd.isna(cons):
            return np.nan
    except (TypeError, ValueError):
        pass
    return True if bool(cons) else False


def _load_input(args) -> tuple[pd.DataFrame, bool, str]:
    synthetic = False
    source_desc = ""
    if getattr(args, "synthetic_smoke", False):
        df = make_synthetic(n=args.synthetic_n, seed=args.seed)
        synthetic, source_desc = True, "synthetic-smoke fixture (NOT real data)"
    elif getattr(args, "rewardbench2", None):
        df = load_rewardbench2_jsonl(args.rewardbench2)
        source_desc = f"rewardbench2:{args.rewardbench2} (separate experiment)"
    elif getattr(args, "judgebench_outputs_dir", None):
        df = load_judgebench_outputs_dir(args.judgebench_outputs_dir,
                                         limit_files=args.limit_files,
                                         judge_name=args.judge_name)
        source_desc = f"judgebench-outputs-dir:{os.path.basename(os.path.normpath(args.judgebench_outputs_dir))}"
    elif getattr(args, "input", None):
        df = load_canonical(args.input)
        source_desc = f"joined-file:{os.path.basename(args.input)}"
    else:
        raise SystemExit("Provide one of --input, --judgebench-outputs-dir, --rewardbench2, or --synthetic-smoke.")
    return df, synthetic, source_desc


def run_train_eval(args) -> dict:
    df, synthetic, source_desc = _load_input(args)
    df = add_error_columns(df)

    # eligible = first verdict decisive (scored rows); others counted, excluded
    eligible = df["is_first_decisive"].astype(bool)
    n_total = len(df)
    work = df[eligible].copy()
    # features BEFORE gold-flip leakage check matters: build_features never reads gold
    feats = build_features(work)
    feats.index = work.index
    work = pd.concat([work.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    # drop any accidental duplicate meta cols from canonical
    work = work.loc[:, ~work.columns.duplicated()]

    work = compute_question_groups(work)
    work = assign_splits(work, heldout_judge_family=args.heldout_judge_family, seed=args.seed)
    # refit error cols after concat (kept identical)
    work = add_error_columns(work.drop(columns=[c for c in ("is_error", "order_consistent", "is_first_decisive") if c in work.columns]))
    assert_split_isolation(work)

    train, dev = work[work["split"] == "train"], work[work["split"] == "dev"]
    test_main, test_transfer = work[work["split"] == "test_main"], work[work["split"] == "test_transfer"]

    artifacts = train_ablation_suite(train, dev, seed=args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    joblib.dump(artifacts, os.path.join(args.out_dir, "models.joblib"))

    # score every scored split (train/dev excluded from headline tables but saved)
    pred_rows = []
    method_scores: dict[str, dict[str, np.ndarray]] = {}  # method -> split -> scores aligned to work rows
    score_frame = work[["row_id", "split", "question_group", "judge_family", "is_error",
                        "order_consistent", "judge_verdict_first", "judge_verdict_reversed_norm",
                        "confidence_first"]].copy()
    work_scored = add_baseline_scores(work)
    score_frame = work_scored[score_frame.columns].copy()

    for key, artifact in artifacts.items():
        kind, block = key.split(":", 1)
        method = f"{kind}_{block}"
        scores = predict_score(artifact, work_scored)
        score_frame[f"score_{method}"] = scores
        method_scores[method] = {"kind": kind, "block": block, "judge_calls": method_judge_calls(block),
                                 "params": {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in artifact["params"].items()},
                                 "calibration": artifact["calibration"],
                                 "dev_recall_at_10pct": artifact["dev_recall_at_10pct"]}
        for split_name, idx in work_scored.groupby("split").groups.items():
            sub = work_scored.loc[idx]
            for rid, sc, err, cons, fam, grp in zip(sub["row_id"], predict_score(artifact, sub),
                                                    sub["is_error"], sub["order_consistent"], sub["judge_family"], sub["question_group"]):
                pred_rows.append({"row_id": rid, "split": split_name, "method": method,
                                  "mode_block": block, "judge_calls": method_judge_calls(block),
                                  "score": float(sc), "is_error": bool(err) if pd.notna(err) else np.nan,
                                  "order_consistent": _cons_value(cons),
                                  "judge_family": str(fam), "question_group": str(grp), "kind": "model"})

    baseline_cols = ["score_random", "score_length_rule", "score_confidence_only", "score_order_disagreement_first"]
    baseline_names = {"score_random": ("random", 1), "score_length_rule": ("length_rule", 1),
                      "score_confidence_only": ("confidence_only", 1), "score_order_disagreement_first": ("order_disagreement_first", 2)}
    for col in baseline_cols:
        if col not in work_scored.columns:
            continue
        name, calls = baseline_names[col]
        if work_scored[col].notna().sum() == 0:
            continue
        for split_name, sub in work_scored.groupby("split"):
            for rid, sc, err, cons, fam, grp in zip(sub["row_id"], sub[col], sub["is_error"], sub["order_consistent"], sub["judge_family"], sub["question_group"]):
                pred_rows.append({"row_id": rid, "split": split_name, "method": name,
                                  "mode_block": "baseline", "judge_calls": calls,
                                  "score": float(sc) if pd.notna(sc) else np.nan,
                                  "is_error": bool(err) if pd.notna(err) else np.nan,
                                  "order_consistent": _cons_value(cons),
                                  "judge_family": str(fam), "question_group": str(grp), "kind": "baseline"})
    # reward-margin baseline is only meaningful for the separate RB2 experiment
    if "rewardbench2" in source_desc and "reward_margin" in work_scored.columns and work_scored["reward_margin"].notna().any():
        rm = work_scored["reward_margin"].abs() * -1.0
        for split_name, sub in work_scored.groupby("split"):
            sub_rm = rm.loc[sub.index]
            for rid, sc, err, cons, fam, grp in zip(sub["row_id"], sub_rm, sub["is_error"], sub["order_consistent"], sub["judge_family"], sub["question_group"]):
                pred_rows.append({"row_id": rid, "split": split_name, "method": "reward_margin_abs",
                                  "mode_block": "baseline", "judge_calls": 1, "score": float(sc),
                                  "is_error": bool(err) if pd.notna(err) else np.nan,
                                  "order_consistent": _cons_value(cons),
                                  "judge_family": str(fam), "question_group": str(grp), "kind": "baseline_rb2_separate"})

    predictions = pd.DataFrame(pred_rows)
    predictions.to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)
    work[["row_id", "pair_id", "question_group", "question_hash", "question_split", "split",
          "judge_family", "judge_model", "judge_name", "judge_verdict_first",
          "judge_verdict_reversed_norm", "gold_label", "is_error"]].to_csv(
        os.path.join(args.out_dir, "splits.csv"), index=False)

    # headline metrics tables (test splits only)
    methods_meta = {}
    for method, meta in method_scores.items():
        methods_meta[method] = meta
    for name in ("random", "length_rule", "confidence_only", "order_disagreement_first", "reward_margin_abs"):
        if ((predictions["method"] == name).any()):
            calls = int(predictions.loc[predictions["method"] == name, "judge_calls"].iloc[0])
            methods_meta[name] = {"kind": "baseline", "block": "baseline", "judge_calls": calls}

    methods_tables: dict[str, dict] = {"test_main": {}, "test_transfer": {}}
    for split_name in ("test_main", "test_transfer"):
        for method in methods_meta:
            sub = predictions[(predictions["split"] == split_name) & (predictions["method"] == method)]
            sub = sub[sub["score"].notna()] if len(sub) else sub
            if len(sub) == 0:
                continue
            m = metrics_at_budgets(sub, "score")
            methods_tables[split_name][method] = {
                "judge_calls": methods_meta[method]["judge_calls"], "budgets": m}

    # primary = dev-selected learned method (highest dev recall@10pct among the
    # six ablation-suite models; ties broken by sorted method name). Test rows
    # never influence this choice. Bootstrap is paired vs this primary.
    primary_method = sorted(method_scores)[0]
    _best_dev = -np.inf
    for _m in sorted(method_scores):
        _d = method_scores[_m].get("dev_recall_at_10pct", float("nan"))
        if _d is not None and not (isinstance(_d, float) and np.isnan(_d)) and _d > _best_dev:
            _best_dev, primary_method = float(_d), _m
    bootstraps = {}
    for split_name in ("test_main", "test_transfer"):
        if split_name not in ("test_main", "test_transfer"):
            continue
        for base in ("random", "length_rule", "order_disagreement_first"):
            subp = predictions[(predictions["split"] == split_name) & (predictions["method"] == primary_method)]
            subb = predictions[(predictions["split"] == split_name) & (predictions["method"] == base)]
            if len(subp) == 0 or len(subb) == 0:
                continue
            merged = subp[["row_id", "score", "is_error", "question_group"]].merge(
                subb[["row_id", "score"]].rename(columns={"score": "score_base"}), on="row_id", how="inner")
            if len(merged):
                bootstraps[f"{split_name}:{primary_method}_vs_{base}"] = bootstrap_paired_diff(
                    merged.rename(columns={"score": "score_primary"}), "score_primary", "score_base",
                    n_boot=args.bootstrap, seed=args.seed)

    visibility = assert_mode_visibility()
    primary = {}
    for split_name in ("test_main", "test_transfer"):
        tbl = methods_tables[split_name].get(primary_method, {})
        primary[split_name] = tbl.get("budgets", {}).get("10pct", {})

    metrics = {
        "title": "Judge Triage: Finding Wrong LLM Grades Under Fixed Review Budget",
        "pilot": bool(synthetic),
        "synthetic": bool(synthetic),
        "source": source_desc,
        "heldout_judge_family": args.heldout_judge_family,
        "seed": args.seed,
        "primary_budget_frac": PRIMARY_BUDGET,
        "rounding_rule": ROUNDING_RULE,
        "tie_break": TIE_BREAK,
        "target": "first-call decisive verdict (judgments[0]) disagrees with gold_label; non-decisive first verdicts are excluded and counted",
        "splits": split_report(work),
        "counts": {
            "input_rows": int(n_total), "decisive_first_rows": int(eligible.sum()),
            "excluded_non_decisive_first": int(n_total - int(eligible.sum())),
            "train_rows": int((work["split"] == "train").sum()),
            "dev_rows": int((work["split"] == "dev").sum()),
            "test_main_rows": int((work["split"] == "test_main").sum()),
            "test_transfer_rows": int((work["split"] == "test_transfer").sum()),
            "excluded_heldout_judge_rows": int((work["split"] == "excluded_heldout_judge").sum()),
            "judge_calls_single_mode": MODE_JUDGE_CALLS["single"],
            "judge_calls_two_mode": MODE_JUDGE_CALLS["two"],
        },
        "feature_visibility": visibility,
        "feature_groups": {k: v for k, v in visibility["groups"].items()},
        "methods": methods_tables,
        "method_meta": methods_meta,
        "primary_method": primary_method,
        "primary_selection": "dev-selected: highest dev recall@10pct among the six learned ablation models (ties by sorted method name); test never influences selection",
        "primary_recall_at_10pct": primary,
        "paired_bootstrap_grouped_by_question": bootstraps,
        "artifacts": {"models": "models.joblib", "predictions": "predictions.csv", "splits": "splits.csv"},
        "notes": [
            "Hyperparameters and calibration use dev only; test weights never influence fitting.",
            "Judge calls are reported per method (single=1, two-call=2) and never pooled silently.",
            "RewardBench2, when supplied via --rewardbench2, is a separately trained/labelled experiment; its reward-margin baseline is separate.",
        ] + (["PILOT: synthetic-smoke data - metrics are NOT real results."] if synthetic else []),
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)

    fig_dir = args.figures_dir or os.path.join(args.out_dir, "figures")
    fig_paths = make_all_figures(predictions, metrics, fig_dir, primary_method)
    metrics["figures"] = fig_paths
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    return metrics


def run_figures(args) -> dict:
    predictions = pd.read_csv(args.predictions)
    metrics = {}
    if args.metrics and os.path.exists(args.metrics):
        with open(args.metrics, encoding="utf-8") as fh:
            metrics = json.load(fh)
    primary = args.primary_method or metrics.get("primary_method", "")
    if not primary and len(predictions):
        primary = str(predictions.loc[predictions["kind"] == "model", "method"].iloc[0]) \
            if (predictions["kind"] == "model").any() else str(predictions["method"].iloc[0])
    paths = make_all_figures(predictions, metrics, args.out_dir, primary)
    return {"primary_method": primary, "figures": paths}


def build_parser():
    p = argparse.ArgumentParser(prog="judge_triage", description="Judge Triage pipeline")
    sub = p.add_subparsers(dest="command")

    def common(sp):
        sp.add_argument("--out-dir", default="results/model_eval")
        sp.add_argument("--figures-dir", default=None)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--heldout-judge-family", default="google-gemini-gemma")
        sp.add_argument("--bootstrap", type=int, default=500)

    sp = sub.add_parser("train-eval")
    common(sp)
    sp.add_argument("--input", default=None, help="joined CSV/Parquet/JSONL with judge verdicts")
    sp.add_argument("--judgebench-outputs-dir", default=None, help="JudgeBench GitHub outputs dir (JSONL with judgments lists)")
    sp.add_argument("--rewardbench2", default=None, help="RewardBench2 JSONL (separate experiment)")
    sp.add_argument("--judge-name", default=None)
    sp.add_argument("--limit-files", type=int, default=None)
    sp.add_argument("--synthetic-smoke", action="store_true", help="tiny synthetic fixture, labelled pilot (smoke only)")
    sp.add_argument("--synthetic-n", type=int, default=240)
    sp.set_defaults(func=run_train_eval)

    sf = sub.add_parser("figures")
    common(sf)
    sf.add_argument("--predictions", required=True)
    sf.add_argument("--metrics", default=None)
    sf.add_argument("--primary-method", default=None)
    sf.set_defaults(func=run_figures)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args = parser.parse_args(["train-eval"] + list(argv or []))
    if args.command == "figures":
        out = run_figures(args)
    else:
        out = run_train_eval(args)
    print(json.dumps({"command": args.command, "out_dir": args.out_dir,
                      "primary_method": out.get("primary_method"),
                      "primary_recall_at_10pct": out.get("primary_recall_at_10pct")}, indent=2, default=str))
    return out


if __name__ == "__main__":
    main()
