---
license: mit
tags:
  - llm-as-judge
  - confidence
  - evaluation
  - tabular
library_name: scikit-learn
pipeline_tag: text-classification
---

# Judge Triage model card

## Model summary

Judge Triage scores a saved automated grade with the estimated probability that the grade is wrong. Grades are ranked by this score and the top fraction under a fixed review budget goes to a human queue. Two model families are trained per feature block: logistic regression (median imputation with indicators, standard scaling, class-balanced) and a shallow HistGradientBoosting classifier (max depth 3). Hyperparameters are selected on a development split only. Probabilities are sigmoid-calibrated on development data only.

The dev-selected primary model is logistic regression with answer features, judge-output features, and the reversed-order verdict (two-call mode). Its held-out result is in the repository README.

## Training sources

- JudgeBench gold pairs, pinned Hugging Face revision `57dd5e0b9817d07f05ec8f45a91b2ce1e310e308` (license string upstream: `mit`), plus 13 pinned archived judge files (8-judge panel, 4,150 rows) from the pinned GitHub commit `e2c52c284e735e139b3daa61c206ee208f36c461`. File hashes: `results/judgebench_outputs_manifest.json`. See `PROVENANCE.md`.
- RewardBench 2 adapter (separate experiment, separate fitted suite in `results/rewardbench2/models.joblib`): pinned dataset revision `7ff08853b0d5686e79b13fda8677024f566a104a` and pinned probe-model per-example scores, joined by `(subset, id)`.

Raw upstream data is not redistributed in this repository. Download scripts fetch it from the pinned sources.

## Supported inputs

Canonical joined records (one row = one pair x one judge): stable `pair_id` and `row_id`, question, two candidate responses, first verdict in original orientation, optional first judge reply and confidence, optional reversed verdict already mapped back to original orientation, optional reward margin. Single-call mode uses answers plus the first verdict only. Two-call mode additionally uses reversed-verdict agreement states (agree / disagree / unavailable). Gold labels are required for training and evaluation and are never used as features. Unlabeled inputs can be scored for a review queue; error measurement requires labels.

## Held-out results

JudgeBench frozen test split (dev-selected logistic regression, two-call): at 10% review, 31/228 wrong grades caught on test_main (13.6% recall, 52.5% precision); 1/122 order-consistent wrong grades caught. Held-out judge family transfer: 2/48 (4.2%). Full budget tables, baselines, and bootstrap intervals: `results/model_eval/metrics.json` and the README results table.

RewardBench 2 separate adapter (test split, 10% review): 17/69 wrong caught (24.6%); the reward-margin baseline catches 26/69 (37.7%) on the same rows. Keep the two benchmark results separate.

## Intended use

Prioritising saved judge grades for human review under a fixed budget, where a reference label exists for evaluation or an audit sample can be drawn from the queue. Not intended for training judges, for replacing human review, or for settings where the queue cannot be audited.

## Limitations

Order-consistent wrong grades are largely missed by the two-call model at 10% review. Transfer to an unseen judge family was negative in this panel. Where a numeric score margin exists, margin-based triage was stronger on RewardBench 2. See the README limitations section.
