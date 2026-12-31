# Judge Triage: Finding Wrong LLM Grades Under a Fixed Review Budget

**Held-out result (frozen test split, 10% review budget).** The dev-selected model (logistic regression, answer + judge-output + reversed-verdict features, 2 judge calls) reviews 59 of 592 test grades and catches **31 of 228 wrong grades (13.6% error recall, 52.5% precision among reviewed)**. Seeded random review catches 19/228 (8.3%) at the same budget, the length rule catches 24/228 (10.5%), and order-disagreement-first catches 38/228 (16.7%). The paired bootstrap difference against random is +5.3 percentage points (95% CI +0.6 to +11.7, grouped by question); against the length rule and against order-disagreement-first the interval includes zero. On order-consistent wrong grades (122 in test_main), the dev-selected model catches only 1/122 at 10% review. On the held-out judge family it catches 2/48 (4.2%), below random (5/48). Read the tables below before quoting any of these numbers.

![Cumulative errors caught versus fraction reviewed on test_main. At 10% review the learned model catches 31 of 228 wrong grades, order-disagreement-first catches 38, the length rule 24, and random 19.](results/model_eval/figures/cumulative_errors_caught.png)

Figure: cumulative fraction of wrong verdicts caught against fraction reviewed (test_main, denominator 228 wrong verdicts among 592 rows). Marker at exactly 10% review (59 rows). PNG and SVG are generated from `results/model_eval/predictions.csv`; alt text is in `results/model_eval/figures/cumulative_errors_caught.alt.txt`.

## What this project is

Automated judges produce a grade for every pair of candidate answers. Human review capacity covers only a small fraction of grades. Judge Triage trains a lightweight classifier that scores each saved grade with a probability that the grade is wrong, then sends the highest-score grades to a human queue under a fixed budget. The evaluation asks a narrow question: at a review budget of 5%, 10%, or 20%, how many wrong grades does each policy catch, on the same rows, at the same budget?

![Workflow: saved verdicts to canonicalise to risk model to review queue to reference-based evaluation.](results/model_eval/figures/workflow.png)

Two operating modes are kept separate throughout, including the number of judge calls:

- **Single-call mode (1 call):** candidate answers plus the first verdict only. Features cover answer lengths and overlap relative to the selected answer, formatting counts, question length, and judge reply length and hedging markers. Confidence is missing (NaN plus indicator) in the archived panel.
- **Two-call mode (2 calls):** adds the reversed-order verdict mapped back to original candidate IDs, with agreement, disagreement, and unavailable states recorded explicitly.

Gold labels and correctness flags live only in the evaluation layer. Features never read gold labels. A swap test checks that relabelling A and B in a saved record leaves canonical correctness unchanged, and a gold-flip test checks that features do not change when the gold label flips.

## Source audit (350 pairs)

The archived GPT-4o-mini judge on the GPT-4o answer pairs reproduces exactly after mapping the reversed verdict back to original candidate IDs: 350 total pairs, 169 consistently correct, 90 consistently wrong, 72 disagreements between two decisive verdicts, and 19 pairs without two decisive verdicts. The 19 are literal ties (26 tie verdicts over both orders); no verdicts are missing or unparsed in that file. Joins on `pair_id` match 350/350 with zero field mismatches. Full hashes, pinned revisions, and licenses are in [PROVENANCE.md](PROVENANCE.md); counts are in `results/audit_counts.json`.

![Four-category source audit on 350 pairs: 169 consistently correct, 90 consistently wrong, 72 disagreements, 19 without two decisive verdicts.](results/model_eval/figures/four_category_audit.png)

Figure: the 350-pair source audit. The 90 consistently wrong pairs (red) are wrong in both presentation orders, which is the hard case for disagreement-based triage.

## Main results (JudgeBench panel)

Protocol, fixed before evaluation: rows are grouped by underlying question (source plus original question ID, unioned with normalized question text hash; 526 groups, zero train/dev to test overlap). Splits are train 1,794 / dev 593 / test_main 592 scored rows. The `google-gemini-gemma` judge family is held out of training, hyperparameter selection, and calibration; its 122 test rows on held-out questions form `test_transfer`, and 478 rows on train/dev questions are excluded and counted. Hyperparameters (3-value grids per model family) and sigmoid calibration are selected and fit on dev only. The primary model is the dev-selected learned method: highest dev recall at 10% among the six ablation models. Budget rule: `n_review = clamp(floor(frac*N + 0.5), 1, N)` (round-half-up); tie-break is score descending, then `row_id` ascending.

Counts: 4,150 input rows (13 pinned judge files, 8-judge panel), 3,579 with a decisive first verdict, 571 non-decisive first verdicts excluded from scoring and counted.

Error recall at exactly 10% review (n_review: test_main 59 of 592, test_transfer 12 of 122):

| Method | Calls | test_main caught / wrong | Recall | Precision | Unreviewed error rate | Order-consistent wrong caught |
|---|---|---|---|---|---|---|
| **Dev-selected: logreg + reversed** | 2 | **31 / 228** | **13.6%** | 52.5% | 37.0% | 1 / 122 |
| Order-disagreement first | 2 | 38 / 228 | 16.7% | 64.4% | 35.7% | 0 / 122 |
| Length rule | 1 | 24 / 228 | 10.5% | 40.7% | 38.3% | 13 / 122 |
| Seeded random | 1 | 19 / 228 | 8.3% | 32.2% | 39.6% | 5 / 122 |
| HGB + reversed | 2 | 18 / 228 | 7.9% | 30.5% | 39.4% | 7 / 122 |
| HGB, answer only | 1 | 19 / 228 | 8.3% | 32.2% | 39.2% | 11 / 122 |

Full budgets for the dev-selected model on test_main: at 5% it catches 16/228 wrong (7.0%, 30 reviewed); at 20% it catches 62/228 (27.2%, 118 reviewed). Paired bootstrap (500 resamples grouped by question, 10% budget, test_main): vs random +5.3 points (95% CI +0.6 to +11.7); vs length rule +3.1 points (CI includes 0); vs order-disagreement-first -3.1 points (CI includes 0).

Transfer to the held-out judge family (test_transfer, 48 wrong of 122): dev-selected model 2/48 (4.2%), random 5/48 (10.4%), length rule 4/48 (8.3%), order-disagreement-first 5/48 (10.4%). Every transfer interval includes zero. Treat transfer as a negative result: the panel-trained priority does not carry to an unseen judge family at this sample size.

![Held-out judge comparison: recall at 10% review on test_main versus test_transfer per method.](results/model_eval/figures/heldout_judge_comparison.png)

![Ablation at 10% review: answer features, plus judge output, plus reversed verdict, for logistic regression and shallow boosted trees.](results/model_eval/figures/ablation.png)

![Reliability diagram for the dev-selected model on test_main, with the row count annotated in each bin.](results/model_eval/figures/reliability.png)

Reading the ablation honestly: on test_main at 10%, logistic regression goes 16/228 (answer only) to 19/228 (+judge output) to 31/228 (+reversed). The boosted-tree variants stay at or below random at 10% in the reversed block (18/228). The reversed verdict carries most of the signal in the logistic model, and that signal is mostly disagreement, which is why order-consistent recall collapses to 1/122 for the dev-selected model. The best order-consistent catcher at 10% among the cheaper policies is the length rule (13/122, 1 call).

## Two example grades

Caught (rank 2 of 592 by the dev-selected model, score 0.5223): pair `a7544525-7b5b-576a-b1c1-4d178647103f`, judge `claude-3-5-sonnet-20240620`, gold A, first verdict B, reversed verdict normalised to A. The judge disagreed with itself across orders and the first verdict was wrong. Source: `data/raw/JudgeBench_github/outputs/` file for that pair and judge (see `results/judgebench_outputs_manifest.json`).

Missed (rank 592 of 592, score 0.2444): pair `ad74d384-df3b-5255-ac08-b1947e40b97e`, judge `gpt-4o-2024-05-13`, gold A, both verdicts B. The judge was wrong in both orders (order-consistent), and the model ranked this grade last. This is the failure mode the 10% budget narrative must not hide: 121 of 122 order-consistent wrong grades in test_main were not reviewed at 10% under the dev-selected model.

## Second experiment: RewardBench 2 (separate model)

RewardBench 2 is **not** pooled with JudgeBench and the frozen JudgeBench model is not claimed to transfer to it. A separate adapter model is trained on the pinned Skywork-Reward-Llama-3.1-8B per-example scores joined to the pinned dataset by `(subset, id)` (ids alone are not unique). Of 1,865 rows: Ties subset excluded (102, separate protocol), 10 rows without a join, 11 rows tied at the top score excluded from decisive adapter rows, 1,742 kept. Official criterion on supported rows: the correct candidate strictly above all rejected in 1,398 cases, wrong in 355 (ties at the top count as not strictly above).

Separate adapter result (test split, 349 rows, 69 wrong, 1 call-equivalent score): at 10% review the adapter catches 17/69 wrong (24.6%), random catches 6/69 (8.7%), and the reward-margin baseline (smallest top-margin first) catches **26/69 (37.7%)**. The margin baseline wins on this dataset. Details: `results/rewardbench2/metrics.json` and `results/rewardbench2_build_report.json`. The published Ties aggregate for the probe model reproduces exactly (0.7410101264849726); non-Ties reproduction differs by at most 0.0125 due to a tie-handling version difference documented in PROVENANCE.md.

Dataset adapter contract for future sources (`src/judge_triage/adapter.py`): JSONL with a stable candidate-pair id, prompt, two candidate texts, a recorded decision or numeric scores per candidate, and reference labels that stay eval-only. Unlabeled inputs can produce a review queue; measured accuracy requires labels.

## Reproduce

```powershell
pip install -e .[dev]
python scripts/01_reproduce_audit.py
python scripts/02_fetch_judgebench_outputs.py
python -m judge_triage.cli train-eval --judgebench-outputs-dir data/raw/JudgeBench_github/outputs --out-dir results/model_eval --bootstrap 500
python scripts/03_build_rewardbench2.py
python -m judge_triage.cli train-eval --rewardbench2 data/raw/rewardbench2_adapter.jsonl --out-dir results/rewardbench2 --heldout-judge-family none-heldout --bootstrap 500
python -m pytest tests -q
```

One command regenerates all JudgeBench figures offline from the saved predictions:

```powershell
python -m judge_triage.cli figures --predictions results/model_eval/predictions.csv --metrics results/model_eval/metrics.json --out-dir results/model_eval/figures
```

After downloading inputs the full pipeline runs on CPU in minutes and fits in 8 GB RAM. `--synthetic-smoke` runs are labelled pilot/synthetic in metrics and are never reported as results.

## Artifacts

- `results/model_eval/models.joblib`: fitted ablation suite (logistic regression and shallow HistGradientBoosting per feature block, sigmoid calibration fit on dev)
- `results/model_eval/predictions.csv`, `splits.csv`, `metrics.json`: per-row scores for every split and method, frozen splits, full budget tables
- `results/model_eval/figures/`: PNG + SVG + alt text for every figure, regenerated from the saved predictions
- `results/rewardbench2/`: the separate RewardBench 2 experiment (metrics, predictions, splits, fitted adapter suite)
- `results/audit_counts.json`, `results/rewardbench2_probe.json`, `results/judgebench_outputs_manifest.json`: audit and provenance outputs
- `notebooks/01_explore.ipynb`: reads the saved artifacts only; run the CLI first
- `MODEL_CARD.md`: model card. `DATASET_CARD.md`: derived-outputs dataset card with source pointers and licensing limits

## Limitations

- The dev-selected model beats seeded random on test_main at 10% with an interval excluding zero, but does not beat order-disagreement-first, and its advantage over the length rule is not established (interval includes zero).
- Order-consistent wrong grades are the weak spot: 1/122 caught at 10% by the dev-selected model. A two-call disagreement signal cannot find grades where the judge is wrong the same way in both orders.
- Transfer to the held-out judge family is negative at this size (2/48 at 10%, intervals include zero).
- On RewardBench 2 the learned adapter loses to the raw reward margin. Score margins, where available, are a stronger triage signal than answer-shape features.
- The panel covers 8 judge models and 2 response generators (620 underlying pairs, 526 question groups). Results do not generalise beyond that scope without new data.
- Non-decisive first verdicts (571 rows) are excluded from scoring and counted; a deployment queue must route them by a separate rule.

## Related work

JudgeBench supplies the gold pairs and archived judgments used here, with reference flip semantics in its `utils/metrics.py` [1][2]. RewardBench 2 supplies the second-experiment dataset and per-example scores [3][4]. The two-order self-consistency audit pattern follows the general human-audit practice of sampling cases where an automated judge disagrees with itself across presentation orders; no example rows or splits are copied from any external human-audit material.

[1]: https://huggingface.co/datasets/ScalerLab/JudgeBench
[2]: https://github.com/ScalerLab/JudgeBench
[3]: https://huggingface.co/datasets/allenai/reward-bench-2
[4]: https://huggingface.co/datasets/allenai/reward-bench-2-results

## Citation

```bibtex
@misc{judge_triage,
  title = {Judge Triage: Finding Wrong LLM Grades Under a Fixed Review Budget},
  url = {https://github.com/aditya-c7/judge-triage}
}
```
