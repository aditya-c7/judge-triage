<div align="center">

# Judge Triage

### Predicting which LLM grades need human review

*Fixed review budgets. Saved verdicts only. Gold labels enter at evaluation, never as features.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)](https://pytest.org/)

</div>

## What this project tests

An automated judge grades every pair of candidate answers, but humans can review only a small share of those grades. This project ranks saved grades by their estimated probability of being wrong, so a fixed review budget is spent on the grades most likely to be wrong.

Error recall is the share of wrong grades caught: wrong grades caught divided by all wrong grades.

## Result at a 10% review budget

**Learned triage caught 31 of 228 wrong grades. Order disagreement caught more (38).**

59 of 592 test grades were reviewed. Frozen test split, exact budget rule (round-half-up), deterministic tie-break by score then row id.

| Policy | Calls | Wrong caught | Error recall |
| --- | --- | --- | --- |
| Learned triage (dev-selected) | 2 | 31/228 | 13.6% |
| Order disagreement | 2 | 38/228 | 16.7% |
| Answer-length rule | 1 | 24/228 | 10.5% |
| Seeded random review | 1 | 19/228 | 8.3% |

Two limits, in plain language. For an unseen judge family, learned triage caught **2 of 48** wrong grades. Where the judge picked the same answer in both orders, it caught **1 of 122** wrong grades. The paired bootstrap difference against random is +5.3 points (95% CI +0.6 to +11.7, grouped by question). Against the length rule and against order disagreement, the interval includes zero.

![Line chart: fraction of wrong grades caught against fraction reviewed. At 10 percent reviewed, learned triage catches 31 of 228 wrong grades.](results/model_eval/figures/cumulative_errors_caught.png)

Curve: wrong grades caught as the reviewed share grows from 0% to 100% (main test, denominator 228 wrong grades).

## Method

Each saved grade gets a risk score: the estimated probability that the grade is wrong. Grades are ranked and the top 10% go to human review. Single-call mode (1 judge call) uses the candidate answers and first verdict only. Two-call mode (2 calls) adds the reversed-order verdict, mapped back to original candidate IDs, with agreement recorded explicitly.

Rows are grouped by underlying question before splitting, so one question never appears in both training and test. One judge family is held out of training, model selection, and calibration, and forms a separate transfer test. Hyperparameters and sigmoid calibration use development data only. The dev-selected primary model is logistic regression with answer, judge-output, and reversed-verdict features.

![Workflow diagram: saved verdicts, flip reversed verdict back, risk model score, review queue at top 10 percent, reference-based evaluation.](results/model_eval/figures/workflow.png)

Workflow: saved verdicts become a ranked review queue, and reference labels are used only to evaluate the queue.

## Reproduce offline

```powershell
pip install -e .[dev]
python scripts/01_reproduce_audit.py
python scripts/02_fetch_judgebench_outputs.py
python -m judge_triage.cli train-eval --judgebench-outputs-dir data/raw/JudgeBench_github/outputs --out-dir results/model_eval --bootstrap 500
python scripts/03_build_rewardbench2.py
python -m judge_triage.cli train-eval --rewardbench2 data/raw/rewardbench2_adapter.jsonl --out-dir results/rewardbench2 --heldout-judge-family none-heldout --bootstrap 500
python -m pytest tests -q
```

Regenerate every JudgeBench figure from the saved predictions (offline, no retraining):

```powershell
python -m judge_triage.cli figures --predictions results/model_eval/predictions.csv --metrics results/model_eval/metrics.json --out-dir results/model_eval/figures
```

## Details and full tables

## Source audit

![Bar chart of 350 pairs: 169 consistently correct, 90 consistently wrong, 72 disagreements, 19 without two decisive verdicts.](results/model_eval/figures/four_category_audit.png)

Audit: 169 consistently correct, 90 consistently wrong in both orders, 72 disagreements, 19 without two decisive verdicts (all ties).

<details>
<summary>Protocol, counts, and provenance</summary>

The archived GPT-4o-mini judge on the GPT-4o answer pairs reproduces exactly after mapping the reversed verdict back to original candidate IDs.

Joins on `pair_id` match 350 of 350 with zero field mismatches. Pinned revisions, file hashes, and licenses: [PROVENANCE.md](PROVENANCE.md). Counts: [results/audit_counts.json](results/audit_counts.json).

Main-study counts: 4,150 input rows from 13 pinned judge files (8-judge panel), 3,579 with a decisive first verdict, 571 non-decisive first verdicts excluded from scoring and counted. Splits: train 1,794, dev 593, main test 592, transfer test 122, held-out-judge rows on train/dev questions excluded 478. Question groups: 526, with zero train/dev to test overlap. Budget tables at 5%, 10%, and 20%, plus bootstrap intervals: [results/model_eval/metrics.json](results/model_eval/metrics.json). Per-row scores: [results/model_eval/predictions.csv](results/model_eval/predictions.csv). Frozen splits: [results/model_eval/splits.csv](results/model_eval/splits.csv).

</details>

## Transfer to an unseen judge family

![Grouped horizontal bars: error recall at 10% review for learned triage, order disagreement, answer-length rule, and random review, on the main test and on an unseen judge family.](results/model_eval/figures/heldout_judge_comparison.png)

Transfer: error recall at 10% review on the main test (blue) versus held-out questions judged by an unseen judge family (orange).

<details>
<summary>Transfer counts</summary>

Counts behind the bars (10% review): learned triage 31/228 main, 2/48 unseen. Order disagreement 38/228 and 5/48. Answer-length rule 24/228 and 4/48. Random review 19/228 and 5/48. Every transfer interval includes zero. This is a negative result at this sample size.

</details>

## Ablations and the other learned variants

![Grouped horizontal bars for six learned variants and three baselines: error recall at 10% review on the main test and the unseen judge family.](results/model_eval/figures/ablation.png)

Ablation: answer features, plus judge output, plus reversed call, for logistic regression and shallow boosted trees.

<details>
<summary>Ablation counts</summary>

Main test at 10% (228 wrong grades): LogReg answers 16/228 (7.0%), LogReg + judge output 19/228 (8.3%), LogReg + reversed call 31/228 (13.6%, the dev-selected model). Boosted trees: 19/228 (8.3%), 15/228 (6.6%), 18/228 (7.9%). The reversed verdict carries most of the logistic signal, and that signal is mostly disagreement: the dev-selected model catches 1/122 order-consistent wrong grades, while the answer-length rule catches 13/122 with 1 call. At 5% and 20% review the dev-selected model catches 16/228 (7.0%) and 62/228 (27.2%) on the main test.

</details>

## Calibration

![Reliability diagram: observed error rate against mean predicted probability of error, with the row count annotated in each bin.](results/model_eval/figures/reliability.png)

Calibration: sigmoid fit on development data only, scored on the main test, with bin counts annotated.

<details>
<summary>Calibration notes and example grades</summary>

Scores are shallow and concentrated (bin means from 0.30 to 0.48), and one mid bin deviates from the diagonal. Calibration is monotone, so it does not change the ranking or any budget count in this study. Example grades: a caught case (rank 2, order disagreement, pair `a7544525-7b5b-576a-b1c1-4d178647103f`) and a missed case (rank 592 of 592, wrong in both orders, pair `ad74d384-df3b-5255-ac08-b1947e40b97e`) are documented with source pointers in the artifacts.

</details>

<details>
<summary>RewardBench 2 (separate experiment, separate model)</summary>

RewardBench 2 is not pooled with the main study, and no transfer from the frozen model is claimed. A separate adapter model is trained on pinned per-example reward scores (Skywork-Reward-Llama-3.1-8B) joined by `(subset, id)`.

Build: 1,865 rows in, Ties subset excluded (102, separate protocol), 10 rows without a join, 11 tied at the top score excluded from decisive rows, 1,742 kept. Official criterion on supported rows: correct candidate strictly above all rejected in 1,398 cases, wrong in 355.

Test result at 10% review (349 rows, 69 wrong): the separate adapter catches 17/69 (24.6%), seeded random catches 6/69 (8.7%), and the reward-margin baseline catches 26/69 (37.7%). The margin baseline wins on this dataset. Artifacts: [results/rewardbench2/metrics.json](results/rewardbench2/metrics.json), [results/rewardbench2/predictions.csv](results/rewardbench2/predictions.csv), [results/rewardbench2_build_report.json](results/rewardbench2_build_report.json). The published Ties aggregate reproduces exactly (0.7410101264849726); the largest non-Ties difference is 0.0125 from a tie-handling version change, documented in [PROVENANCE.md](PROVENANCE.md).

</details>

<details>
<summary>Artifacts, limits, and related work</summary>

Artifacts: fitted model suites in `results/model_eval/models.joblib` and `results/rewardbench2/models.joblib`; per-row predictions, frozen splits, and metrics JSON in both result folders; PNG, SVG, and alt-text files for every figure in `results/model_eval/figures/`; exploration notebook in [notebooks/01_explore.ipynb](notebooks/01_explore.ipynb) (reads saved artifacts only); model card in [MODEL_CARD.md](MODEL_CARD.md); derived-outputs dataset card in [DATASET_CARD.md](DATASET_CARD.md).

Limits: the learned model does not beat order disagreement at 10%, order-consistent wrong grades are mostly missed, transfer to an unseen judge family is negative at this size, and the RewardBench 2 adapter loses to the raw reward margin. The panel covers 8 judge models, 2 answer generators, and 526 question groups.

Related work: JudgeBench [dataset](https://huggingface.co/datasets/ScalerLab/JudgeBench) and [repository](https://github.com/ScalerLab/JudgeBench), whose `utils/metrics.py` defines the flip semantics used here. RewardBench 2 [dataset](https://huggingface.co/datasets/allenai/reward-bench-2) and [per-example results](https://huggingface.co/datasets/allenai/reward-bench-2-results). The two-order audit follows the general practice of sampling cases where a judge disagrees with itself across presentation orders; no rows or splits are copied from external human-audit material.

Citation:

```bibtex
@misc{judge_triage,
  title = {Judge Triage: Finding Wrong LLM Grades Under a Fixed Review Budget},
  url = {https://github.com/aditya-c7/judge-triage}
}
```

</details>
