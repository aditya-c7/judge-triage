# Provenance

All upstream material below was downloaded by `scripts/01_reproduce_audit.py`
into `data/raw/` (gitignored; ~35 MB total). Nothing was trained on any of it.
Re-running the script re-downloads the same pinned revisions and rewrites
`results/audit_counts.json` and `results/rewardbench2_probe.json`.

## JudgeBench (gold labels + archived judgments)

| Source | Pinned revision | License (verbatim string in source) |
|---|---|---|
| Hugging Face dataset `ScalerLab/JudgeBench` - https://huggingface.co/datasets/ScalerLab/JudgeBench | `57dd5e0b9817d07f05ec8f45a91b2ce1e310e308` | `license: mit` (dataset README frontmatter; card also lists `"license":"mit"`) |
| GitHub repo - https://github.com/ScalerLab/JudgeBench | commit `e2c52c284e735e139b3daa61c206ee208f36c461` | No `LICENSE`/`COPYING` file exists in this repo at the pinned commit (`git ls-files` shows none); licensing of the code itself is therefore unstated upstream. The dataset README's `mit` string above is the only license string shipped with the release. |

Files used (sha256, size):

| File | Bytes | sha256 |
|---|---|---|
| HF `data/gpt-00000-of-00001.jsonl` (350 rows, gold labels) | 1,960,188 | `d5106306b38dead1b2e964ecf5534a3e7b2fc4b8d3b8da327599edfcebd76042` |
| HF `data/claude-00000-of-00001.jsonl` (270 rows; downloaded, not audited) | 920,039 | `3b70504588e400613bf5744a20a345da8701b7150be9a30c9db0e6f3d7b70a62` |
| HF `README.md` | 2,704 | `4574f6ad5bb5c8c2a8bd7d357413b010d860f52dcceaea8e78a5c9f4df7a929a` |
| GitHub `outputs/dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=gpt-4o-mini-2024-07-18.jsonl` (archived GPT-4o-mini judgments) | 7,875,448 | `836d45efbae02958a02498f376a965adbf84833497e249de60ff36c419da1b13` |
| GitHub `utils/metrics.py` (reference `flip_judgment` semantics) | 2,329 | `dc17a84fb6cd3cc3dd2d008c6922910e5f0065df13bba2e114a3dfcf405a65c3` |

### Reproduction audit (exact match with spec)

- Join key: `pair_id`. 350/350 gold rows matched, 0 gold-only, 0 judgment-only,
  and the shared fields `label`, `response_model`, `question`, `response_A`,
  `response_B`, `source` agree on every matched pair (0 mismatches).
- Each archived row has exactly 2 judgments: original order, then reversed
  order. The second verdict is flipped back (`A>B`<->`B>A`) to original
  candidate IDs before comparison with the gold `label`, mirroring upstream
  `utils/metrics.py`.
- Reproduced counts: total **350**, consistently correct **169**,
  consistently wrong **90**, disagreements between the two decisive verdicts
  **72**, without two decisive verdicts **19**. These match the expected
  counts exactly, so no `results/discrepancy_report.md` was generated.
- The 19 non-decisive pairs are kept visible rather than dropped: every
  non-decisive verdict is a literal tie `A=B` (26 tie verdicts over both
  orders: 14 in verdict 1, 12 in verdict 2-flipped; raw values over all 700
  verdicts are `A>B` x345, `B>A` x329, `A=B` x26; no missing/null/unparsed
  verdicts occur in this file). Pair IDs are listed in
  `results/audit_counts.json` (`non_decisive_pair_ids`).

## RewardBench 2 probe (verification only)

| Source | Pinned revision | License (verbatim string in source) |
|---|---|---|
| HF dataset `allenai/reward-bench-2` - https://huggingface.co/datasets/allenai/reward-bench-2 | `7ff08853b0d5686e79b13fda8677024f566a104a` | `license: odc-by` (dataset README frontmatter) |
| GitHub repo - https://github.com/allenai/reward-bench | commit `891b11dd9a77412df8fca276c2f0e9ce3ac355e4` | `Apache License / Version 2.0, January 2004` (repo `LICENSE` file) |
| HF results dataset `allenai/reward-bench-2-results` | `b19c7033e964187d12e74a43a07f2d727a3d37e5` | (no card license string; treated as published outputs, not redistributed) |

Probe files (sha256, size): dataset parquet `data/test-00000-of-00001.parquet`
6,973,189 bytes, `c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958`;
dataset `README.md` 8,661 bytes, `4f9f92600767160c6b7b1a3c822361dabfea9ac254f8a152a02cb96ab0650911`;
GitHub `rewardbench/utils.py` 44,798 bytes and GitHub `scripts/run_v2.py` 16,536 bytes (hashes in `results/rewardbench2_probe.json`);
probe model `eval-set/Skywork/Skywork-Reward-Llama-3.1-8B.json` 319 bytes and
`eval-set-scores/Skywork/Skywork-Reward-Llama-3.1-8B.json` 17,267,898 bytes,
`204e9793aaa7507b5449ed7ba2bede0a4c18b315f453c6212ed2bf7f9fb777b9`.
(Full per-file hashes are also embedded in both results JSONs.)

Findings (see `results/rewardbench2_probe.json`):

- Dataset: 1,865 rows (`test` split). Subsets: Factuality 475, Focus 495,
  Math 183, Precise IF 160, Safety 450, Ties 102 (51 `ref:` + 51 `tied:` prompts).
- Candidate -> score mapping: in the per-example scores file each row's
  `scores[i]` list is ordered **chosen candidates first, then rejected**
  (upstream `load_bon_dataset_v2` unrolls `chosen + rejected`); the first
  `num_correct` entries are the correct candidates. Saved score values are
  nested singleton lists (e.g. `[[-1.734375], ...]`); upstream
  `process_single_model` unwraps `raw_score[0]`, and the probe does the same.
- Join validation: the stable key is `id`. Joining scores rows to dataset rows
  by `id`: same 1,865-id set, 0 subset mismatches, 0 `num_correct` mismatches,
  0 score-list-length vs `total_completions` mismatches. **Row position is
  not a safe join**: 10 positional `id` mismatches vs the parquet order.
  Also `len(chosen) == num_correct` and `len(chosen)+len(rejected) ==
  total_completions` hold for every dataset row.
- Aggregate reproduction (CPU, pure Python reimplementation of upstream
  `reroll_and_score_dataset` + `process_single_model`):
  - Ties subset reproduces the published overall score **exactly**
    (0.7410101264849726; components: ref accuracy 0.98039, tied accuracy
    0.86275, correctness-preferred 0.50980, hard 0.43137).
  - Non-Ties subsets: published score = mean of the saved per-example
    `results`, and those saved `results` are all integers 0/1. Re-running the
    pinned-HEAD `reroll_and_score_dataset` instead splits credit
    (1/#tied-maxima) when the first chosen candidate ties at the maximum,
    which changes 7 non-Ties rows (Factuality 1, Focus 2, Precise IF 4;
    plus 1 Ties row). Resulting differences vs published: Factuality
    0.00105, Focus 0.00202, Precise IF 0.01250, Math 0, Safety 0
    (max abs diff 0.0125). I.e. the archived per-example results were produced
    with first-maximum-wins tie handling, while pinned HEAD splits tied-max
    credit - a scoring-version difference, not a join error.

## Main-study judge panel (13 files)

`scripts/02_fetch_judgebench_outputs.py` downloads 13 `arena_hard` files at the
pinned commit above: 8 judge models (claude-3-5-sonnet-20240620,
claude-3-haiku-20240307, gemini-1.5-flash-001, gemini-1.5-pro-001,
gpt-4o-2024-05-13, gpt-4o-mini-2024-07-18, Meta-Llama-3.1-70B-Instruct,
Meta-Llama-3.1-8B-Instruct) judging the GPT-4o pairs (350 each), plus the 5 of
those judges that judge the Claude pairs (270 each); total 4,150 rows. Full
per-file sha256, sizes and row counts: `results/judgebench_outputs_manifest.json`.
Other judge files at the same commit are outside the declared panel.

## RewardBench 2 adapter build

`scripts/03_build_rewardbench2.py` joins the pinned parquet to the pinned
Skywork per-example scores by `(subset, id)` (ids alone are not unique: 1,825
unique ids for 1,865 rows). Supported rows: non-Ties, `num_correct == 1`,
3 rejected. It writes the adapter JSONL and `results/rewardbench2_build_report.json`
(kept / excluded / tie-at-top counts, official strict criterion counts).

## Human-audit example (design inspiration only)

The two-order consistency triage used here (beta: run the judge in both
candidate orders, flip the reversed verdict back, and route disagreements /
non-decisive pairs for human review) follows the general human-audit pattern
of sampling cases where an automated judge is self-inconsistent. No example
rows, splits, or names from any external human-audit material are copied into
this repository.
