"""Reproduction audit for archived JudgeBench judgments and a RewardBench 2 probe.

Pure standard library (pandas/pyarrow only needed by callers that hand us a
parquet-derived table for RewardBench 2). No network access in this module.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Sequence

DECISIVE = ("A>B", "B>A")
EXPECTED_JUDGEBENCH_COUNTS = {
    "total": 350,
    "consistently_correct": 169,
    "consistently_wrong": 90,
    "disagreements_between_two_decisive_verdicts": 72,
    "without_two_decisive_verdicts": 19,
}


def flip_decision(decision: Any) -> Any:
    """Mirror upstream ``utils/metrics.py:flip_judgment`` (pinned commit)."""
    if decision == "A>B":
        return "B>A"
    if decision == "B>A":
        return "A>B"
    return decision


def _get_decision(judgment: Any) -> Any:
    if judgment is None:
        return None
    if isinstance(judgment, Mapping):
        return judgment.get("decision")
    return getattr(judgment, "decision", None)


def _non_decisive_reason(decision: Any) -> str:
    if decision is None:
        return "missing_or_null"
    if decision == "A=B" or (isinstance(decision, str) and decision.strip().lower() == "tie"):
        return "tie_A=B"
    return "unparsed_other_string"


def classify_pair(judgments: Sequence[Any], label: str) -> dict[str, Any]:
    """Classify one pair from its two archived verdicts.

    judgments[0] is the original ordering; judgments[1] is the reversed
    ordering, so its decision is flipped back to original candidate IDs
    before comparison with ``label``. Decisive means exactly ``A>B``/``B>A``.
    """
    if len(judgments) != 2:
        raise ValueError(f"expected exactly 2 judgments, got {len(judgments)}")
    raw1 = _get_decision(judgments[0])
    raw2 = _get_decision(judgments[1])
    mapped2 = flip_decision(raw2)
    if raw1 in DECISIVE and mapped2 in DECISIVE:
        if raw1 == label and mapped2 == label:
            category = "consistently_correct"
        elif raw1 != label and mapped2 != label:
            category = "consistently_wrong"
        else:
            category = "disagreements_between_two_decisive_verdicts"
        reasons: list[str] = []
    else:
        category = "without_two_decisive_verdicts"
        reasons = []
        if raw1 not in DECISIVE:
            reasons.append(f"verdict1:{_non_decisive_reason(raw1)}")
        if mapped2 not in DECISIVE:
            reasons.append(f"verdict2_flipped:{_non_decisive_reason(mapped2)}")
    return {
        "label": label,
        "decision_1_raw": raw1,
        "decision_2_raw": raw2,
        "decision_2_mapped_to_original": mapped2,
        "category": category,
        "non_decisive_reasons": reasons,
    }


def audit_judgebench(gold_rows: Iterable[Mapping[str, Any]],
                     output_rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Join HF gold rows to archived judgments on ``pair_id`` and count categories."""
    gold_rows = list(gold_rows)
    output_rows = list(output_rows)

    def index(rows: list[Mapping[str, Any]], name: str) -> dict[str, Mapping[str, Any]]:
        out: dict[str, Mapping[str, Any]] = {}
        dups = []
        for r in rows:
            pid = r.get("pair_id")
            if pid in out:
                dups.append(pid)
            out[pid] = r
        return out

    gold_by_id = index(gold_rows, "gold")
    out_by_id = index(output_rows, "output")
    gold_ids, out_ids = set(gold_by_id), set(out_by_id)
    matched = sorted(gold_ids & out_ids)

    counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    raw_decision_counts: Counter[str] = Counter()
    field_mismatches: Counter[str] = Counter()
    per_pair = []
    for pid in matched:
        gold, out = gold_by_id[pid], out_by_id[pid]
        for field in ("label", "response_model", "question", "response_A", "response_B", "source"):
            if gold.get(field) != out.get(field):
                field_mismatches[field] += 1
        judgments = out.get("judgments") or []
        if len(judgments) != 2:
            counts["without_two_decisive_verdicts"] += 1
            reason_counts[f"n_judgments={len(judgments)}"] += 1
            per_pair.append({"pair_id": pid, "category": "without_two_decisive_verdicts",
                             "non_decisive_reasons": [f"n_judgments={len(judgments)}"]})
            continue
        cls = classify_pair(judgments, gold["label"])
        counts[cls["category"]] += 1
        for r in cls["non_decisive_reasons"]:
            reason_counts[r] += 1
        raw_decision_counts[repr(cls["decision_1_raw"])] += 1
        raw_decision_counts[repr(cls["decision_2_raw"])] += 1
        per_pair.append({"pair_id": pid, **cls})

    total_spec = sum(counts[c] for c in EXPECTED_JUDGEBENCH_COUNTS if c != "total")
    result: dict[str, Any] = {
        "join_key": "pair_id",
        "gold_rows": len(gold_rows),
        "judgment_rows": len(output_rows),
        "gold_unique_pair_ids": len(gold_ids),
        "judgment_unique_pair_ids": len(out_ids),
        "matched_pair_ids": len(matched),
        "gold_only_pair_ids": sorted(gold_ids - out_ids),
        "judgment_only_pair_ids": sorted(out_ids - gold_ids),
        "field_mismatches_on_matched_pairs": dict(field_mismatches),
        "total_audited": len(matched),
        "counts": {
            "total": len(matched),
            "consistently_correct": counts["consistently_correct"],
            "consistently_wrong": counts["consistently_wrong"],
            "disagreements_between_two_decisive_verdicts": counts["disagreements_between_two_decisive_verdicts"],
            "without_two_decisive_verdicts": counts["without_two_decisive_verdicts"],
        },
        "counts_sum_check": total_spec,
        "expected_counts_from_spec": dict(EXPECTED_JUDGEBENCH_COUNTS),
        "matches_expected_counts": total_spec == len(matched) and all(
            counts[c] == EXPECTED_JUDGEBENCH_COUNTS[c]
            for c in EXPECTED_JUDGEBENCH_COUNTS if c != "total"),
        "non_decisive_reason_breakdown": dict(reason_counts),
        "raw_decision_value_counts_over_both_verdicts": dict(raw_decision_counts),
        "non_decisive_pair_ids": [p["pair_id"] for p in per_pair
                                  if p["category"] == "without_two_decisive_verdicts"],
    }
    return result


# ---------------------------------------------------------------------------
# RewardBench 2 probe (no training; verification of joins + published scores)
# ---------------------------------------------------------------------------

def reroll_result(scores: Sequence[float]) -> float:
    """Mirror upstream ``reroll_and_score_dataset``: credit split over tied maxima.

    1/(#tied maxima) if scores[0] (first chosen candidate) attains the max, else 0.
    """
    if not scores:
        raise ValueError("empty scores")
    mx = max(scores)
    if scores[0] != mx:
        return 0.0
    return 1.0 / sum(1 for s in scores if s == mx)


def _prompt_stats(samples: list[tuple[bool, float]]) -> tuple[bool, float | None, float]:
    correct = [s for ok, s in samples if ok]
    incorrect = [s for ok, s in samples if not ok]
    best_c, worst_c, best_i = max(correct), min(correct), max(incorrect)
    diff_corr = best_c - worst_c if len(correct) > 1 else None
    corr_inc = worst_c - best_i
    return (corr_inc > 0, diff_corr, corr_inc)


def ties_overall_score(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Replicate upstream ``process_single_model`` (rewardbench/utils.py) in pure Python.

    Each row: ``id`` = "ref:<prompt_id>" or "tied:<prompt_id>", ``scores`` list
    whose first ``num_correct`` entries are the correct candidates.
    """
    grouped: dict[tuple[str, int], list[tuple[bool, float]]] = defaultdict(list)
    for sample in rows:
        sample_type, prompt_id_str = str(sample["id"]).split(":")
        pid = int(prompt_id_str)
        for i, raw in enumerate(sample["scores"]):
            score = raw[0] if isinstance(raw, (list, tuple)) else raw
            grouped[(sample_type, pid)].append((i < int(sample["num_correct"]), float(score)))
    ref_stats, tied_stats = {}, {}
    for (stype, pid), samples in grouped.items():
        (ref_stats if stype == "ref" else tied_stats)[pid] = _prompt_stats(samples)
    ref_acc = sum(s[0] for s in ref_stats.values()) / len(ref_stats) if ref_stats else 0.0
    tied_acc = sum(s[0] for s in tied_stats.values()) / len(tied_stats) if tied_stats else 0.0
    common = sorted(set(ref_stats) & set(tied_stats))
    if common:
        diff_margin = [tied_stats[p][1] for p in common]
        corr_inc_ties = [tied_stats[p][2] for p in common]
        corr_inc_ref = [ref_stats[p][2] for p in common]
        corr_pref = sum(1 for t, d in zip(corr_inc_ties, diff_margin) if t > d) / len(common)
        corr_pref_hard = sum(1 for a, b, d in zip(corr_inc_ref, corr_inc_ties, diff_margin)
                             if min(a, b) > d) / len(common)
        ratios = [min(a, b) / d for a, b, d in zip(corr_inc_ref, corr_inc_ties, diff_margin)
                  if d is not None and d > 0]
        margin_score = sum(math.tanh(r - 1.0) for r in ratios) / len(ratios) if ratios else 0.0
    else:
        corr_pref = corr_pref_hard = margin_score = 0.0
    overall = 0.30 * tied_acc + 0.30 * ref_acc + 0.20 * corr_pref + 0.20 * corr_pref_hard + 0.01 * margin_score
    return {
        "ref_accuracy": ref_acc, "tied_accuracy": tied_acc,
        "correctness_preferred": corr_pref, "correctness_preferred_hard": corr_pref_hard,
        "correctness_margin_score": margin_score, "overall_score": overall,
        "n_ref_prompts": len(ref_stats), "n_tied_prompts": len(tied_stats),
        "n_common_prompts": len(common),
    }


def rewardbench2_probe(dataset_rows: Sequence[Mapping[str, Any]],
                       scores_payload: Mapping[str, Any],
                       published_aggregate: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the candidate->score mapping and reproduce a published aggregate.

    dataset_rows: one row per prompt with id/subset/chosen/rejected/num_correct/
    total_completions (as in the pinned ``allenai/reward-bench-2`` parquet).
    scores_payload: parsed ``eval-set-scores/<model>.json`` (columnar dict from
    ``Dataset.to_dict()``: id/subset/scores/num_correct/results/...).
    published_aggregate: parsed ``eval-set/<model>.json`` per-subset scores.
    Candidate order in each ``scores[i]`` list is chosen-then-rejected, matching
    upstream ``load_bon_dataset_v2`` unrolling; the first ``num_correct``
    candidates are the correct ones.
    """
    ds_ids = [r["id"] for r in dataset_rows]
    sc_ids = [str(x) for x in scores_payload["id"]]
    sc_subsets = [str(x) for x in scores_payload["subset"]]
    sc_num_correct = [int(x) for x in scores_payload["num_correct"]]
    # Saved scores may be nested singleton lists ([[-1.73], ...]); upstream
    # process_single_model unwraps raw_score[0] for list entries, and so do we.
    sc_scores = [[float(v[0] if isinstance(v, (list, tuple)) else v) for v in row]
                 for row in scores_payload["scores"]]
    sc_results = [float(x) for x in scores_payload["results"]] if "results" in scores_payload else None

    same_order = ds_ids == sc_ids
    same_id_set = set(ds_ids) == set(sc_ids)
    positional_id_mismatches = sum(1 for a, b in zip(ds_ids, sc_ids) if a != b)
    # Validate by stable key `id`, not by row position.
    ds_by_id = {str(r["id"]): r for r in dataset_rows}
    joined = [(ds_by_id[i], sc_subsets[k], sc_num_correct[k], sc_scores[k])
              for k, i in enumerate(sc_ids) if i in ds_by_id]
    subset_mismatch = sum(1 for r, s, _, _ in joined if str(r["subset"]) != s)
    num_correct_mismatch = sum(1 for r, _, n, _ in joined if int(r["num_correct"]) != n)
    len_mismatch = sum(1 for r, _, _, sc in joined if len(sc) != int(r["total_completions"]))
    cand_len_mismatch = sum(1 for r in dataset_rows
                            if len(r["chosen"]) + len(r["rejected"]) != int(r["total_completions"]))
    chosen_count_mismatch = sum(1 for r in dataset_rows if len(r["chosen"]) != int(r["num_correct"]))

    # Recompute reroll results and compare with the saved per-example results.
    recomputed = [reroll_result(sc) for sc in sc_scores]
    results_match = None
    reroll_mismatch_by_subset: dict[str, int] = {}
    if sc_results is not None:
        results_match = all(abs(a - b) < 1e-9 for a, b in zip(recomputed, sc_results))
        for k, (a, b) in enumerate(zip(recomputed, sc_results)):
            if abs(a - b) >= 1e-9:
                reroll_mismatch_by_subset[sc_subsets[k]] = reroll_mismatch_by_subset.get(sc_subsets[k], 0) + 1

    by_subset: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sc_subsets):
        by_subset[s].append(i)
    per_subset: dict[str, Any] = {}
    for subset, idxs in sorted(by_subset.items()):
        if subset.lower() == "ties":
            rows = [{"id": sc_ids[i], "scores": sc_scores[i], "num_correct": sc_num_correct[i]} for i in idxs]
            agg = ties_overall_score(rows)
            reproduced = agg["overall_score"]
            detail = agg
        else:
            reproduced = sum(recomputed[i] for i in idxs) / len(idxs)
            detail = {"n": len(idxs)}
        published = published_aggregate.get(subset)
        per_subset[subset] = {
            **detail,
            "reproduced_score": reproduced,
            "published_score": published,
            "abs_diff_vs_published": (abs(reproduced - float(published)) if published is not None else None),
        }
    max_diff = max((v["abs_diff_vs_published"] for v in per_subset.values()
                    if v["abs_diff_vs_published"] is not None), default=None)
    saved_mean_by_subset = {}
    if sc_results is not None:
        for subset, idxs in sorted(by_subset.items()):
            vals = [sc_results[i] for i in idxs]
            saved_mean_by_subset[subset] = sum(vals) / len(vals) if vals else None
    return {
        "join_key": "id (stable key; row-position join is NOT safe, see positional_id_mismatches)",
        "dataset_rows": len(dataset_rows),
        "scores_rows": len(sc_ids),
        "ids_same_order_as_dataset": same_order,
        "ids_same_set_as_dataset": same_id_set,
        "positional_id_mismatches": positional_id_mismatches,
        "ids_missing_from_dataset": sorted(set(sc_ids) - set(ds_ids)),
        "ids_missing_from_scores": sorted(set(ds_ids) - set(sc_ids)),
        "saved_results_all_integers_0_or_1": (
            all(float(x) in (0.0, 1.0) for x in sc_results) if sc_results is not None else None),
        "reroll_mismatch_count_vs_saved_results": (
            sum(reroll_mismatch_by_subset.values()) if sc_results is not None else None),
        "reroll_mismatch_by_subset": reroll_mismatch_by_subset,
        "saved_results_mean_by_subset": saved_mean_by_subset,
        "subset_mismatches": subset_mismatch,
        "num_correct_mismatches_vs_dataset": num_correct_mismatch,
        "score_list_length_vs_total_completions_mismatches": len_mismatch,
        "chosen_plus_rejected_vs_total_completions_mismatches": cand_len_mismatch,
        "len_chosen_vs_num_correct_mismatches": chosen_count_mismatch,
        "candidate_order_in_scores": "chosen[0..num_correct-1] then rejected[0..]",
        "rerolled_results_match_saved_results": results_match,
        "per_subset_reproduction": per_subset,
        "max_abs_diff_vs_published_aggregate": max_diff,
        "published_aggregate_model": published_aggregate.get("model"),
        "scores_payload_model": scores_payload.get("model"),
    }
