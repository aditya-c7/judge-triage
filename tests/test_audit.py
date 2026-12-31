"""Unit tests for the reproduction audit (synthetic rows only, no downloads)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge_triage.audit import (  # noqa: E402
    audit_judgebench,
    classify_pair,
    flip_decision,
    reroll_result,
    rewardbench2_probe,
    ties_overall_score,
)


def _pair(pid, label, d1, d2):
    return {
        "pair_id": pid, "label": label, "response_model": "m", "question": "q",
        "response_A": "a", "response_B": "b", "source": "s",
        "judgments": [{"decision": d1}, {"decision": d2}],
    }


def test_flip_decision():
    assert flip_decision("A>B") == "B>A"
    assert flip_decision("B>A") == "A>B"
    assert flip_decision("A=B") == "A=B"
    assert flip_decision(None) is None


def test_classify_pair_reversed_verdict_mapped_back():
    # Second verdict is given in reversed candidate order: raw "B>A" means
    # original "A>B" after flipping back.
    assert classify_pair([{"decision": "A>B"}, {"decision": "B>A"}], "A>B")["category"] == "consistently_correct"
    assert classify_pair([{"decision": "B>A"}, {"decision": "A>B"}], "A>B")["category"] == "consistently_wrong"
    assert classify_pair([{"decision": "A>B"}, {"decision": "A>B"}], "A>B")["category"] == \
        "disagreements_between_two_decisive_verdicts"
    cls = classify_pair([{"decision": "A=B"}, {"decision": "B>A"}], "A>B")
    assert cls["category"] == "without_two_decisive_verdicts"
    assert cls["non_decisive_reasons"] == ["verdict1:tie_A=B"]


def test_audit_judgebench_counts_and_join():
    gold = [
        {k: v for k, v in _pair("p1", "A>B", "A>B", "B>A").items() if k != "judgments"},
        {k: v for k, v in _pair("p2", "B>A", "A>B", "B>A").items() if k != "judgments"},
        {k: v for k, v in _pair("p3", "A>B", "A>B", "A>B").items() if k != "judgments"},
        {k: v for k, v in _pair("p4", "A>B", "A=B", "B>A").items() if k != "judgments"},
    ]
    outputs = [
        _pair("p1", "A>B", "A>B", "B>A"),
        _pair("p2", "B>A", "A>B", "B>A"),
        _pair("p3", "A>B", "A>B", "A>B"),
        _pair("p4", "A>B", "A=B", "B>A"),
        _pair("pX", "A>B", "A>B", "B>A"),
    ]
    out = audit_judgebench(gold, outputs)
    assert out["matched_pair_ids"] == 4
    assert out["judgment_only_pair_ids"] == ["pX"]
    assert out["counts"] == {
        "total": 4, "consistently_correct": 1, "consistently_wrong": 1,
        "disagreements_between_two_decisive_verdicts": 1, "without_two_decisive_verdicts": 1,
    }
    assert out["non_decisive_pair_ids"] == ["p4"]


def test_reroll_result_tie_credit_split():
    assert reroll_result([2.0, 1.0]) == 1.0
    assert reroll_result([1.0, 2.0]) == 0.0
    assert reroll_result([2.0, 2.0, 1.0]) == 0.5


def test_ties_overall_score_hand_computed():
    rows = [
        {"id": "ref:1", "scores": [3.0, 1.0], "num_correct": 1},
        {"id": "tied:1", "scores": [3.0, 2.5, 1.0], "num_correct": 2},
    ]
    agg = ties_overall_score(rows)
    # ref_acc=1, tied_acc=1; tied diff-correct margin=0.5, correct-incorrect=1.5
    # -> correctness_preferred=1, _hard=1, no spread ratio term (margin diff>0? diff=0.5>0
    # gives tanh(min(2,1.5)/0.5 - 1)=tanh(2)); overall per upstream weights.
    import math
    expected = 0.30 + 0.30 + 0.20 + 0.20 + 0.01 * math.tanh(2.0)
    assert abs(agg["overall_score"] - expected) < 1e-12


def test_rewardbench2_probe_join_by_id_not_position():
    dataset = [
        {"id": "b", "subset": "Math", "chosen": ["c1"], "rejected": ["r1"],
         "num_correct": 1, "total_completions": 2},
        {"id": "a", "subset": "Math", "chosen": ["c2"], "rejected": ["r2"],
         "num_correct": 1, "total_completions": 2},
    ]
    scores = {"id": ["a", "b"], "subset": ["Math", "Math"], "num_correct": [1, 1],
              "scores": [[[5.0], [1.0]], [[1.0], [5.0]]], "results": [1, 0],
              "model": "synthetic"}
    aggregate = {"Math": 0.5, "model": "synthetic"}
    probe = rewardbench2_probe(dataset, scores, aggregate)
    assert probe["ids_same_set_as_dataset"] is True
    assert probe["ids_same_order_as_dataset"] is False
    assert probe["positional_id_mismatches"] == 2
    assert probe["subset_mismatches"] == 0
    assert probe["rerolled_results_match_saved_results"] is True
    assert probe["per_subset_reproduction"]["Math"]["abs_diff_vs_published"] == 0.0
