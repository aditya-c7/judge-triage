import json

import numpy as np
import pandas as pd
import pytest

from judge_triage.adapter import (SchemaError, canonicalize, join_judge_outputs,
                                  load_judgebench_outputs_dir, load_rewardbench2_jsonl,
                                  normalize_winner)


def test_normalize_winner_variants():
    assert normalize_winner("A>B") == "A"
    assert normalize_winner("B>A") == "B"
    assert normalize_winner("A=B") == "TIE"
    assert normalize_winner("[[B>>A]]") == "B"
    assert normalize_winner("Output (a)") == "A"
    assert normalize_winner(None) == ""
    assert normalize_winner("garbage") == ""


def test_canonicalize_missing_verdict_column_errors_clearly():
    df = pd.DataFrame([{"question": "q", "response_A": "a", "response_B": "b", "label": "A>B",
                        "pair_id": "p1", "source": "s", "original_id": "1"}])
    with pytest.raises(SchemaError, match="judge_verdict_first"):
        canonicalize(df)


def test_join_stub(tmp_path):
    pairs = pd.DataFrame([{"pair_id": "p1", "question": "q", "response_A": "a", "response_B": "b",
                           "label": "A>B", "source": "s", "original_id": "1"}])
    verdicts = pd.DataFrame([{"pair_id": "p1", "judge_verdict_first": "B>A",
                              "judge_name": "stub", "judge_model": "stub-model"}])
    joined = join_judge_outputs(pairs, verdicts)
    assert joined.iloc[0]["judge_verdict_first"] == "B"
    assert joined.iloc[0]["gold_label"] == "A"


def test_load_judgebench_outputs_dir_flips_reversed(tmp_path):
    rec = {"pair_id": "p1", "original_id": "9", "source": "mmlu-pro-math", "question": "q?",
           "response_model": "gen", "response_A": "aaa", "response_B": "bbb", "label": "A>B",
           "judge_name": "arena_hard",
           "judgments": [
               {"judgment": {"judge_model": "judge-x", "prompt": "", "response": "[[A]]"}, "decision": "A>B"},
               {"judgment": {"judge_model": "judge-x", "prompt": "", "response": "[[B]]"}, "decision": "A>B"},
           ]}
    f = tmp_path / "dataset=judgebench,response_model=gen,judge_name=arena_hard,judge_model=judge-x.jsonl"
    f.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    df = load_judgebench_outputs_dir(str(tmp_path))
    assert len(df) == 1
    # second call presented (B,A) and said A>B i.e. original B wins -> normalised "B"
    assert df.iloc[0]["judge_verdict_reversed_norm"] == "B"
    assert df.iloc[0]["judge_verdict_first"] == "A"


def test_rewardbench2_adapter(tmp_path):
    path = tmp_path / "rb2.jsonl"
    rec = {"id": "r1", "prompt": "q?", "chosen": "good", "rejected": "bad",
           "score_a": 2.0, "score_b": 0.5, "label": "A"}
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    df = load_rewardbench2_jsonl(str(path))
    assert df.iloc[0]["row_id"] == "rb2::r1"
    assert df.iloc[0]["judge_verdict_first"] == "A"
    assert df.iloc[0]["reward_margin"] == pytest.approx(1.5)
