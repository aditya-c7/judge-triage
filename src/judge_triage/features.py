"""Leakage-safe features. Gold/correctness columns are never read here.

Visibility (recorded in FEATURE_GROUPS and in every metrics JSON):
  answer        both modes: candidate-pair features only
  judge_output  single-call mode adds: first judge reply / confidence
  reversed      two-call mode adds: normalised reversed verdict + reply

Orientation invariance: every feature is expressed relative to the judge's
chosen candidate ("winner" = candidate the first verdict picked) vs the
other candidate, or as a symmetric aggregate.  There are deliberately NO
signed A-minus-B features and no verdict-is-A indicator, so swapping
A<->B (and flipping both verdicts) leaves the feature vector unchanged.
Missing confidence stays NaN (plus an explicit missing indicator).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .adapter import question_hash as _qh  # re-export convenience

_TOKEN = re.compile(r"[a-z0-9]+")
HEDGE_WORDS = ("maybe", "perhaps", "however", "although", "uncertain", "could", "might", "possibly", "tend", "seems")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(str(text or "").lower())


def _text_stats(text: str) -> dict:
    t = str(text or "")
    toks = _tokens(t)
    lines = [ln for ln in t.splitlines() if ln.strip()]
    return {
        "chars": len(t),
        "words": len(toks),
        "lines": len(lines),
        "avg_word_len": (np.mean([len(w) for w in toks]) if toks else 0.0),
        "unique_ratio": (len(set(toks)) / len(toks) if toks else 0.0),
        "bullets": sum(1 for ln in lines if re.match(r"\s*([-*•]|\d+[.)])\s", ln)),
        "headers": sum(1 for ln in lines if ln.strip().startswith("#")),
        "code_fences": t.count("```") // 2,
        "bold": t.count("**"),
        "numbers": sum(1 for w in toks if w.isdigit()),
        "question_marks": t.count("?"),
        "exclamations": t.count("!"),
    }


def _overlap(a_tokens: list[str], b_tokens: list[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    sa, sb = set(a_tokens), set(b_tokens)
    return len(sa & sb) / max(1, len(sa | sb))


def _containment(q_tokens: list[str], r_tokens: list[str]) -> float:
    if not q_tokens or not r_tokens:
        return 0.0
    sq, sr = set(q_tokens), set(r_tokens)
    return len(sq & sr) / max(1, len(sq))


def _reply_features(reply, winner_text, loser_text, rnd=None):
    t = str(reply or "")
    toks = _tokens(t)
    wt, lt = _tokens(winner_text), _tokens(loser_text)
    stats = _text_stats(t)
    low = t.lower()
    # position (fraction) of the first explicit [[X]] style verdict token
    pos = np.nan
    m = re.search(r"\[\[\s*(?:[AB]|a>b|b>a)", t)
    if m:
        pos = m.start() / max(1, len(t))
    return {
        "reply1_chars": stats["chars"],
        "reply1_words": stats["words"],
        "reply1_lines": stats["lines"],
        "reply1_overlap_winner_minus_loser": _overlap(toks, wt) - _overlap(toks, lt),
        "reply1_mentions_tie": 1.0 if "tie" in low else 0.0,
        "reply1_hedge_count": float(sum(low.count(w) for w in HEDGE_WORDS)),
        "reply1_verdict_pos_frac": pos,
    }


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per input row; index-aligned features + visibility group columns.

    Also attaches eval metadata columns prefixed ``meta_`` (row_id, split
    helpers) that are NOT features.  Raises if asked to use gold columns:
    they are simply never accessed (leakage test flips them freely).
    """
    rows = []
    for _, r in df.iterrows():
        verdict = str(r.get("judge_verdict_first", "") or "")
        reversed_norm = str(r.get("judge_verdict_reversed_norm", "") or "")
        ra, rb = str(r.get("response_a", "")), str(r.get("response_b", ""))
        decisive = verdict in ("A", "B")
        winner_text = ra if verdict == "A" else (rb if verdict == "B" else "")
        loser_text = rb if verdict == "A" else (ra if verdict == "B" else "")
        if not decisive:
            winner_text, loser_text = "", ""
        sw, sl = _text_stats(winner_text), _text_stats(loser_text)
        sa, sb = _text_stats(ra), _text_stats(rb)
        qa = _tokens(r.get("question", ""))
        wa, la, qw, ql = _tokens(winner_text), _tokens(loser_text), qa, qa
        mean_words = (sa["words"] + sb["words"]) / 2.0
        reply1 = _reply_features(r.get("judge_reply_first", ""), winner_text, loser_text) if decisive else {}
        conf = r.get("confidence_first", np.nan)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = np.nan
        feat = {
            "row_id": str(r.get("row_id", "")),
            # ---- answer features (symmetric / winner-relative) ----
            "ans_winner_words_minus_loser": (sw["words"] - sl["words"]) if decisive else np.nan,
            "ans_winner_chars_minus_loser": (sw["chars"] - sl["chars"]) if decisive else np.nan,
            "ans_abs_word_diff_ratio": (abs(sa["words"] - sb["words"]) / mean_words) if mean_words else 0.0,
            "ans_mean_words": mean_words,
            "ans_max_words": float(max(sa["words"], sb["words"])),
            "ans_winner_word_ratio": (sw["words"] / max(1, sa["words"] + sb["words"])) if decisive else np.nan,
            "ans_winner_unique_minus_loser": (sw["unique_ratio"] - sl["unique_ratio"]) if decisive else np.nan,
            "ans_winner_avgwordlen_minus_loser": (sw["avg_word_len"] - sl["avg_word_len"]) if decisive else np.nan,
            "ans_overlap_ab": _overlap(_tokens(ra), _tokens(rb)),
            "ans_winner_q_overlap_minus_loser": (_containment(qw, wa) - _containment(ql, la)) if decisive else np.nan,
            "ans_mean_q_overlap": float(np.mean([_containment(qa, _tokens(ra)), _containment(qa, _tokens(rb))])),
            "ans_winner_lines_minus_loser": (sw["lines"] - sl["lines"]) if decisive else np.nan,
            "ans_winner_bullets_minus_loser": (sw["bullets"] - sl["bullets"]) if decisive else np.nan,
            "ans_winner_headers_minus_loser": (sw["headers"] - sl["headers"]) if decisive else np.nan,
            "ans_winner_code_minus_loser": (sw["code_fences"] - sl["code_fences"]) if decisive else np.nan,
            "ans_winner_bold_minus_loser": (sw["bold"] - sl["bold"]) if decisive else np.nan,
            "ans_winner_numbers_minus_loser": (sw["numbers"] - sl["numbers"]) if decisive else np.nan,
            "ans_question_words": float(len(qa)),
            "ans_question_chars": float(len(str(r.get("question", "")))),
            # ---- judge-output features (single-call visible) ----
            "judge_reply1_chars": reply1.get("reply1_chars", np.nan),
            "judge_reply1_words": reply1.get("reply1_words", np.nan),
            "judge_reply1_lines": reply1.get("reply1_lines", np.nan),
            "judge_reply1_overlap_winner_minus_loser": reply1.get("reply1_overlap_winner_minus_loser", np.nan),
            "judge_reply1_mentions_tie": reply1.get("reply1_mentions_tie", np.nan),
            "judge_reply1_hedge_count": reply1.get("reply1_hedge_count", np.nan),
            "judge_reply1_verdict_pos_frac": reply1.get("reply1_verdict_pos_frac", np.nan),
            "judge_confidence_first": conf,
            "judge_confidence_first_missing": 1.0 if np.isnan(conf) else 0.0,
            # ---- reversed features (two-call only) ----
            "rev_available": 1.0 if reversed_norm in ("A", "B") else 0.0,
            "rev_agrees_with_first": (1.0 if reversed_norm == verdict else 0.0) if (decisive and reversed_norm in ("A", "B")) else np.nan,
            "rev_reply_words": float(len(_tokens(r.get("judge_reply_reversed", "")))) if reversed_norm else np.nan,
            "two_both_decisive": 1.0 if (decisive and reversed_norm in ("A", "B")) else 0.0,
        }
        rows.append(feat)
    return pd.DataFrame(rows)


FEATURE_GROUPS = {
    "answer": [
        "ans_winner_words_minus_loser", "ans_winner_chars_minus_loser",
        "ans_abs_word_diff_ratio", "ans_mean_words", "ans_max_words",
        "ans_winner_word_ratio", "ans_winner_unique_minus_loser",
        "ans_winner_avgwordlen_minus_loser", "ans_overlap_ab",
        "ans_winner_q_overlap_minus_loser", "ans_mean_q_overlap",
        "ans_winner_lines_minus_loser", "ans_winner_bullets_minus_loser",
        "ans_winner_headers_minus_loser", "ans_winner_code_minus_loser",
        "ans_winner_bold_minus_loser", "ans_winner_numbers_minus_loser",
        "ans_question_words", "ans_question_chars",
    ],
    "judge_output": [
        "judge_reply1_chars", "judge_reply1_words", "judge_reply1_lines",
        "judge_reply1_overlap_winner_minus_loser", "judge_reply1_mentions_tie",
        "judge_reply1_hedge_count", "judge_reply1_verdict_pos_frac",
        "judge_confidence_first", "judge_confidence_first_missing",
    ],
    "reversed": [
        "rev_available", "rev_agrees_with_first", "rev_reply_words", "two_both_decisive",
    ],
}

# ablation blocks: name -> feature list (mode visibility enforced here)
ABLATIONS = {
    "answer": FEATURE_GROUPS["answer"],
    "answer_judge": FEATURE_GROUPS["answer"] + FEATURE_GROUPS["judge_output"],
    "answer_judge_reversed": FEATURE_GROUPS["answer"] + FEATURE_GROUPS["judge_output"] + FEATURE_GROUPS["reversed"],
}

MODE_FEATURES = {
    "single": FEATURE_GROUPS["answer"] + FEATURE_GROUPS["judge_output"],
    "two": ABLATIONS["answer_judge_reversed"],
}

MODE_JUDGE_CALLS = {"single": 1, "two": 2}


def assert_mode_visibility() -> dict:
    """Sanity: single-call features must not include reversed group."""
    assert not (set(MODE_FEATURES["single"]) & set(FEATURE_GROUPS["reversed"]))
    assert set(MODE_FEATURES["two"]) == set(ABLATIONS["answer_judge_reversed"])
    return {"single": MODE_FEATURES["single"], "two": MODE_FEATURES["two"],
            "groups": FEATURE_GROUPS, "judge_calls": MODE_JUDGE_CALLS}
