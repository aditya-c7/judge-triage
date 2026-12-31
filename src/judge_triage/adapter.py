"""Loaders / adapters into one canonical joined schema.

Canonical columns (one row = one pair x one judge, presentation order 1):
  row_id, pair_id, source, original_id, question, response_model,
  response_a, response_b,
  gold_label            eval-only: "A"/"B" (winner in original orientation)
  judge_name, judge_model, judge_family,
  judge_verdict_first   "A"/"B"/"TIE"/"" (missing) for call 1 (A,B order)
  judge_reply_first, confidence_first (float, NaN if unavailable),
  judge_verdict_reversed_norm  "A"/"B"/"TIE"/"" mapped back to original
                               orientation for call 2 (presented B,A);
                               "" when no second call exists,
  judge_reply_reversed, confidence_reversed,
  reward_margin         NaN unless a reward/score judge supplied scores
  is_first_decisive     derived in features/eval helpers, not here

Sources accepted:
  * A joined CSV/Parquet/JSONL with alias column names (see ALIASES).
  * JudgeBench GitHub-style outputs directory: JSONL files whose records
    embed the pair plus a ``judgments`` list; judgments[0] is the original
    order call, judgments[1] (if present) is the reversed-order call and
    is normalised by flipping A<->B.  Decisions seen in the wild include
    "A>B", "B>A", "A=B", "B=A", None.
  * JudgeBench Hugging Face base pairs via the optional ``datasets``
    dependency.  Those rows carry NO judge verdict, so they are not
    scoreable alone; load_canonical() raises a clear error if a frame
    has no judge verdict column at all.
  * RewardBench2-style JSONL (separate experiment, see
    load_rewardbench2_jsonl): stable ``id``, prompt, two candidates and
    numeric scores; gold labels stay eval-only.

Gold/correctness columns are *eval-only*: features.py never reads them.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [
    "row_id", "pair_id", "source", "original_id", "question", "response_model",
    "response_a", "response_b", "gold_label",
    "judge_name", "judge_model", "judge_family",
    "judge_verdict_first", "judge_reply_first", "confidence_first",
    "judge_verdict_reversed_norm", "judge_reply_reversed", "confidence_reversed",
    "reward_margin",
]

ALIASES = {
    "row_id": ["row_id", "id", "example_id"],
    "pair_id": ["pair_id", "pairId"],
    "source": ["source", "dataset_source", "category"],
    "original_id": ["original_id", "original_question_id", "question_id", "qid"],
    "question": ["question", "prompt", "input", "instruction"],
    "response_model": ["response_model", "generator", "generator_model"],
    "response_a": ["response_A", "response_1", "Response 1", "response_a", "candidate_a", "chosen_text_a"],
    "response_b": ["response_B", "response_2", "Response 2", "response_b", "candidate_b"],
    "gold_label": ["label", "gold_label", "gold", "reference_label", "correct_label"],
    "judge_name": ["judge_name", "judge", "judge_type"],
    "judge_model": ["judge_model", "judge_id"],
    "judge_family": ["judge_family", "judge_vendor"],
    "judge_verdict_first": ["judge_verdict_first", "verdict_first", "first_verdict",
                            "judge_label", "predicted_label", "verdict", "decision"],
    "judge_reply_first": ["judge_reply_first", "judge_response_first", "judge_reply",
                          "judge_response", "judge_output", "judgment"],
    "confidence_first": ["confidence_first", "judge_confidence", "confidence"],
    "judge_verdict_reversed_norm": ["judge_verdict_reversed_norm", "verdict_reversed_norm",
                                    "second_verdict_norm", "reversed_verdict_norm"],
    "judge_verdict_reversed_raw": ["judge_verdict_reversed", "verdict_reversed", "second_verdict"],
    "judge_reply_reversed": ["judge_reply_reversed", "judge_response_reversed"],
    "confidence_reversed": ["confidence_reversed", "confidence_second"],
    "reward_margin": ["reward_margin", "score_margin"],
}

# columns that must exist (in some alias) in a joined frame
REQUIRED_ANY = ["question", "response_a", "response_b", "gold_label", "judge_verdict_first"]


class SchemaError(ValueError):
    pass


def normalize_winner(value) -> str:
    """Map many verdict encodings to "A" / "B" / "TIE" / "" (missing).

    Handles "A>B", "B>A", "A=B", "B=A", "A>>B", "[[A]]", "Output (a)",
    "Response A ...", bare "A"/"B", and tie words.  Anything unparseable
    becomes "" (missing) rather than a guessed label.
    """
    if value is None:
        return ""
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        if isinstance(value, float) and np.isnan(value):
            return ""
        return {"1": "A", "2": "B"}.get(str(int(value)), "")
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return ""
    low = s.lower()
    if "tie" in low or low in {"a=b", "b=a", "a==b", "draw"}:
        return "TIE"
    m = re.search(r"\[\[\s*([AB])\s*(?:>>|>)\s*([AB])\s*\]\]", s, flags=re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\[\[\s*([AB])\s*\]\]", s, flags=re.I)
    if m:
        return m.group(1).upper()
    compact = re.sub(r"\s+", "", s)
    m = re.match(r"^([AB])(>>|>|<)([AB])$", compact, flags=re.I)
    if m:
        a, op, b = m.group(1).upper(), m.group(2), m.group(3).upper()
        if op in {">", ">>"}:
            return a
        return b  # A<B means B wins
    m = re.search(r"output\s*\(?([ab])\)?", low)
    if m:
        return m.group(1).upper()
    if re.fullmatch(r"[AB]", s, flags=re.I):
        return s.upper()
    m = re.search(r"\bresponse\s*([ab])\b", low)
    if m:
        return m.group(1).upper()
    m = re.search(r"\bassistant\s*([ab])\b", low)
    if m:
        return m.group(1).upper()
    return ""


def flip_winner(w: str) -> str:
    return {"A": "B", "B": "A"}.get(w, w)


def judge_family_of(judge_model: str, judge_name: str = "") -> str:
    """Coarse vendor family used only for split hold-out, never a feature."""
    m = str(judge_model or "").lower()
    if "claude" in m:
        return "anthropic-claude"
    if "gemini" in m or "gemma" in m:
        return "google-gemini-gemma"
    if "llama" in m:
        return "meta-llama"
    if any(t in m for t in ("gpt-4o", "gpt-4", "gpt-5", "o1-", "o1mini", "o3-", "o4-")):
        return "openai-gpt"
    if "qwen" in m:
        return "qwen"
    if "deepseek" in m:
        return "deepseek"
    if "mistral" in m or "mixtral" in m:
        return "mistral"
    token = re.split(r"[^a-z0-9]+", m)[0] if m else ""
    return token or (str(judge_name or "unknown").lower() or "unknown")


def _first_present(df: pd.DataFrame, aliases: list[str]) -> Optional[str]:
    for a in aliases:
        if a in df.columns:
            return a
    return None


def _get(row, col):
    return row[col] if col is not None else np.nan


def load_canonical(path: str) -> pd.DataFrame:
    """Load a joined CSV/Parquet/JSONL file with documented alias columns."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif ext == ".jsonl":
        df = pd.read_json(path, lines=True)
    elif ext in {".csv", ".tsv"}:
        df = pd.read_csv(path, sep="\t" if ext == ".tsv" else ",", dtype=str, keep_default_na=False)
        # numeric confidence columns arrive as strings; coerce where needed below
    elif ext == ".json":
        df = pd.read_json(path)
    else:
        raise SchemaError(f"Unsupported input extension {ext!r} for {path}; use .csv/.parquet/.jsonl/.json")
    return canonicalize(df)


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    """Map alias columns to canonical names and validate required ones."""
    if df is None or len(df.columns) == 0:
        raise SchemaError("Empty input frame: no columns found.")
    out = pd.DataFrame(index=df.index)
    used = {}
    for canon in CANONICAL_COLUMNS + ["judge_verdict_reversed_raw"]:
        src = _first_present(df, ALIASES.get(canon, [canon]))
        used[canon] = src
        if src is not None:
            out[canon] = df[src]
    missing = [c for c in REQUIRED_ANY if used.get(c) is None]
    if missing:
        hint = ("JudgeBench HF base pairs (pair_id/original_id/source/question/"
                "response_A/response_B/label) have no judge verdict column; join "
                "judge outputs first (e.g. --judgebench-outputs-dir).")
        raise SchemaError(
            f"Missing required column(s) {missing}. Accepted aliases: "
            + "; ".join(f"{c}: {ALIASES[c]}" for c in missing)
            + f". Columns found: {list(df.columns)}. {hint}")
    for c in CANONICAL_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    # reversed verdict may arrive raw (in presented B,A orientation)
    if used.get("judge_verdict_reversed_raw") and used.get("judge_verdict_reversed_norm") is None:
        if "judge_verdict_reversed_norm" in out and out["judge_verdict_reversed_norm"].isna().all():
            raw = out.pop("judge_verdict_reversed_raw")
            out["judge_verdict_reversed_norm"] = [flip_winner(normalize_winner(v)) if normalize_winner(v) not in ("", "TIE") else normalize_winner(v) for v in raw]
    elif "judge_verdict_reversed_raw" in out:
        out = out.drop(columns=["judge_verdict_reversed_raw"])
    out["gold_label"] = [normalize_winner(v) for v in out["gold_label"]]
    out["judge_verdict_first"] = [normalize_winner(v) for v in out["judge_verdict_first"]]
    out["judge_verdict_reversed_norm"] = [normalize_winner(v) for v in out["judge_verdict_reversed_norm"]]
    for c in ("confidence_first", "confidence_reversed", "reward_margin"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("question", "response_a", "response_b", "judge_reply_first", "judge_reply_reversed",
              "source", "original_id", "pair_id", "judge_model", "judge_name", "response_model"):
        out[c] = out[c].fillna("").astype(str)
    if not out["pair_id"].astype(str).str.strip().any():
        out["pair_id"] = [f"row-{i}" for i in range(len(out))]
    out["judge_family"] = [
        fam if str(fam) not in ("", "nan") else judge_family_of(jm, jn)
        for fam, jm, jn in zip(out["judge_family"], out["judge_model"], out["judge_name"])]
    if out["row_id"].isna().all() or not out["row_id"].astype(str).str.strip().any():
        out["row_id"] = ""
    out["row_id"] = [
        rid if str(rid) not in ("", "nan") else f"{pid}::{jm}::{jn}"
        for rid, pid, jm, jn in zip(out["row_id"], out["pair_id"], out["judge_model"], out["judge_name"])]
    if out["row_id"].duplicated().any():
        dup = out.loc[out["row_id"].duplicated(keep=False), "row_id"].unique()[:10]
        raise SchemaError(f"Duplicate row_id values (first few): {list(dup)}. "
                          "row_id must uniquely identify pair x judge x call-order.")
    return out[CANONICAL_COLUMNS].reset_index(drop=True)


def _judgment_parts(entry):
    """(decision_winner, reply_text, judge_model, margin_or_nan) from one judgment entry."""
    if entry is None or not isinstance(entry, dict):
        return "", "", "", np.nan
    inner = entry.get("judgment") if isinstance(entry.get("judgment"), dict) else {}
    decision = entry.get("decision", inner.get("decision"))
    reply = inner.get("response") or entry.get("response") or entry.get("judgment") or ""
    if not isinstance(reply, str):
        reply = str(reply)
    model = inner.get("judge_model") or entry.get("judge_model") or ""
    if str(model).lower() in ("none", "nan"):
        model = ""
    margin = np.nan
    scores = inner.get("scores") or entry.get("scores")
    if isinstance(scores, (list, tuple)) and len(scores) == 2:
        try:
            margin = float(scores[0]) - float(scores[1])
        except (TypeError, ValueError):
            margin = np.nan
    winner = normalize_winner(decision)
    if winner == "" and not np.isnan(margin):
        winner = "A" if margin > 0 else ("B" if margin < 0 else "TIE")
    return winner, reply, str(model), margin


def _parse_filename_judge(fname: str):
    name = ""
    m_jn = re.search(r"judge_name=([^,\.]+)", fname)
    m_jm = re.search(r"judge_model=([^,\.]+)", fname)
    if m_jn:
        name = m_jn.group(1)
    model = m_jm.group(1).replace("_", "/", 1) if m_jm else ""
    return name, model


def load_judgebench_outputs_dir(directory: str, limit_files: Optional[int] = None,
                                judge_name: Optional[str] = None) -> pd.DataFrame:
    """Flatten JudgeBench GitHub-style outputs (pair + judgments list) to canonical.

    judgments[0] is presentation (A,B); judgments[1], when present, is the
    reversed presentation (B,A) and is flipped back to original orientation.
    A row is kept for every pair x judge file; non-decisive first verdicts
    are retained here and filtered/marked downstream (counted, not hidden).
    """
    files = sorted(glob.glob(os.path.join(directory, "*.jsonl")))
    if not files:
        raise SchemaError(f"No *.jsonl judge-output files found in {directory!r}.")
    if limit_files:
        files = files[:limit_files]
    if judge_name:
        files = [f for f in files if f"judge_name={judge_name}" in os.path.basename(f)] or files
    rows = []
    for fpath in files:
        fname_jn, fname_jm = _parse_filename_judge(os.path.basename(fpath))
        with open(fpath, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                judgments = rec.get("judgments") or []
                w1, r1, jm1, mg1 = _judgment_parts(judgments[0] if len(judgments) > 0 else None)
                w2raw, r2, _jm2, mg2 = _judgment_parts(judgments[1]) if len(judgments) > 1 else ("", "", "", np.nan)
                w2 = flip_winner(w2raw) if w2raw not in ("", "TIE") else w2raw
                judge_model = jm1 or fname_jm
                judge_name_v = rec.get("judge_name") or fname_jn
                rows.append({
                    "pair_id": rec.get("pair_id", ""),
                    "source": rec.get("source", ""),
                    "original_id": rec.get("original_id", ""),
                    "question": rec.get("question", ""),
                    "response_model": rec.get("response_model", ""),
                    "response_a": rec.get("response_A", rec.get("response_a", "")),
                    "response_b": rec.get("response_B", rec.get("response_b", "")),
                    "gold_label": rec.get("label", rec.get("gold_label", "")),
                    "judge_name": judge_name_v,
                    "judge_model": judge_model,
                    "judge_family": judge_family_of(judge_model, judge_name_v),
                    "judge_verdict_first": w1,
                    "judge_reply_first": r1,
                    "confidence_first": np.nan,
                    "judge_verdict_reversed_norm": w2,
                    "judge_reply_reversed": r2,
                    "confidence_reversed": np.nan,
                    "reward_margin": mg1,
                })
    if not rows:
        raise SchemaError(f"No records parsed from judge-output files in {directory!r}.")
    df = pd.DataFrame(rows)
    df["row_id"] = [f"{p}::{jm}::{jn}" for p, jm, jn in zip(df["pair_id"], df["judge_model"], df["judge_name"])]
    return canonicalize(df)


def load_hf_judgebench(split: Optional[str] = None) -> pd.DataFrame:
    """Load base JudgeBench pairs from HF (no judge verdicts; join before use)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:
        raise SchemaError("`datasets` is not installed; install the [hf] extra or pass --input/--judgebench-outputs-dir.") from e
    frames = []
    for sp in ([split] if split else ["gpt", "claude"]):
        ds = load_dataset("ScalerLab/JudgeBench", split=sp)
        frames.append(pd.DataFrame(ds))
    return pd.concat(frames, ignore_index=True)


def join_judge_outputs(pairs: pd.DataFrame, judge_outputs: pd.DataFrame,
                       on: Iterable[str] = ("pair_id",)) -> pd.DataFrame:
    """Left-join judge verdicts onto base pairs (stub-tested join helper).

    judge_outputs must carry the join keys plus at least judge_verdict_first.
    Duplicate keys on the right raise rather than silently fan out.
    """
    keys = list(on)
    for k in keys:
        if k not in pairs.columns or k not in judge_outputs.columns:
            raise SchemaError(f"Join key {k!r} missing from pairs or judge_outputs.")
    if judge_outputs.duplicated(list(keys)).any():
        raise SchemaError(f"Duplicate join keys {keys} in judge_outputs; expected one verdict set per pair (x judge).")
    merged = pairs.merge(judge_outputs, on=keys, how="left", suffixes=("", "_judge"), validate="one_to_one")
    return canonicalize(merged) if "judge_verdict_first" in merged.columns else merged


def load_rewardbench2_jsonl(path: str) -> pd.DataFrame:
    """RewardBench2-style JSONL adapter (SEPARATE experiment, not pooled with JudgeBench).

    Expected per line: stable ``id``; prompt-ish ``prompt``/``question``;
    two candidates under ``chosen``/``rejected`` or ``response_a``/
    ``response_b`` (or ``responses`` list); numeric ``score_a``/``score_b``
    (or ``scores``/``reward_a``/``reward_b``); eval-only gold under
    ``label``/``gold_label`` ("A"/"B"/"A>B"/...).  The canonical
    judge_verdict_first is derived from the higher score, reward_margin =
    score_a - score_b, confidence stays NaN unless a ``confidence`` field
    exists.  Train/evaluate this only as its own labelled experiment and
    compare against the raw reward-margin baseline (|margin| ascending).
    """
    raw = pd.read_json(path, lines=True, dtype=str) \
        if os.path.splitext(str(path))[1] in {".jsonl", ".json"} else None
    if raw is None:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    recs = []
    for _, r in raw.iterrows():
        def pick(*names, default=""):
            for n in names:
                if n in raw.columns and str(r[n]) not in ("", "nan"):
                    return r[n]
            return default
        ra = pick("response_a", "chosen", "response_1")
        rb = pick("response_b", "rejected", "response_2")
        if (not ra or not rb) and "responses" in raw.columns:
            try:
                lst = json.loads(r["responses"])
                ra, rb = str(lst[0]), str(lst[1])
            except Exception:
                pass
        def num(*names):
            v = pick(*names, default="")
            try:
                return float(v)
            except (TypeError, ValueError):
                return np.nan
        sa, sb = num("score_a", "reward_a"), num("score_b", "reward_b")
        if np.isnan(sa) and "scores" in raw.columns:
            try:
                sc = json.loads(r["scores"]); sa, sb = float(sc[0]), float(sc[1])
            except Exception:
                pass
        margin = sa - sb if not (np.isnan(sa) or np.isnan(sb)) else np.nan
        verdict = "" if np.isnan(margin) else ("A" if margin > 0 else ("B" if margin < 0 else "TIE"))
        rid = pick("id", "row_id", "pair_id", default="")
        recs.append({
            "row_id": f"rb2::{rid}" if rid else "",
            "pair_id": rid,
            "source": pick("source", "category", default="rewardbench2"),
            "original_id": "",
            "question": pick("question", "prompt", "input"),
            "response_model": pick("response_model", "generator", default=""),
            "response_a": ra, "response_b": rb,
            "gold_label": pick("label", "gold_label", "gold"),
            "judge_name": "rewardbench2", "judge_model": pick("judge_model", "model", default="rewardbench2"),
            "judge_family": "rewardbench2",
            "judge_verdict_first": verdict,
            "judge_reply_first": "",
            "confidence_first": num("confidence"),
            "judge_verdict_reversed_norm": "",
            "judge_reply_reversed": "", "confidence_reversed": np.nan,
            "reward_margin": margin,
        })
    df = pd.DataFrame(recs)
    if df.empty:
        raise SchemaError(f"No RewardBench2 records parsed from {path!r}.")
    return canonicalize(df)


def question_hash(text: str) -> str:
    """Normalised-text hash: lower, collapse whitespace/punctuation spacing."""
    norm = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    norm = re.sub(r"\s*([^\w\s])\s*", r"\1", norm)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def make_synthetic(n: int = 240, seed: int = 42) -> pd.DataFrame:
    """Tiny deterministic SYNTHETIC fixture for smoke tests only.

    Error pattern (by construction): judges tend to err when the loser is
    much longer than the winner.  Never report metrics from this as real.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        q = f"Synthetic question {i % 60}: which option is correct?"
        gold = "A" if i % 2 == 0 else "B"
        err = rng.random() < 0.35
        winner_len = int(rng.integers(40, 90))
        loser_len = winner_len + (int(rng.integers(60, 160)) if err else int(rng.integers(-20, 25)))
        loser_len = max(loser_len, 10)
        verdict = ("B" if gold == "A" else "A") if err else gold
        reversed_norm = verdict if rng.random() < 0.7 else ("B" if verdict == "A" else "A")
        if rng.random() < 0.08:
            reversed_norm = ""
        texts = {"A": "x " * winner_len, "B": "y " * loser_len}
        if gold == "B":
            texts = {"A": "y " * loser_len, "B": "x " * winner_len}
            # rebuild so verdict-chosen text length matches winner_len in both orientations
            texts[verdict] = "x " * winner_len
            texts["B" if verdict == "A" else "A"] = "y " * loser_len
        rows.append({
            "pair_id": f"synth-{i}", "source": "synthetic",
            "original_id": str(i % 60), "question": q,
            "response_model": "synthetic-generator",
            "response_a": texts["A"].strip(), "response_b": texts["B"].strip(),
            "gold_label": gold,
            "judge_name": "synthetic", "judge_model": "synthetic-judge",
            "judge_family": "synthetic-family" if i % 5 else "google-gemini",
            "judge_verdict_first": verdict,
            "judge_reply_first": "Reasoning. Verdict [[%s]]" % verdict,
            "confidence_first": float(rng.uniform(0.55, 0.99)) if i % 3 else np.nan,
            "judge_verdict_reversed_norm": reversed_norm,
            "judge_reply_reversed": "Reversed reasoning [[%s]]" % reversed_norm,
            "confidence_reversed": np.nan, "reward_margin": np.nan,
        })
    df = pd.DataFrame(rows)
    df["row_id"] = [f"synth-{i}::synthetic-judge::synthetic" for i in range(len(df))]
    return canonicalize(df)
