"""Build the RewardBench 2 adapter JSONL from pinned probe files (separate experiment).

Inputs (downloaded by scripts/01_reproduce_audit.py into data/raw/):
  reward-bench-2 parquet + Skywork-Reward-Llama-3.1-8B eval-set-scores joined by stable id
  (candidate order in scores: chosen first, then rejected; first num_correct are correct).

Supported rows only: non-Ties subsets, num_correct == 1, exactly 3 rejected.
Official criterion: the correct candidate must score strictly above every rejected
candidate; ties against the correct candidate are reported and counted as wrong
for scoring, and are excluded from decisive adapter rows (counted, not hidden).

Adapter mapping (separate model, not the frozen JudgeBench model): response_a =
the reward model's argmax candidate (predicted winner), response_b = runner-up.
gold_label = "A" if the correct candidate is the argmax, else "B". reward_margin
= score_a - score_b. Feed the output to:
  python -m judge_triage.cli train-eval --rewardbench2 data/raw/rewardbench2_adapter.jsonl \
      --out-dir results/rewardbench2 --heldout-judge-family none-heldout
"""
import json
import os

import pandas as pd

DS = "data/raw/reward-bench-2/data/test-00000-of-00001.parquet"
SCORES = "data/raw/reward-bench-2-results/eval-set-scores/Skywork/Skywork-Reward-Llama-3.1-8B.json"
OUT = "data/raw/rewardbench2_adapter.jsonl"
REPORT = "results/rewardbench2_build_report.json"


def as_list(v):
    if v is None:
        return []
    if hasattr(v, "tolist"):
        return list(v.tolist())
    return list(v)


def flat(v):
    if isinstance(v, (list, tuple)):
        return [flat(x) for x in v[0:1]] if len(v) == 1 and isinstance(v[0], (list, tuple)) else [float(x) for x in v]
    return float(v)


def main():
    ds = pd.read_parquet(DS)
    raw = json.load(open(SCORES, encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("id"), list):  # columnar payload
        rows = [{"id": i, "scores": s, "results": r, "subset": sb, "num_correct": nc}
                for i, s, r, sb, nc in zip(raw["id"], raw["scores"], raw.get("results", []),
                                           raw.get("subset", []), raw.get("num_correct", []))]
    else:
        rows = raw if isinstance(raw, list) else raw.get("data") or raw.get("rows") or list(raw.values())[0]
    # ids are not unique alone (1,825 unique for 1,865 rows): key by (subset, id)
    by_id = {}
    for r in rows:
        if isinstance(r, dict) and "id" in r:
            by_id.setdefault((str(r.get("subset", "")), str(r["id"])), []).append(r)
    report = {"dataset_rows": int(len(ds)), "score_rows_by_id": len(by_id),
              "kept": 0, "excluded_ties_subset": 0, "excluded_num_correct_ne_1": 0,
              "excluded_rejected_ne_3": 0, "excluded_no_scores_or_join": 0,
              "tie_at_top_excluded_from_adapter": 0, "wrong_by_official_criterion": 0,
              "correct_strictly_above_all_rejected": 0}
    if not by_id:
        raise SystemExit("No score rows parsed; check scores file structure.")
    used = {}
    kept = []
    for _, r in ds.iterrows():
        subset = str(r.get("subset", ""))
        if subset == "Ties":
            report["excluded_ties_subset"] += 1
            continue
        nc = int(r.get("num_correct", -1))
        rejected = as_list(r.get("rejected"))
        chosen = as_list(r.get("chosen"))
        if nc != 1:
            report["excluded_num_correct_ne_1"] += 1
            continue
        if len(rejected) != 3 or len(chosen) != 1:
            report["excluded_rejected_ne_3"] += 1
            continue
        q = by_id.get((subset, str(r["id"])), [])
        idx = used.get((subset, str(r["id"])), 0)
        srow = q[idx] if idx < len(q) else None
        used[(subset, str(r["id"]))] = idx + 1
        if srow is None or "scores" not in srow:
            report["excluded_no_scores_or_join"] += 1
            continue
        scores = [flat(s)[0] for s in srow["scores"]]
        cands = [{"text": str(chosen[0]), "score": scores[0], "correct": True}]
        cands += [{"text": str(t), "score": scores[1 + i], "correct": False}
                  for i, t in enumerate(rejected)]
        strict_ok = all(cands[0]["score"] > c["score"] for c in cands[1:])
        report["correct_strictly_above_all_rejected"] += int(strict_ok)
        report["wrong_by_official_criterion"] += int(not strict_ok)
        order = sorted(cands, key=lambda c: -c["score"])
        if order[0]["score"] == order[1]["score"]:
            report["tie_at_top_excluded_from_adapter"] += 1
            continue
        a, b = order[0], order[1]
        kept.append({
            "id": f"{subset}::{r['id']}", "source": subset, "prompt": str(r.get("prompt", "")),
            "response_a": a["text"], "response_b": b["text"],
            "score_a": a["score"], "score_b": b["score"],
            "label": "A" if a["correct"] else "B",
            "judge_model": "Skywork-Reward-Llama-3.1-8B",
        })
        report["kept"] += 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for k in kept:
            fh.write(json.dumps(k, ensure_ascii=False) + "\n")
    os.makedirs("results", exist_ok=True)
    json.dump(report, open(REPORT, "w", encoding="utf-8"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
