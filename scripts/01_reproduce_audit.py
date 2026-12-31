#!/usr/bin/env python3
"""Download pinned upstream sources and reproduce the JudgeBench audit (+ RB2 probe).

Writes results/audit_counts.json and results/rewardbench2_probe.json, plus
results/discrepancy_report.md if the JudgeBench counts differ from spec.
Raw downloads go to data/raw/ (gitignored; hashes recorded in the outputs).
Run from repo root:  python scripts/01_reproduce_audit.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from judge_triage.audit import EXPECTED_JUDGEBENCH_COUNTS, audit_judgebench, rewardbench2_probe  # noqa: E402

JB_HF_REV = "57dd5e0b9817d07f05ec8f45a91b2ce1e310e308"
JB_GH_REV = "e2c52c284e735e139b3daa61c206ee208f36c461"
RB2_HF_REV = "7ff08853b0d5686e79b13fda8677024f566a104a"
RB2_GH_REV = "891b11dd9a77412df8fca276c2f0e9ce3ac355e4"
RB2_RESULTS_REV = "b19c7033e964187d12e74a43a07f2d727a3d37e5"
RB2_PROBE_MODEL = "Skywork/Skywork-Reward-Llama-3.1-8B"

JB_GH_OUTPUT = ("data/raw/JudgeBench_github_pinned/outputs/"
                "dataset=judgebench,response_model=gpt-4o-2024-05-13,"
                "judge_name=arena_hard,judge_model=gpt-4o-mini-2024-07-18.jsonl")

SOURCES = [
    ("judgebench_hf", f"https://huggingface.co/datasets/ScalerLab/JudgeBench/resolve/{JB_HF_REV}/data/gpt-00000-of-00001.jsonl",
     "data/raw/JudgeBench_hf/data/gpt-00000-of-00001.jsonl"),
    ("judgebench_hf", f"https://huggingface.co/datasets/ScalerLab/JudgeBench/resolve/{JB_HF_REV}/data/claude-00000-of-00001.jsonl",
     "data/raw/JudgeBench_hf/data/claude-00000-of-00001.jsonl"),
    ("judgebench_hf", f"https://huggingface.co/datasets/ScalerLab/JudgeBench/resolve/{JB_HF_REV}/README.md",
     "data/raw/JudgeBench_hf/README.md"),
    ("judgebench_github", f"https://raw.githubusercontent.com/ScalerLab/JudgeBench/{JB_GH_REV}/outputs/"
     "dataset%3Djudgebench%2Cresponse_model%3Dgpt-4o-2024-05-13%2Cjudge_name%3Darena_hard%2Cjudge_model%3Dgpt-4o-mini-2024-07-18.jsonl",
     JB_GH_OUTPUT),
    ("judgebench_github", f"https://raw.githubusercontent.com/ScalerLab/JudgeBench/{JB_GH_REV}/utils/metrics.py",
     "data/raw/JudgeBench_github_pinned/utils/metrics.py"),
    ("rewardbench2_hf", f"https://huggingface.co/datasets/allenai/reward-bench-2/resolve/{RB2_HF_REV}/data/test-00000-of-00001.parquet",
     "data/raw/reward-bench-2/data/test-00000-of-00001.parquet"),
    ("rewardbench2_hf", f"https://huggingface.co/datasets/allenai/reward-bench-2/resolve/{RB2_HF_REV}/README.md",
     "data/raw/reward-bench-2/README.md"),
    ("rewardbench2_github", f"https://raw.githubusercontent.com/allenai/reward-bench/{RB2_GH_REV}/rewardbench/utils.py",
     "data/raw/reward-bench_github_pinned/rewardbench/utils.py"),
    ("rewardbench2_github", f"https://raw.githubusercontent.com/allenai/reward-bench/{RB2_GH_REV}/scripts/run_v2.py",
     "data/raw/reward-bench_github_pinned/scripts/run_v2.py"),
    ("rewardbench2_results", f"https://huggingface.co/datasets/allenai/reward-bench-2-results/resolve/{RB2_RESULTS_REV}/eval-set/{RB2_PROBE_MODEL}.json",
     f"data/raw/reward-bench-2-results/eval-set/{RB2_PROBE_MODEL}.json"),
    ("rewardbench2_results", f"https://huggingface.co/datasets/allenai/reward-bench-2-results/resolve/{RB2_RESULTS_REV}/eval-set-scores/{RB2_PROBE_MODEL}.json",
     f"data/raw/reward-bench-2-results/eval-set-scores/{RB2_PROBE_MODEL}.json"),
]

HEADERS = {"User-Agent": "judge-triage-audit/1.0"}


def download(url: str, dest: Path, force: bool) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()

    provenance_files = []
    for source, url, rel in SOURCES:
        dest = ROOT / rel
        download(url, dest, args.force)
        provenance_files.append({
            "source": source, "url": url, "path": rel,
            "bytes": dest.stat().st_size, "sha256": sha256(dest),
        })
        print(f"fetched {rel} ({dest.stat().st_size} bytes)")

    gold = read_jsonl(ROOT / "data/raw/JudgeBench_hf/data/gpt-00000-of-00001.jsonl")
    outputs = read_jsonl(ROOT / JB_GH_OUTPUT)
    audit = audit_judgebench(gold, outputs)
    audit["provenance"] = {
        "huggingface_dataset": "ScalerLab/JudgeBench",
        "huggingface_revision": JB_HF_REV,
        "github_repo": "https://github.com/ScalerLab/JudgeBench",
        "github_commit": JB_GH_REV,
        "judge_file": "outputs/dataset=judgebench,response_model=gpt-4o-2024-05-13,"
                      "judge_name=arena_hard,judge_model=gpt-4o-mini-2024-07-18.jsonl",
        "reference_reimplementation": "utils/metrics.py flip_judgment + reversed-order handling",
        "files": provenance_files,
    }

    # RewardBench 2 probe (verification only; nothing trained on it).
    import pandas as pd  # local import: only needed for the parquet

    frame = pd.read_parquet(ROOT / "data/raw/reward-bench-2/data/test-00000-of-00001.parquet")
    dataset_rows = []
    for rec in frame.to_dict(orient="records"):
        dataset_rows.append({
            "id": str(rec["id"]), "subset": str(rec["subset"]),
            "chosen": list(rec["chosen"]), "rejected": list(rec["rejected"]),
            "num_correct": int(rec["num_correct"]), "total_completions": int(rec["total_completions"]),
        })
    scores_payload = json.loads((ROOT / f"data/raw/reward-bench-2-results/eval-set-scores/{RB2_PROBE_MODEL}.json").read_text(encoding="utf-8"))
    aggregate = json.loads((ROOT / f"data/raw/reward-bench-2-results/eval-set/{RB2_PROBE_MODEL}.json").read_text(encoding="utf-8"))
    probe = rewardbench2_probe(dataset_rows, scores_payload, aggregate)
    probe["provenance"] = {
        "huggingface_dataset": "allenai/reward-bench-2", "huggingface_revision": RB2_HF_REV,
        "github_repo": "https://github.com/allenai/reward-bench", "github_commit": RB2_GH_REV,
        "results_dataset": "allenai/reward-bench-2-results", "results_revision": RB2_RESULTS_REV,
        "probe_model": RB2_PROBE_MODEL,
        "scoring_code": "scripts/run_v2.py + rewardbench/utils.py (load_bon_dataset_v2, reroll_and_score_dataset, process_single_model)",
        "files": [f for f in provenance_files if f["source"].startswith("rewardbench2")],
    }

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/audit_counts.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (ROOT / "results/rewardbench2_probe.json").write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")

    print("join: matched", audit["matched_pair_ids"], "gold_only", len(audit["gold_only_pair_ids"]),
          "judgment_only", len(audit["judgment_only_pair_ids"]),
          "field_mismatch_pairs", audit["field_mismatches_on_matched_pairs"])
    print("counts:", json.dumps(audit["counts"]))
    print("expected:", json.dumps(EXPECTED_JUDGEBENCH_COUNTS))
    print("matches_expected:", audit["matches_expected_counts"])
    print("non_decisive_reasons:", json.dumps(audit["non_decisive_reason_breakdown"]))
    print("RB2 ids_same_order:", probe["ids_same_order_as_dataset"],
          "rerolled_match:", probe["rerolled_results_match_saved_results"],
          "max_abs_diff_vs_published:", probe["max_abs_diff_vs_published_aggregate"])

    if not audit["matches_expected_counts"]:
        lines = [
            "# JudgeBench audit discrepancy report",
            "",
            f"Counts reproduced by `scripts/01_reproduce_audit.py` differ from the spec "
            f"(expected {EXPECTED_JUDGEBENCH_COUNTS}).",
            "",
            f"- Reproduced: {audit['counts']}",
            f"- Non-decisive (tie/missing/unparsed) reason breakdown: {audit['non_decisive_reason_breakdown']}",
            f"- Raw decision values over both verdicts: {audit['raw_decision_value_counts_over_both_verdicts']}",
            f"- Join on `pair_id`: matched={audit['matched_pair_ids']}, "
            f"gold_only={len(audit['gold_only_pair_ids'])}, judgment_only={len(audit['judgment_only_pair_ids'])}, "
            f"field mismatches={audit['field_mismatches_on_matched_pairs']}",
            "",
            "Likely causes to check before treating this as an upstream change: verdict "
            "parsing (any non-`A>B`/`B>A` string, including ties, is non-decisive here), "
            "whether the reversed-order verdict was flipped back to original candidate "
            "IDs, and whether ties were counted as disagreements instead of "
            "`without_two_decisive_verdicts`.",
            "",
        ]
        (ROOT / "results/discrepancy_report.md").write_text("\n".join(lines), encoding="utf-8")
        print("wrote results/discrepancy_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
