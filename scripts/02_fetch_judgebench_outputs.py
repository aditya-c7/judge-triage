"""Download the 13 pinned JudgeBench arena_hard judge files used by the main study.

Pinned GitHub commit and Hugging Face revision are recorded in PROVENANCE.md.
The judge panel (8 judge models x the response models they judged) is the
study scope declared in README.md: files outside this panel at the same
commit (405B and o1 judge files) are not part of the main study.
Output: data/raw/JudgeBench_github/outputs/ plus results/judgebench_outputs_manifest.json
"""
import hashlib
import json
import os
import urllib.request

COMMIT = "e2c52c284e735e139b3daa61c206ee208f36c461"
BASE = f"https://raw.githubusercontent.com/ScalerLab/JudgeBench/{COMMIT}/outputs"
OUT = os.path.join("data", "raw", "JudgeBench_github", "outputs")
FILES = [
    "dataset=judgebench,response_model=claude-3-5-sonnet-20240620,judge_name=arena_hard,judge_model=claude-3-5-sonnet-20240620.jsonl",
    "dataset=judgebench,response_model=claude-3-5-sonnet-20240620,judge_name=arena_hard,judge_model=claude-3-haiku-20240307.jsonl",
    "dataset=judgebench,response_model=claude-3-5-sonnet-20240620,judge_name=arena_hard,judge_model=gpt-4o-2024-05-13.jsonl",
    "dataset=judgebench,response_model=claude-3-5-sonnet-20240620,judge_name=arena_hard,judge_model=meta-llama_Meta-Llama-3.1-70B-Instruct.jsonl",
    "dataset=judgebench,response_model=claude-3-5-sonnet-20240620,judge_name=arena_hard,judge_model=meta-llama_Meta-Llama-3.1-8B-Instruct.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=claude-3-5-sonnet-20240620.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=claude-3-haiku-20240307.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=gemini-1.5-flash-001.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=gemini-1.5-pro-001.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=gpt-4o-2024-05-13.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=gpt-4o-mini-2024-07-18.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=meta-llama_Meta-Llama-3.1-70B-Instruct.jsonl",
    "dataset=judgebench,response_model=gpt-4o-2024-05-13,judge_name=arena_hard,judge_model=meta-llama_Meta-Llama-3.1-8B-Instruct.jsonl",
]


def main():
    os.makedirs(OUT, exist_ok=True)
    from urllib.parse import quote
    entries = []
    for name in FILES:
        url = f"{BASE}/{quote(name)}"
        path = os.path.join(OUT, name)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print("GET", name)
            urllib.request.urlretrieve(url, path)
        data = open(path, "rb").read()
        entries.append({"file": name, "url": url, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "rows": data.count(b"\n")})
        print(name, len(data), entries[-1]["rows"])
    manifest = {"github_commit": COMMIT, "files": entries,
                "total_rows": sum(e["rows"] for e in entries)}
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "judgebench_outputs_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print("total rows", manifest["total_rows"], "files", len(entries))


if __name__ == "__main__":
    main()
