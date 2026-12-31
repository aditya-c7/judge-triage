# Data sources

Raw downloads live under `data/raw/` (gitignored, ~35 MB) and are fetched by
`scripts/01_reproduce_audit.py` from pinned revisions. See `../PROVENANCE.md`
for revisions, licenses, sha256 hashes, join keys, and the RewardBench 2
probe findings. Regenerate with:

```powershell
python scripts/01_reproduce_audit.py
```

Outputs: `../results/audit_counts.json`, `../results/rewardbench2_probe.json`.
