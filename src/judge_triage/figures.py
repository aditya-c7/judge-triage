"""Figures regenerated from SAVED evaluation rows (predictions), PNG+SVG.

Every figure writes: <name>.png, <name>.svg, <name>.alt.txt (alt text) and
embeds a caption with denominators.  ``predictions`` in long format:
row_id, split, method, score, is_error, order_consistent, judge_calls,
question_group, judge_family (extra columns ignored).  A ``metrics``
dict (the CLI metrics JSON) may supply labels/counts; figures also work
standalone from the predictions frame alone (report-regen test).
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import PRIMARY_BUDGET, exact_review_count

plt.rcParams.update({"figure.dpi": 150, "font.size": 9})


def _save(fig, out_dir, name, caption, alt):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    with open(os.path.join(out_dir, f"{name}.alt.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Caption: {caption}\nAlt text: {alt}\n")
    plt.close(fig)
    return [os.path.join(out_dir, f"{name}.png"), os.path.join(out_dir, f"{name}.svg")]


def _caption(fig, text):
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=7.5, wrap=True)


LABELS = {
    "random": "Random review (seeded)",
    "length_rule": "Length rule",
    "order_disagreement_first": "Order-disagreement first (2 calls)",
    "reward_margin_abs": "Reward margin (smallest first)",
    "confidence_only": "Confidence only",
}


def _curve(predictions, method, split):
    sub = predictions[(predictions["method"] == method) & (predictions["split"] == split)].copy()
    sub = sub[sub["is_error"].notna()] if "is_error" in sub.columns else sub
    sub = sub.sort_values(["score", "row_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    sub["is_error"] = sub["is_error"].astype(float)
    total_wrong = float(sub["is_error"].sum())
    cum = np.concatenate([[0], np.cumsum(sub["is_error"].to_numpy())])
    fracs = np.arange(len(cum)) / max(1, len(sub))
    return sub, cum, fracs, total_wrong


def fig_cumulative(predictions, method, split, out_dir, budgets=(0.05, 0.10, 0.20)):
    sub, cum, fracs, total_wrong = _curve(predictions, method, split)
    n = len(sub)
    k10 = exact_review_count(n, PRIMARY_BUDGET)
    caught10 = int(cum[k10]) if k10 < len(cum) else int(total_wrong)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(fracs, cum / total_wrong if total_wrong else cum, linewidth=2.2,
            label=f"Learned model: {method}")
    counts_txt = []
    for base in ("order_disagreement_first", "length_rule", "random", "reward_margin_abs", "confidence_only"):
        if base == method or not ((predictions["method"] == base) & (predictions["split"] == split)).any():
            continue
        bsub, bcum, bfracs, bwrong = _curve(predictions, base, split)
        if bwrong == 0 or len(bsub) == 0:
            continue
        ax.plot(bfracs, bcum / bwrong, linewidth=1.2, label=LABELS.get(base, base))
        bk = exact_review_count(len(bsub), PRIMARY_BUDGET)
        counts_txt.append(f"{LABELS.get(base, base)} {int(bcum[bk])}/{int(bwrong)}")
    ax.axvline(PRIMARY_BUDGET, color="grey", linestyle="--", linewidth=1)
    ax.scatter([PRIMARY_BUDGET], [caught10 / total_wrong if total_wrong else 0], zorder=5, color="crimson")
    ax.annotate(f"Learned model @10%: {caught10}/{int(total_wrong)} wrong caught\n({k10} of {n} reviewed)",
                xy=(PRIMARY_BUDGET, caught10 / total_wrong if total_wrong else 0),
                xytext=(0.17, 0.58), fontsize=8,
                arrowprops={"arrowstyle": "->", "color": "crimson"})
    ax.set_xlabel("Fraction reviewed"); ax.set_ylabel("Cumulative fraction of wrong verdicts caught")
    ax.set_title("Errors caught vs fraction reviewed"); ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    extra = ("Baselines at 10%: " + "; ".join(counts_txt) + ". ") if counts_txt else ""
    cap = (f"Denominator: {int(total_wrong)} wrong verdicts among {n} scored rows in {split}. "
           f"Marker at exactly 10% review ({k10} rows, exact-budget rule). {extra}")
    _caption(fig, cap)
    return _save(fig, out_dir, "cumulative_errors_caught", cap,
                 f"Curves for learned model and baselines rising from 0 to 1; at 10 percent reviewed the learned model catches {caught10} of {int(total_wrong)} wrong verdicts. " + extra)


def _audit_counts():
    import json as _json
    for cand in (os.path.join("results", "audit_counts.json"),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "audit_counts.json")):
        try:
            with open(cand, encoding="utf-8") as fh:
                d = _json.load(fh)
            c = d.get("counts") or {}
            if c.get("total"):
                return c
        except Exception:
            pass
    return None


def fig_four_category(predictions, split, out_dir, method=None):
    audit = _audit_counts()
    if audit:
        labels = ["Consistently\ncorrect", "Consistently\nWRONG", "Disagreements\n(two decisive)",
                  "Without two\ndecisive verdicts"]
        vals = [int(audit.get("consistently_correct", 0)), int(audit.get("consistently_wrong", 0)),
                int(audit.get("disagreements_between_two_decisive_verdicts", 0)),
                int(audit.get("without_two_decisive_verdicts", 0))]
        total = int(audit.get("total", sum(vals))) or 1
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        bars = ax.bar(labels, vals, color=["#4c78a8", "#d62728", "#f2a541", "#b0b0b0"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v} ({100*v/total:.1f}%)",
                    ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("Pairs"); ax.set_ylim(0, max(vals) * 1.18)
        ax.set_title("Source audit: GPT-4o-mini judge on GPT-4o pairs (350 pairs)")
        ax.grid(axis="y", alpha=0.3)
        cap = (f"Denominator: {total} pairs. Reversed verdict flipped back to original candidate IDs before "
               f"comparison with the reference label. Consistently wrong (red): {vals[1]} pairs judged wrong in both orders.")
        _caption(fig, cap)
        return _save(fig, out_dir, "four_category_audit", cap,
                     "Bar chart: " + ", ".join(f"{l.replace(chr(10), ' ')} {v}" for l, v in zip(labels, vals)) + " of 350 pairs.")
    sub = predictions[predictions["split"] == split].copy()
    if method and "method" in sub.columns:
        sub = sub[sub["method"] == method]
    if len(sub) == 0:
        sub = predictions.copy()
    # de-duplicate to one row per row_id (first method) for the audit view
    sub = sub.drop_duplicates(subset=["row_id"]) if "row_id" in sub.columns else sub
    def cat(r):
        err = bool(r["is_error"]) if pd.notna(r.get("is_error")) else False
        cons = r.get("order_consistent")
        c = "consistent" if cons is True or str(cons) == "True" else ("inconsistent" if cons is False or str(cons) == "False" else "unavailable")
        return f"{'wrong' if err else 'correct'}-{c}"
    sub["_cat"] = [cat(r) for _, r in sub.iterrows()]
    order = ["correct-consistent", "correct-inconsistent", "correct-unavailable",
             "wrong-consistent", "wrong-inconsistent", "wrong-unavailable"]
    counts = sub["_cat"].value_counts()
    vals = [int(counts.get(c, 0)) for c in order]
    total = sum(vals) or 1
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bars = ax.bar(order, vals, color=["#4c78a8", "#72b7b2", "#b0b0b0", "#e45756", "#f2a541", "#c9c9c9"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.01, f"{v}\n({100*v/total:.1f}%)", ha="center", fontsize=7.5)
    ax.set_ylabel("Rows"); ax.set_title(f"Four-category audit (correct/wrong x order agreement) - {split}")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    cap = f"Denominator: {total} rows in {split} (one per row_id). Categories: verdict correctness x reversed-call agreement."
    _caption(fig, cap)
    return _save(fig, out_dir, "four_category_audit", cap,
                 "Bar chart of " + ", ".join(f"{c}: {v}" for c, v in zip(order, vals)) + " rows.")


def fig_heldout_comparison(metrics: dict, out_dir):
    """Recall@10% test_main vs test_transfer per method, from metrics JSON."""
    rows = []
    for split in ("test_main", "test_transfer"):
        block = (metrics.get("methods", {}) or {}).get(split, {})
        for method, m in block.items():
            b = (m.get("budgets", {}) or {}).get("10pct", {})
            if b:
                rows.append({"method": method, "split": split, "recall": b.get("recall_wrong_caught")})
    if not rows:
        # fall back: primary table if present
        rows = []
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    if rows:
        df = pd.DataFrame(rows)
        piv = df.pivot_table(index="method", columns="split", values="recall")
        x = np.arange(len(piv)); w = 0.38
        for j, col in enumerate(piv.columns):
            ax.bar(x + (j - 0.5) * w, piv[col].to_numpy(dtype=float), width=w, label=col)
        ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=20, ha="right", fontsize=7.5)
        ax.legend(); ax.set_ylabel("Error recall @10% review")
        txt = "; ".join(f"{r.method} {r.split}={r.recall:.3f}" if pd.notna(r.recall) else f"{r.method} {r.split}=n/a"
                        for r in df.itertuples())
    else:
        ax.text(0.5, 0.5, "No held-out comparison in metrics", ha="center"); txt = "empty"
    ax.set_title("Held-out judge-family transfer (same questions, unseen judge)"); ax.grid(axis="y", alpha=0.3)
    cap = "Recall@10% (exact budget) on test_main vs test_transfer (held-out judge family). " + txt
    _caption(fig, cap)
    return _save(fig, out_dir, "heldout_judge_comparison", cap, "Grouped bars comparing main and transfer recall at 10 percent review. " + txt)


def fig_reliability(predictions, method, split, out_dir, n_bins=10):
    from .evaluate import reliability_bins
    sub = predictions[(predictions["method"] == method) & (predictions["split"] == split)][["row_id", "is_error", "score"]].copy()
    rel = reliability_bins(sub.rename(columns={}), "score", n_bins) if len(sub) else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    if len(rel):
        ax.plot(rel["mean_score"], rel["observed_error_rate"], marker="o", label="observed")
        ax.plot(rel["mean_score"], rel["mean_score"], linestyle="--", color="grey", label="perfect calibration")
        for _, r in rel.iterrows():
            ax.annotate(f"n={int(r['n'])}", (r["mean_score"], r["observed_error_rate"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        ax.legend()
        txt = "; ".join(f"bin mean {row['mean_score']:.2f}: observed {row['observed_error_rate']:.2f} (n={int(row['n'])})" for _, row in rel.iterrows())
    else:
        txt = "no scored rows"
    ax.set_xlabel("Mean calibrated score (P(error))"); ax.set_ylabel("Observed error rate")
    ax.set_title(f"Reliability - {method} ({split}, counts annotated)"); ax.grid(alpha=0.3)
    cap = f"Denominator per bin annotated (n). {txt}"
    _caption(fig, cap)
    return _save(fig, out_dir, "reliability", cap, "Reliability diagram with bin counts. " + txt)


def fig_ablation(metrics: dict, out_dir):
    rows = []
    for split in ("test_main", "test_transfer"):
        for method, m in ((metrics.get("methods", {}) or {}).get(split, {}) or {}).items():
            b = (m.get("budgets", {}) or {}).get("10pct", {})
            if b:
                rows.append({"method": method, "split": split, "recall": b.get("recall_wrong_caught"),
                             "calls": m.get("judge_calls")})
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    if rows:
        df = pd.DataFrame(rows)
        piv = df.pivot_table(index="method", columns="split", values="recall")
        x = np.arange(len(piv)); w = 0.38
        for j, col in enumerate(piv.columns):
            bars = ax.bar(x + (j - 0.5) * w, piv[col].to_numpy(dtype=float), width=w, label=col)
            for b_ in bars:
                h = b_.get_height()
                if pd.notna(h):
                    ax.text(b_.get_x() + b_.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=20, ha="right", fontsize=7.5)
        ax.legend()
        txt = "; ".join(f"{r.method} ({r.split}, {r.calls} call(s))={r.recall:.3f}" if pd.notna(r.recall) else f"{r.method} n/a" for r in df.itertuples())
    else:
        ax.text(0.5, 0.5, "No ablation rows in metrics", ha="center"); txt = "empty"
    ax.set_ylabel("Error recall @10% review (unit: fraction of wrong verdicts caught)")
    ax.set_title("Ablation: answer features, +judge output, +reversed call"); ax.grid(axis="y", alpha=0.3)
    cap = "Unit: fraction of wrong verdicts caught at exactly 10% review. " + txt
    _caption(fig, cap)
    return _save(fig, out_dir, "ablation", cap, "Ablation bars at 10 percent review. " + txt)


def fig_workflow(out_dir):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axis("off")
    steps = ["Saved verdicts\n(both orders)", "Canonicalise\nflip reversed back",
             "Risk model\n(priority score)", "Review queue\n(top 10%)",
             "Reference-based\nevaluation"]
    for i, s in enumerate(steps):
        ax.add_patch(plt.Rectangle((i / len(steps), 0.35), 0.9 / len(steps), 0.35, transform=ax.transAxes,
                                   facecolor="#dbeafe", edgecolor="#1d4ed8"))
        ax.text((i + 0.45) / len(steps), 0.52, s, ha="center", va="center", fontsize=7.5, transform=ax.transAxes)
        if i < len(steps) - 1:
            ax.annotate("", xy=((i + 1) / len(steps) - 0.005, 0.52), xytext=((i + 0.9) / len(steps) + 0.005, 0.52),
                        xycoords=ax.transAxes, arrowprops={"arrowstyle": "->", "color": "#1d4ed8"})
    ax.set_title("Judge Triage workflow (gold labels only enter at eval)")
    cap = "Workflow: saved verdicts -> canonicalise (flip reversed verdict back) -> risk model priority score -> human review queue (top 10%) -> reference-based evaluation."
    _caption(fig, cap)
    return _save(fig, out_dir, "workflow", cap, "Left-to-right workflow: saved verdicts, canonicalise, risk model score, human review queue, reference-based evaluation.")


def make_all_figures(predictions: pd.DataFrame, metrics: dict, out_dir: str, primary_method: str) -> list[str]:
    paths = []
    paths += fig_cumulative(predictions, primary_method, "test_main", out_dir)
    paths += fig_four_category(predictions, "test_main", out_dir, method=primary_method)
    paths += fig_heldout_comparison(metrics, out_dir)
    paths += fig_reliability(predictions, primary_method, "test_main", out_dir)
    paths += fig_ablation(metrics, out_dir)
    paths += fig_workflow(out_dir)
    return paths
