"""Figures regenerated from SAVED evaluation rows (predictions), PNG+SVG.

Canvas carries only titles, axis labels, legends, and data labels. Captions
live in Markdown next to each figure in the README; exact counts live in
README tables. Each figure also writes a .alt.txt file holding alt text
separate from any caption. ``predictions`` is in long format: row_id, split,
method, score, is_error, order_consistent, judge_calls, question_group,
judge_family (extra columns ignored).
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .evaluate import PRIMARY_BUDGET, exact_review_count

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

# One color per method, reused in every figure. Split colors are separate
# (used only in grouped bar charts): main test vs unseen judge family.
METHOD_COLORS = {
    "learned": "#2563eb",
    "hgb_answer_judge_reversed": "#2563eb",
    "logreg_answer_judge_reversed": "#2563eb",
    "order_disagreement_first": "#f59e0b",
    "length_rule": "#16a34a",
    "random": "#6b7280",
    "reward_margin_abs": "#9333ea",
    "confidence_only": "#9333ea",
}
SPLIT_COLORS = {"test_main": "#2563eb", "test_transfer": "#f59e0b"}
SPLIT_LABELS = {"test_main": "Main test", "test_transfer": "Unseen judge family"}

LABELS = {
    "random": "Random review",
    "length_rule": "Answer-length rule",
    "order_disagreement_first": "Order disagreement",
    "reward_margin_abs": "Reward margin",
    "confidence_only": "Confidence only",
    "logreg_answer": "LogReg, answers",
    "logreg_answer_judge": "LogReg, + judge output",
    "logreg_answer_judge_reversed": "LogReg, + reversed call",
    "hgb_answer": "Boosted trees, answers",
    "hgb_answer_judge": "Boosted trees, + judge output",
    "hgb_answer_judge_reversed": "Boosted trees, + reversed call",
}


def _save(fig, out_dir, name, alt):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    with open(os.path.join(out_dir, f"{name}.alt.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Alt text: {alt}\n")
    plt.close(fig)
    return [os.path.join(out_dir, f"{name}.png"), os.path.join(out_dir, f"{name}.svg")]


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
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(fracs, cum / total_wrong if total_wrong else cum, linewidth=2.4,
            color=METHOD_COLORS.get(method, "#2563eb"), label="Learned triage")
    counts_txt = []
    for base in ("order_disagreement_first", "length_rule", "random", "reward_margin_abs", "confidence_only"):
        if base == method or not ((predictions["method"] == base) & (predictions["split"] == split)).any():
            continue
        bsub, bcum, bfracs, bwrong = _curve(predictions, base, split)
        if bwrong == 0 or len(bsub) == 0:
            continue
        ax.plot(bfracs, bcum / bwrong, linewidth=1.6, color=METHOD_COLORS.get(base),
                label=LABELS.get(base, base))
        bk = exact_review_count(len(bsub), PRIMARY_BUDGET)
        counts_txt.append(f"{LABELS.get(base, base)} {int(bcum[bk])}/{int(bwrong)}")
    ax.axvline(PRIMARY_BUDGET, color="grey", linestyle="--", linewidth=1.2)
    y10 = caught10 / total_wrong if total_wrong else 0
    ax.scatter([PRIMARY_BUDGET], [y10], zorder=5, color="#dc2626", s=55)
    ax.annotate(f"Learned triage at 10%: {caught10}/{int(total_wrong)} wrong caught",
                xy=(PRIMARY_BUDGET, y10), xytext=(0.16, 0.30), fontsize=10,
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2.5),
                arrowprops={"arrowstyle": "->", "color": "#dc2626"})
    ax.set_xlabel("Fraction of grades reviewed")
    ax.set_ylabel("Fraction of wrong grades caught")
    ax.set_title("Wrong grades caught as review grows")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    extra = ("Baselines at 10%: " + "; ".join(counts_txt) + ". ") if counts_txt else ""
    alt = (f"Line chart. At 10 percent reviewed ({k10} of {n} grades), learned triage catches "
           f"{caught10} of {int(total_wrong)} wrong grades. " + extra)
    return _save(fig, out_dir, "cumulative_errors_caught", alt)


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
        labels = ["Consistently\ncorrect", "Consistently\nwrong", "Disagreements\n(two decisive)",
                  "Without two\ndecisive verdicts"]
        vals = [int(audit.get("consistently_correct", 0)), int(audit.get("consistently_wrong", 0)),
                int(audit.get("disagreements_between_two_decisive_verdicts", 0)),
                int(audit.get("without_two_decisive_verdicts", 0))]
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        bars = ax.bar(labels, vals, color=["#2563eb", "#dc2626", "#f59e0b", "#9ca3af"], width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v}",
                    ha="center", fontsize=11, fontweight="bold")
        ax.set_ylabel("Pairs (of 350)")
        ax.set_ylim(0, max(vals) * 1.16)
        ax.set_title("Source audit: one judge, 350 pairs, both orders")
        ax.grid(axis="y", alpha=0.3)
        alt = ("Bar chart of 350 pairs: 169 consistently correct, 90 consistently wrong in both orders, "
               "72 disagreements between two decisive verdicts, 19 without two decisive verdicts.")
        return _save(fig, out_dir, "four_category_audit", alt)
    sub = predictions[predictions["split"] == split].copy()
    if method and "method" in sub.columns:
        sub = sub[sub["method"] == method]
    if len(sub) == 0:
        sub = predictions.copy()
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
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    bars = ax.bar(order, vals, color=["#2563eb", "#38bdf8", "#9ca3af", "#dc2626", "#f59e0b", "#d1d5db"], width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals or [1]) * 0.015, f"{v}", ha="center", fontsize=10)
    ax.set_ylabel("Rows")
    ax.set_title("Verdicts by correctness and order agreement")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)
    alt = "Bar chart: " + ", ".join(f"{c}: {v}" for c, v in zip(order, vals)) + " rows."
    return _save(fig, out_dir, "four_category_audit", alt)


def _recall_table(metrics):
    """method -> split -> recall at 10% from the metrics JSON."""
    out = {}
    for split in ("test_main", "test_transfer"):
        for method, m in ((metrics.get("methods", {}) or {}).get(split, {}) or {}).items():
            b = (m.get("budgets", {}) or {}).get("10pct", {}) or {}
            if b.get("recall_wrong_caught") is not None:
                out.setdefault(method, {})[split] = float(b["recall_wrong_caught"])
    return out


def _pct_axis(ax):
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: f"{v*100:.0f}%"))


def fig_heldout_comparison(metrics: dict, out_dir):
    """Grouped horizontal bars: 4 headline methods x (main test, unseen judge)."""
    table = _recall_table(metrics)
    primary = metrics.get("primary_method", "")
    methods = []
    if primary in table:
        methods.append(("Learned triage", primary))
    for m in ("order_disagreement_first", "length_rule", "random"):
        if m in table:
            methods.append((LABELS[m], m))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    if methods:
        y = np.arange(len(methods))[::-1]
        h = 0.34
        for j, split in enumerate(("test_main", "test_transfer")):
            vals = [table[m].get(split, np.nan) for _, m in methods]
            bars = ax.barh(y + (0.5 - j) * h, vals, height=h, color=SPLIT_COLORS[split],
                           label=SPLIT_LABELS[split])
            for b, v in zip(bars, vals):
                if pd.notna(v):
                    ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v*100:.1f}%",
                            va="center", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels([label for label, _ in methods], fontsize=10)
        ax.set_xlim(0, max(0.19, ax.get_xlim()[1] * 1.12))
        ax.legend(loc="lower right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No held-out comparison in metrics", ha="center")
    _pct_axis(ax)
    ax.set_xlabel("Wrong grades caught at 10% review (error recall)")
    ax.set_title("Main test vs unseen judge family")
    ax.grid(axis="x", alpha=0.3)
    txt = "; ".join(f"{label} main {table[m]['test_main']*100:.1f}%, unseen {table[m].get('test_transfer', float('nan'))*100:.1f}%"
                    for label, m in methods)
    alt = "Grouped horizontal bars, error recall at 10% review. " + txt
    return _save(fig, out_dir, "heldout_judge_comparison", alt)


def fig_reliability(predictions, method, split, out_dir, n_bins=10):
    from .evaluate import reliability_bins
    sub = predictions[(predictions["method"] == method) & (predictions["split"] == split)][["row_id", "is_error", "score"]].copy()
    rel = reliability_bins(sub.rename(columns={}), "score", n_bins) if len(sub) else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    if len(rel):
        ax.plot(rel["mean_score"], rel["observed_error_rate"], marker="o", linewidth=2,
                color=METHOD_COLORS.get(method, "#2563eb"), label="Observed")
        ax.plot(rel["mean_score"], rel["mean_score"], linestyle="--", color="grey", linewidth=1.4,
                label="Perfect calibration")
        span = float(rel["mean_score"].max() - rel["mean_score"].min()) or 0.1
        for _, r in rel.iterrows():
            dx = -34 if r["mean_score"] > rel["mean_score"].max() - 0.12 * span else 6
            ax.annotate(f"n={int(r['n'])}", (r["mean_score"], r["observed_error_rate"]), fontsize=9,
                        xytext=(dx, 5), textcoords="offset points")
        ax.set_xlim(float(rel["mean_score"].min()) - 0.06 * span, float(rel["mean_score"].max()) + 0.10 * span)
        ax.legend(fontsize=9)
        txt = "; ".join(f"mean {row['mean_score']:.2f}: observed {row['observed_error_rate']:.2f} (n={int(row['n'])})"
                        for _, row in rel.iterrows())
    else:
        txt = "no scored rows"
    ax.set_xlabel("Mean predicted probability of error")
    ax.set_ylabel("Observed error rate")
    ax.set_title("Calibration on the main test split")
    ax.grid(alpha=0.3)
    alt = "Reliability diagram with per-bin counts. " + txt
    return _save(fig, out_dir, "reliability", alt)


def fig_ablation(metrics: dict, out_dir):
    """Full ablation: every learned variant and baseline, horizontal grouped bars."""
    table = _recall_table(metrics)
    order = ["logreg_answer", "logreg_answer_judge", "logreg_answer_judge_reversed",
             "hgb_answer", "hgb_answer_judge", "hgb_answer_judge_reversed",
             "order_disagreement_first", "length_rule", "random"]
    methods = [(LABELS.get(m, m), m) for m in order if m in table]
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    if methods:
        y = np.arange(len(methods))[::-1]
        h = 0.34
        for j, split in enumerate(("test_main", "test_transfer")):
            vals = [table[m].get(split, np.nan) for _, m in methods]
            bars = ax.barh(y + (0.5 - j) * h, vals, height=h, color=SPLIT_COLORS[split],
                           label=SPLIT_LABELS[split])
            for b, v in zip(bars, vals):
                if pd.notna(v):
                    ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v*100:.0f}%",
                            va="center", fontsize=8.5)
        ax.set_yticks(y)
        ax.set_yticklabels([label for label, _ in methods], fontsize=9.5)
        ax.set_xlim(0, max(0.20, ax.get_xlim()[1] * 1.14))
        ax.legend(loc="lower right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No ablation rows in metrics", ha="center")
    _pct_axis(ax)
    ax.set_xlabel("Wrong grades caught at 10% review (error recall)")
    ax.set_title("Ablation: feature blocks and baselines")
    ax.grid(axis="x", alpha=0.3)
    txt = "; ".join(f"{label} main {table[m]['test_main']*100:.1f}%" for label, m in methods if 'test_main' in table[m])
    alt = "Grouped horizontal bars for all learned variants and baselines at 10% review. " + txt
    return _save(fig, out_dir, "ablation", alt)


def fig_workflow(out_dir):
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    ax.axis("off")
    steps = ["Saved\nverdicts", "Flip reversed\nverdict back",
             "Risk model\nscore", "Review queue\ntop 10%",
             "Reference\nevaluation"]
    n = len(steps)
    gap = 0.035
    box_w = (1.0 - gap * (n - 1) - 0.02) / n
    for i, s in enumerate(steps):
        x0 = 0.01 + i * (box_w + gap)
        ax.add_patch(plt.Rectangle((x0, 0.30), box_w, 0.42, transform=ax.transAxes,
                                     facecolor="#dbeafe", edgecolor="#1d4ed8", linewidth=1.2))
        ax.text(x0 + box_w / 2, 0.51, s, ha="center", va="center", fontsize=9.5, transform=ax.transAxes)
        if i < n - 1:
            ax.annotate("", xy=(x0 + box_w + gap - 0.004, 0.51), xytext=(x0 + box_w + 0.004, 0.51),
                        xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.6})
    ax.set_title("From saved verdicts to a reviewed queue", fontsize=12)
    alt = ("Workflow: saved verdicts in both orders, canonicalise by flipping the reversed verdict back, "
           "risk model priority score, human review queue at the top 10 percent, reference-based evaluation.")
    return _save(fig, out_dir, "workflow", alt)


def make_all_figures(predictions: pd.DataFrame, metrics: dict, out_dir: str, primary_method: str) -> list[str]:
    paths = []
    paths += fig_cumulative(predictions, primary_method, "test_main", out_dir)
    paths += fig_four_category(predictions, "test_main", out_dir, method=primary_method)
    paths += fig_heldout_comparison(metrics, out_dir)
    paths += fig_reliability(predictions, primary_method, "test_main", out_dir)
    paths += fig_ablation(metrics, out_dir)
    paths += fig_workflow(out_dir)
    return paths
