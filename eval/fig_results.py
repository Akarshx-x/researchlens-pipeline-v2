"""ROUGE comparison, verifier results by premise count and latency breakdown,
drawn only from the results JSON."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STAGE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
NAMES = {"lead3": "Lead-3", "lead": "Lead (200 words)", "random": "Random", "textrank": "TextRank",
         "bert_all": "BERT, all sentences", "bert_first40": "BERT, first 40",
         "bert_untuned": "BERT untuned", "oracle": "Greedy oracle (reference)"}


def style(ax, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(out / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}")


def rouge_figure(metrics, out):
    datasets = [d for d in common.DATASETS if f"e1.{d}.lead.rouge1" in metrics]
    fig, axes = plt.subplots(len(datasets), 3, figsize=(11, 3.4 * len(datasets)),
                             sharey=True, squeeze=False)
    systems = list(NAMES)
    for row, ds in zip(axes, datasets):
        for ax, (m, title) in zip(row, [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"),
                                        ("rougeL", "ROUGE-L")]):
            v = [metrics[f"e1.{ds}.{s}.{m}"] for s in systems]
            err = [[x["mean"] - x["lo"] for x in v], [x["hi"] - x["mean"] for x in v]]
            ax.barh(range(len(v)), [x["mean"] for x in v], xerr=err, height=0.65, color=BLUE,
                    error_kw=dict(ecolor=INK, lw=1, capsize=2))
            ax.set_yticks(range(len(v)), [NAMES[s] for s in systems])
            ax.set_title(f"{ds}: {title} F1 (n={v[0]['n']})", fontsize=10, color=INK)
            style(ax)
    axes[0][0].invert_yaxis()  # shared by all panels
    fig.text(0.5, -0.01, "Bars: mean; whiskers: 95% bootstrap interval. Oracle uses its own length.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out, "rouge_comparison.png")


def verifier_figure(metrics, out):
    points = [("shipped", None), ("distract50", 50), ("distract150", 150), ("distract300", 300)]
    x = [n or round(metrics["e3.shipped.premises_mean"]) for _, n in points]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, color, marker in [("precision", BLUE, "o"), ("recall", ORANGE, "s"), ("f1", AQUA, "^")]:
        v = [metrics[f"e3.{m}.{name}"] for m, _ in points]
        ax.errorbar(x, [a["mean"] for a in v],
                    yerr=[[a["mean"] - a["lo"] for a in v], [a["hi"] - a["mean"] for a in v]],
                    color=color, marker=marker, lw=2, ms=7, capsize=3, label=name.upper()
                    if name == "f1" else name.capitalize())
    ax.set_xticks(x, [f"{x[0]}\n(abstract only)"] + [str(i) for i in x[1:]])
    ax.set_xlabel("Premise sentences per claim")
    ax.set_ylim(0, 1)
    ax.set_title(f"Verifier on SciFact dev (n={metrics['e3.shipped.f1']['n']})", fontsize=10)
    ax.legend(frameon=False, ncols=3)
    style(ax, "y")
    save(fig, out, "verifier_by_premises.png")


def latency_figure(metrics, out):
    groups = [("Model loading", ["imports", "load_embedder", "load_bert", "load_nli"]),
              ("PDF + indexing", ["ingest", "embed_index"]), ("Retrieval", ["retrieval"]),
              ("BERT extract", ["bert_extract"]), ("LLM rewrite", ["llm_rewrite"]),
              ("NLI verify", ["nli_verify", "nli_verify_draft"])]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    left = [0.0, 0.0]
    for (label, stages), color in zip(groups, STAGE_COLORS):
        values = [sum(metrics.get(f"e5.{ph}.{s}.seconds", {}).get("mean", 0) for s in stages)
                  for ph in ("cold", "warm")]
        if any(values):
            ax.barh([0, 1], values, left=left, height=0.55, color=color, label=label,
                    edgecolor="white", linewidth=1.5)
            left = [a + b for a, b in zip(left, values)]
    for i, total in enumerate(left):
        ax.text(total, i, f"  {total:.1f} s", va="center", fontsize=9, color=INK)
    ax.set_yticks([0, 1], ["Cold", "Warm"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.12)
    ax.set_xlabel(f"Seconds, mean of {metrics['e5.cold.total.seconds']['n']} papers"
                  + ("" if "e5.warm.llm_rewrite.seconds" in metrics
                     else " (no LLM stage; NLI checks the draft)"))
    ax.legend(frameon=False, ncols=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style(ax)
    save(fig, out, "latency_breakdown.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=common.RESULTS_DIR)
    p.add_argument("--out", type=Path, default=common.FIGURES_DIR)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in [("e1", rouge_figure), ("e3", verifier_figure), ("e5", latency_figure)]:
        path = args.results / f"{name}.json"
        if path.exists():
            draw(json.loads(path.read_text())["metrics"], args.out)
        else:
            print(f"skipped: no {path}")


if __name__ == "__main__":
    main()
