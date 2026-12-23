"""Architecture diagram (PNG, 300 dpi), following the pipeline in the code."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import common

INK, MUTED, EDGE, FILL = "#191919", "#666666", "#257de0", "#eef5fd"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=common.FIGURES_DIR)
    p.add_argument("--llm-label", default="LLM", help="e.g. 'Llama 3.1 8B (Ollama)'")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, text, w=19, h=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1",
                                    fc=FILL, ec=EDGE, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color=INK)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))

    box(1, 26, "PDF upload\n(Streamlit)", w=15)
    box(21, 26, "PyPDF loading,\n1000/200 chunks,\nback matter dropped")
    box(46, 45, "BERT sentence\nscoring: top 4/10/18,\nreading order")
    box(46, 24, "MiniLM embeddings\n+ FAISS index")
    box(46, 5, "View instruction or\nchat question")
    box(71, 45, f"{args.llm_label}:\nrewrite draft", w=17)
    box(71, 15, f"{args.llm_label}:\nanswer from\ntop 3 chunks", w=17)
    box(93, 26, "DeBERTa NLI:\neach sentence vs\nsource sentences", w=16)
    box(93, 5, "Answer with\nverified / flagged\nbadges", w=16)
    arrow((16.5, 30.5), (20.5, 30.5))
    arrow((40.5, 33), (45.5, 48))
    arrow((40.5, 29), (45.5, 29))
    arrow((65.5, 49.5), (70.5, 49.5))
    arrow((65.5, 27), (70.5, 22))
    arrow((65.5, 10), (70.5, 17))
    arrow((88.5, 48), (98, 35.5))
    arrow((88.5, 20), (93, 26.5))
    arrow((101, 25.5), (101, 14.5))
    ax.text(55.5, 56.5, "Summary path", ha="center", fontsize=10, color=MUTED)
    ax.text(55.5, 1, "Views and chat path", ha="center", fontsize=10, color=MUTED)
    ax.text(104, 39.5, "premises: whole paper\n(summary) or retrieved\nchunks (views, chat)",
            ha="center", va="bottom", fontsize=8, color=MUTED)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "architecture.png", dpi=300, bbox_inches="tight")
    print(f"wrote {args.out / 'architecture.png'}")


if __name__ == "__main__":
    main()
