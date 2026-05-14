## This script was generated using Claude Opus 4.6

"""
For each experiment, render a single PNG with two panels side by side:

    LEFT:  AI vs Human mean fill-in scores per evaluator (95% CI bars)
    RIGHT: ROC curves per evaluator

This is the report-ready combined plot. Drops straight into a
Medium-style article body.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

EXPERIMENTS_DIR = Path("experiments")
MODELS = ["GPT", "Claude", "Gemini"]

# Medium-aligned palette
BG     = "#ffffff"
INK    = "#242424"
SUBTLE = "#757575"
GRID   = "#e8e8e8"
# SE bars: Medium green + grey
CLASS_COLORS = {"AI": "#1a8917", "Human": "#757575"}
# ROC curves: green + warm orange + deep blue — three distinct hues
ROC_COLORS   = {"GPT": "#d97950", "Claude": "#1a8917", "Gemini": "#3a5a8c"}
CHANCE_COLOR = SUBTLE

CI95 = 1.96

plt.rcParams.update({
    "font.family": "serif",
    # Medium's actual body stack (with cross-platform fallbacks)
    "font.serif":  ["Charter", "Source Serif Pro", "Iowan Old Style",
                    "Apple Garamond", "Baskerville", "Georgia",
                    "Times New Roman", "DejaVu Serif"],
    "font.size":   11,
    "axes.edgecolor":   GRID,
    "axes.linewidth":   1.0,
    "axes.labelcolor":  "#4a4a4a",
    "axes.titleweight": "regular",
    "axes.titlesize":   13,
    "axes.labelsize":   12,
    "xtick.color":      INK,
    "ytick.color":      INK,
    "xtick.labelsize":  11,
    "ytick.labelsize":  11,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
})


def mean_and_se(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return mean, se


def style_axis(ax, with_left_spine=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if not with_left_spine:
        ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", length=4, color=GRID)
    ax.tick_params(axis="y", length=0)


def plot_se_panel(ax, scores: dict):
    active_models = [m for m in MODELS
                     if scores.get("AI", {}).get(m)
                     and scores.get("Human", {}).get(m)]
    if not active_models:
        ax.set_axis_off()
        return
    x = np.arange(len(active_models))
    width = 0.38

    LEGEND_LABELS = {"AI": "LLM Generated Text", "Human": "Human Text"}
    for offset, label in zip([-width / 2, width / 2], ["AI", "Human"]):
        means, ses = [], []
        for model in active_models:
            m, s = mean_and_se(scores[label][model])
            means.append(m); ses.append(s)
        ci = [s * CI95 for s in ses]

        ax.bar(x + offset, means, width,
               yerr=ci, capsize=5,
               color=CLASS_COLORS[label], alpha=1.0,
               edgecolor="none", linewidth=0,
               label=LEGEND_LABELS[label],
               error_kw={"linewidth": 1.0, "ecolor": INK, "capthick": 1.0})
        for i, (m, c) in enumerate(zip(means, ci)):
            if not np.isnan(m):
                ax.text(x[i] + offset, m + (c if not np.isnan(c) else 0) + 0.018,
                        f"{m:.2f}±{c:.2f}" if not np.isnan(c) else f"{m:.2f}",
                        ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(active_models)
    ax.set_ylabel("Mean accuracy")
    ax.set_ylim(0, 1.05)
    style_axis(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=11,
              labelcolor=INK, handlelength=1.6)


def plot_roc_panel(ax, scores: dict):
    for model in MODELS:
        ai = scores.get("AI", {}).get(model)
        hu = scores.get("Human", {}).get(model)
        if not ai or not hu:
            continue
        y_true = np.array([1] * len(ai) + [0] * len(hu))
        y_scores = np.array(ai + hu, dtype=float)
        if len(np.unique(y_true)) < 2 or len(np.unique(y_scores)) < 2:
            fpr, tpr, roc_auc = np.array([0, 1]), np.array([0, 1]), 0.5
        else:
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=ROC_COLORS[model], lw=2.2,
                marker="o", markersize=4,
                label=f"{model} (AUROC = {roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], color=CHANCE_COLOR, lw=1, linestyle=":", label="chance")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    # ax.set_title("ROC curves", loc="left", color=INK, pad=10)
    style_axis(ax)
    ax.grid(color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False, fontsize=10,
              labelcolor=INK, handlelength=2)


def render_experiment(exp_dir: Path):
    exp_num = exp_dir.name
    scores_path = exp_dir / "scores.json"
    if not scores_path.exists():
        print(f"experiment {exp_num}: no scores.json")
        return
    with open(scores_path) as f:
        scores = json.load(f)

    fig, (ax_se, ax_roc) = plt.subplots(1, 2, figsize=(13, 5.5),
                                        gridspec_kw={"width_ratios": [1, 1]})
    plot_se_panel(ax_se, scores)
    plot_roc_panel(ax_roc, scores)

    # fig.suptitle(f"Experiment {exp_num}", x=0.02, ha="left",
    #              fontsize=15, color=INK, y=1.00)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out = exp_dir / "se_and_roc.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out}")


def main():
    if not EXPERIMENTS_DIR.exists():
        raise SystemExit(f"{EXPERIMENTS_DIR} not found — run from source/")

    for exp_dir in sorted(EXPERIMENTS_DIR.iterdir(),
                          key=lambda p: int(p.name) if p.name.isdigit() else 99):
        if exp_dir.is_dir() and exp_dir.name.isdigit():
            render_experiment(exp_dir)


if __name__ == "__main__":
    main()
