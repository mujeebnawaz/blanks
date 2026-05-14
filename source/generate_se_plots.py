## This script was generated using Claude Opus 4.6

"""
Standard error plots: mean fill-in score for AI vs Human texts,
per evaluator model (GPT, Claude, Gemini) — used as cross-validation.

For each experiment, plots grouped bars:
    x-axis: evaluator model (GPT, Claude, Gemini)
    bars:   AI mean score, Human mean score (side by side)
    error:  standard error of the mean (std / sqrt(n))
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

EXPERIMENTS_DIR = Path("experiments")
MODELS = ["GPT", "Claude", "Gemini"]

# Medium-aligned palette: white bg, charcoal text, restrained accents
BG          = "#ffffff"
INK         = "#242424"
SUBTLE      = "#757575"
GRID        = "#e8e8e8"
CLASS_COLORS = {"AI": "#1a8917", "Human": "#757575"}  # Medium green + secondary grey

CI95 = 1.96  # multiplier for 95% confidence interval

# Global matplotlib styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["Georgia", "Charter", "DejaVu Serif"],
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


def load_scores(exp_dir: Path) -> dict:
    with open(exp_dir / "scores.json", "r") as f:
        return json.load(f)


def mean_and_se(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return mean, se


def plot_experiment(scores: dict, exp_dir: Path, exp_num: str):
    # Use only evaluators that actually have data in this experiment
    active_models = [m for m in MODELS
                     if scores.get("AI", {}).get(m)
                     and scores.get("Human", {}).get(m)]
    if not active_models:
        print(f"  exp {exp_num}: no evaluator has both AI and Human data, skipping")
        return None

    x = np.arange(len(active_models))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8, 6))

    summary = {}

    LEGEND_LABELS = {"AI": "LLM Generated Text", "Human": "Human Text"}
    for offset, label in zip([-width / 2, width / 2], ["AI", "Human"]):
        means, ses = [], []
        for model in active_models:
            m, s = mean_and_se(scores[label][model])
            means.append(m)
            ses.append(s)
        summary[label] = {
            m: {"mean": means[i], "se": ses[i], "n": len(scores[label][m])}
            for i, m in enumerate(active_models)
        }

        ci = [s * CI95 for s in ses]

        ax.bar(
            x + offset, means, width,
            yerr=ci, capsize=5,
            color=CLASS_COLORS[label], alpha=1.0,
            edgecolor="none", linewidth=0,
            label=LEGEND_LABELS[label],
            error_kw={"linewidth": 1.0, "ecolor": INK, "capthick": 1.0},
        )

        for i, (m, c) in enumerate(zip(means, ci)):
            ax.text(
                x[i] + offset, m + c + 0.018,
                f"{m:.2f}±{c:.2f}",
                ha="center", va="bottom",
                fontsize=9, color=INK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(active_models)
    ax.set_ylabel("Mean accuracy")
    ax.set_ylim(0, 1.05)

    # Strip top/right spines, keep only bottom (light) spine
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    ax.tick_params(axis="x", length=4, color=GRID)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)

    leg = ax.legend(
        loc="upper right",
        frameon=False, fontsize=11,
        labelcolor=INK, handlelength=1.6,
    )
    plt.tight_layout()

    out = exp_dir / "se_bars.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out}")

    return summary


def main():
    if not EXPERIMENTS_DIR.exists():
        raise SystemExit(f"{EXPERIMENTS_DIR} not found — run from source/")

    all_summary = {}
    exp_dirs = sorted(
        (p for p in EXPERIMENTS_DIR.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )

    for exp_dir in exp_dirs:
        scores_path = exp_dir / "scores.json"
        if not scores_path.exists():
            continue
        exp_num = exp_dir.name
        print(f"experiment {exp_num}:")
        scores = load_scores(exp_dir)
        summary = plot_experiment(scores, exp_dir, exp_num)
        if summary is None:
            continue
        all_summary[exp_num] = summary

        # Only print rows for evaluators that actually have data for this experiment.
        for label in ("AI", "Human"):
            row = "    " + label.ljust(6) + "  " + "  ".join(
                f"{m}: {summary[label][m]['mean']:.3f}±{summary[label][m]['se']:.3f}"
                for m in MODELS
                if m in summary[label]
            )
            print(row)

    out = EXPERIMENTS_DIR / "se_summary.json"
    with open(out, "w") as f:
        json.dump(all_summary, f, indent=2)
    print(f"\nsummary written to {out}")


if __name__ == "__main__":
    main()
