"""Learning-curve figure from reports/learning_curves.json, one panel per kind of label.

Usage: plot_curves.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PANELS = (("superdiagnostic", "superdiagnostic classes", "5 superdiagnostic classes"),
          ("all", "diagnostic statements", "Diagnostic statements"),
          ("all", "form statements", "Form statements"),
          ("all", "rhythm statements", "Rhythm statements"))
SERIES = (("cnn", "xresnet1d101", "#2a78d6"), ("xgb", "XGBoost", "#eb6834"), ("lr", "Logistic regression", "#1baf7a"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def main():
    rows = json.loads((ROOT / "reports/learning_curves.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True, constrained_layout=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (task, category, title) in zip(axes, PANELS):
        panel = sorted((r for r in rows if r["task"] == task and r["category"] == category), key=lambda r: r["fraction"])
        x = np.array([np.mean(r["n_train"]) for r in panel])
        for key, label, colour in SERIES:
            y = np.array([r[key] for r in panel])
            if f"{key}_sd" in panel[0]:
                sd = np.array([r[f"{key}_sd"] for r in panel])
                ax.fill_between(x, y - sd, y + sd, color=colour, alpha=0.16, linewidth=0)
            ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=5, markeredgecolor="#fcfcfb",
                    markeredgewidth=1, label=label, solid_capstyle="round")
        ax.set_xscale("log")
        ax.set_xticks([200, 1000, 5000, 17000], ["200", "1,000", "5,000", "17,000"])
        ax.minorticks_off()
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Training records", color=MUTED, fontsize=9)
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Macro-AUC, fold 10", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower right")
    out = ROOT / "reports/figures/learning_curves.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    print(out)


if __name__ == "__main__":
    main()
