"""Figures for the final report, drawn from the result tables in reports/.

Nothing is trained or rescored here: every value comes from reports/feature_models.json,
reports/variants.json and reports/learning_curves.json. Output: reports/final_report/figures/*.pdf

Usage: python scripts/plot_report_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "final_report" / "figures"

TASKS = (("all", "All statements (71)"), ("diagnostic", "Diagnostic (44)"), ("subdiagnostic", "Subdiagnostic (23)"),
         ("superdiagnostic", "Superdiagnostic (5)"), ("form", "Form (19)"), ("rhythm", "Rhythm (12)"))

# Same blue and orange as reports/figures/learning_curves.png: blue is the network, orange the features.
NET, FEAT, TIE = "#2a78d6", "#eb6834", "#8d8c88"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.titlesize": 8.5, "font.family": "DejaVu Sans"})


def outcome_colour(diff, lo, hi):
    if lo > 0:
        return NET
    if hi < 0:
        return FEAT
    return TIE


def forest_grid(rows_per_task, labels, xlabel, path, group_breaks=(), height=4.2):
    """One panel per task; each row is a difference with its 95% interval, network minus features."""
    fig, axes = plt.subplots(2, 3, figsize=(7.0, height), sharey=True, sharex=True, constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    n = len(labels)
    ys = list(range(n))[::-1]
    lo_all = min(r[1] for rows in rows_per_task.values() for r in rows)
    hi_all = max(r[2] for rows in rows_per_task.values() for r in rows)
    pad = 0.01
    for ax, (task, title) in zip(axes.flat, TASKS):
        ax.set_facecolor(SURFACE)
        for b in group_breaks:
            ax.axhline(n - b - 0.5, color=GRID, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for y, (diff, lo, hi) in zip(ys, rows_per_task[task]):
            c = outcome_colour(diff, lo, hi)
            ax.plot([lo, hi], [y, y], color=c, linewidth=1.6, solid_capstyle="round")
            ax.plot(diff, y, "o", color=c, markersize=4.2, markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlim(lo_all - pad, hi_all + pad)
        ax.set_ylim(-0.7, n - 0.3)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=7.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0, 0].set_yticks(ys)
    axes[0, 0].set_yticklabels(labels)
    fig.supxlabel(xlabel, color=MUTED, fontsize=8)
    handles = [Line2D([], [], color=c, marker="o", linewidth=1.6, markersize=4.2, markeredgecolor=SURFACE, label=t)
               for c, t in ((NET, "Network better"), (TIE, "Tie (interval contains 0)"), (FEAT, "Features better"))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
               fontsize=7.5, labelcolor=INK)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def feature_models_figure():
    data = json.loads((REPORTS / "feature_models.json").read_text())["all"]
    order = [("rf", "Uni-G"), ("rf", "12SL"), ("rf", "ECGDeli"),
             ("lr", "Uni-G"), ("lr", "12SL"), ("lr", "ECGDeli"), ("lr", "All three"),
             ("xgb", "Uni-G"), ("xgb", "12SL"), ("xgb", "ECGDeli"), ("xgb", "All three")]
    names = {"rf": "Random Forest", "lr": "Logistic regression", "xgb": "XGBoost"}
    rows = {}
    for task, _ in TASKS:
        by_key = {(r["model"], r["features"]): r for r in data if r["task"] == task}
        rows[task] = [(by_key[k]["xresnet1d101"]["diff"], *by_key[k]["xresnet1d101"]["ci95"]) for k in order]
    labels = [f"{names[m]}, {s}" for m, s in order]
    forest_grid(rows, labels, "xresnet1d101 minus feature model", OUT / "feature_models.pdf",
                group_breaks=(3, 7), height=4.0)


def variants_figure():
    data = {}
    for r in json.loads((REPORTS / "variants.json").read_text())["rows"]:
        data.setdefault(r["task"], r)  # task "all" also has rows per statement category; the first is all 71
    assert data["all"]["category"] == "all statements"
    order = [("xresnet1d101", "xresnet1d101"), ("inception1d", "inception1d"), ("500 Hz", "xresnet1d101, 500 Hz"),
             ("inception1d 500 Hz", "inception1d, 500 Hz"), ("5-s windows", "xresnet1d101, 5-s windows"),
             ("10-s windows", "xresnet1d101, 10-s windows"), ("500 Hz, paper setting", "xresnet1d101, appendix setting"),
             ("Transformer", "Transformer"), ("Fusion", "Features in CNN head"), ("Late fusion", "Late fusion")]
    rows = {task: [(data[task]["minus_features"][k]["diff"], *data[task]["minus_features"][k]["ci95"])
                   for k, _ in order] for task, _ in TASKS}
    forest_grid(rows, [t for _, t in order], "Network minus XGBoost on all three sets", OUT / "variants.pdf",
                group_breaks=(8,), height=4.4)


def curves_figure():
    """Learning curves as in scripts/plot_curves.py, laid out 2 x 2 for the page."""
    import numpy as np

    rows = json.loads((REPORTS / "learning_curves.json").read_text())
    panels = (("superdiagnostic", "superdiagnostic classes", "Superdiagnostic model, 5 classes"),
              ("all", "diagnostic statements", "All-statements model: diagnostic (44)"),
              ("all", "form statements", "All-statements model: form (19)"),
              ("all", "rhythm statements", "All-statements model: rhythm (12)"))
    series = (("cnn", "xresnet1d101", NET), ("xgb", "XGBoost", FEAT), ("lr", "Logistic regression", "#1baf7a"))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), sharey=True, constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (task, category, title) in zip(axes.flat, panels):
        panel = sorted((r for r in rows if r["task"] == task and r["category"] == category), key=lambda r: r["fraction"])
        x = np.array([np.mean(r["n_train"]) for r in panel])
        for key, label, colour in series:
            y = np.array([r[key] for r in panel])
            if f"{key}_sd" in panel[0]:
                sd = np.array([r[f"{key}_sd"] for r in panel])
                ax.fill_between(x, y - sd, y + sd, color=colour, alpha=0.16, linewidth=0)
            ax.plot(x, y, color=colour, linewidth=1.8, marker="o", markersize=4.2, markeredgecolor=SURFACE,
                    markeredgewidth=0.8, label=label, solid_capstyle="round")
        ax.set_xscale("log")
        ax.set_xticks([200, 1000, 5000, 17000])
        ax.set_xticklabels(["200", "1,000", "5,000", "17,000"])
        ax.minorticks_off()
        ax.set_title(title, loc="left", color=INK)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=7.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-AUC, fold 10", color=MUTED)
    fig.supxlabel("Training records (log scale)", color=MUTED, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
               fontsize=7.5, labelcolor=INK)
    fig.savefig(OUT / "learning_curves.pdf", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    feature_models_figure()
    variants_figure()
    curves_figure()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
