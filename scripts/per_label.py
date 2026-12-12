"""Per-label view of the feature lead on all 71 statements: xresnet1d101 at each sampling rate and window length
against XGBoost on all three feature sets, on identical fold 10 records.

Each label gets the AUC of each model (mean over seeds) and the paired difference CNN minus features with a 95%
bootstrap interval from the same 1,000 resamples as the other comparisons. With 71 labels and no correction for
multiple testing, single labels are indicative only; the counts per category are the summary.

Usage: per_label.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import load_metadata  # noqa: E402
from evaluate import cnn_runs, feature_runs  # noqa: E402
from features import UNION, load_tables, task_split  # noqa: E402
from metrics import _resample_counts, _weighted_auc, bootstrap_indices, interval, per_label_auc  # noqa: E402
from summarize_curves import categories  # noqa: E402

RUNS = {"100 Hz": ROOT / "runs/repro/all/xresnet1d101", "500 Hz": ROOT / "runs/hz500/all/xresnet1d101",
        "5-s windows": ROOT / "runs/window5/all/xresnet1d101", "10-s windows": ROOT / "runs/window10/all/xresnet1d101",
        "500 Hz, paper setting": ROOT / "runs/hz500_paper/all/xresnet1d101"}


def label_boots(y, preds, counts):
    """Per-label AUC under each resample, averaged over seeds: shape (labels, resamples)."""
    return np.mean([[_weighted_auc(p[:, j], y[:, j].astype(bool), counts) for j in range(y.shape[1])]
                    for p in preds], axis=0)


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    split = task_split(records, statements, tables[UNION], "all")
    y, ids = split.y[split.test], split.ids[split.test]
    counts = _resample_counts(bootstrap_indices(y, 1000, seed=2026), len(y))
    groups = {k.replace(" statements", ""): v for k, v in categories("all", split.classes, statements).items()
              if k != "all statements"}

    feats = feature_runs(ROOT / "runs/features/all" / UNION.replace(" ", "_") / "xgb", ids)
    f_auc = np.mean([per_label_auc(y, p) for p in feats], axis=0)
    f_boots = label_boots(y, feats, counts)
    rows = [{"label": c, "description": str(statements.loc[c, "description"]),
             "categories": [g for g, m in groups.items() if m[j]], "positives": int(y[:, j].sum()),
             "features": round(float(f_auc[j]), 4)} for j, c in enumerate(split.classes)]
    summary = {}
    for name, run_dir in RUNS.items():
        preds = cnn_runs(sorted(run_dir.glob("seed?")), ids)
        c_auc = np.mean([per_label_auc(y, p) for p in preds], axis=0)
        diffs = label_boots(y, preds, counts) - f_boots
        for j, row in enumerate(rows):
            low, high = interval(diffs[j], 0.95)
            row[name] = {"auc": round(float(c_auc[j]), 4), "diff": round(float(c_auc[j] - f_auc[j]), 4),
                         "ci95": [round(low, 4), round(high, 4)],
                         "outcome": "CNN" if low > 0 else "features" if high < 0 else "tie"}
        summary[name] = {g: {k: sum(1 for j, r in enumerate(rows) if m[j] and r[name]["outcome"] == k)
                             for k in ("features", "tie", "CNN")} for g, m in {"all": np.ones(len(rows), bool), **groups}.items()}

    def line(r):
        diffs = " | ".join(f"{r[n]['diff']:+.3f} ({r[n]['ci95'][0]:+.3f} to {r[n]['ci95'][1]:+.3f})" for n in RUNS)
        return (f"| {r['label']} | {r['description']} | {', '.join(r['categories'])} | {r['positives']} "
                f"| {r['features']:.3f} | {diffs} |")

    every = "## Every label, sorted by the 100 Hz difference"
    lines = ["# Per-label differences on all 71 statements", "",
             "xresnet1d101 (mean of 3 seeds) minus XGBoost on all three feature sets, fold 10. A negative difference",
             "favours the features. Intervals are paired 95% bootstrap intervals without correction for 71 labels.",
             "The CNN reads 100 Hz with 2.5-s windows unless named otherwise.", "",
             "## Labels with a significant difference, per category", "",
             "| Input | Category | Features better | Tie | CNN better |", "| --- | --- | --- | --- | --- |"]
    for name, by_group in summary.items():
        lines += [f"| {name} | {g} | {v['features']} | {v['tie']} | {v['CNN']} |" for g, v in by_group.items()]
    lines += ["", every, "",
              "| Label | Description | Category | Positives | XGBoost AUC | "
              + " | ".join(f"CNN {n} minus features" for n in RUNS) + " |",
              "| --- " * (5 + len(RUNS)) + "|"]
    lines += [line(r) for r in sorted(rows, key=lambda r: r["100 Hz"]["diff"])]
    (ROOT / "reports/per_label.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/per_label.json").write_text(json.dumps({"summary": summary, "labels": rows}, indent=1))
    print("\n".join(lines[:lines.index(every)]))


if __name__ == "__main__":
    main()
