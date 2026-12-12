"""Every feature model against the CNNs at full training size, on identical fold 10 records.

The candidates are XGBoost and logistic regression on the three feature sets and their union, and the Random
Forests of compare_full_data.py on the three feature sets. For each task the best candidate is the one with
the highest fold 9 macro-AUC. Fold 10 is read only for the final numbers.

Usage: compare_feature_models.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, load_metadata  # noqa: E402
from evaluate import cell_meta, cnn_runs, difference, feature_runs, mean_auc, mean_boots  # noqa: E402
from features import FEATURE_SETS, load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices, interval  # noqa: E402

CNNS = ("xresnet1d101", "inception1d")
LABELS = {"xgb": "XGBoost", "lr": "Logistic regression", "rf": "Random Forest"}


def candidates(task, tables, forests):
    """(feature set, model, fold 9 score, fold 10 predictions per seed, record ids) for one task."""
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    for name, table in tables.items():
        split = task_split(records, statements, table, task)
        y_test, ids = split.y[split.test], split.ids[split.test]
        for model in ("xgb", "lr"):
            cell = ROOT / "runs/features" / task / name.replace(" ", "_") / model
            yield name, model, float(np.mean(cell_meta(cell)["val_auc"])), feature_runs(cell, ids), y_test, ids
        if name in FEATURE_SETS:
            row = next(r for r in forests if r["task"] == task and r["features"] == name)
            preds = np.load(ROOT / "runs/full_data" / f"{task}_{FEATURE_SETS[name]}_rf_pred_test.npy")
            yield name, "rf", max(row["val_auc_by_depth"].values()), list(preds), y_test, ids


def main():
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    forests = json.loads((ROOT / "reports/full_data_comparison.json").read_text())
    rows, best_rows = [], []
    for task in TASKS:
        task_rows = []
        for name, model, val, preds, y, ids in candidates(task, tables, forests):
            resamples = bootstrap_indices(y, 1000, seed=2026)
            auc, boots = mean_auc(y, preds), mean_boots(y, preds, resamples)
            row = {"task": task, "features": name, "model": model, "n_test": len(y), "fold9": round(val, 4),
                   "fold10": round(auc, 4), "ci95": [round(v, 4) for v in interval(boots, 0.95)]}
            for cnn in CNNS:
                cnn_preds = cnn_runs(sorted((ROOT / "runs/repro" / task / cnn).glob("seed?")), ids)
                cnn_auc = mean_auc(y, cnn_preds)
                row[cnn] = {"auc": round(cnn_auc, 4),
                            **difference(cnn_auc, mean_boots(y, cnn_preds, resamples), auc, boots)}
            task_rows.append(row)
            print(json.dumps(row), flush=True)
        rows += task_rows
        best_rows.append(max(task_rows, key=lambda r: r["fold9"]))

    def cell(c):
        return f"{c['auc']:.3f} | {c['diff']:+.3f} ({c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f})"

    head = ("| Task | Features | Model | Fold 9 | Fold 10 | xresnet1d101 | Difference (95% CI) "
            "| inception1d | Difference (95% CI) |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    lines = ["# Feature models against the CNNs, full training size", "",
             "Each row scores both sides on the same fold 10 records. A difference above zero favours the CNN.", "",
             "## Best feature model per task, chosen on fold 9", "", head]
    for table_rows, title in ((best_rows, None), (rows, "## All candidates")):
        if title:
            lines += ["", title, "", head]
        for r in table_rows:
            lines.append(f"| {r['task']} | {r['features']} | {LABELS[r['model']]} | {r['fold9']:.3f} | {r['fold10']:.3f} "
                         f"| {cell(r['xresnet1d101'])} | {cell(r['inception1d'])} |")
    (ROOT / "reports/feature_models.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/feature_models.json").write_text(json.dumps({"best": best_rows, "all": rows}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
