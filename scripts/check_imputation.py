"""XGBoost with training-fold median imputation against its native handling of missing values.

The proposal planned median imputation for every feature model; the benchmark lets XGBoost treat a gap as a
value of its own, because a feature an algorithm could not measure can carry information. This check refits
each task's best XGBoost cell (by fold 9) with median imputation and scores both on the same fold 10 records.

Usage: check_imputation.py [--device cuda]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import TASKS, load_metadata  # noqa: E402
from evaluate import cell_meta, difference, feature_runs, mean_auc, mean_boots  # noqa: E402
from feature_models import cell_dir, run_cell, save  # noqa: E402
from features import load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    candidates = json.loads((ROOT / "reports/feature_models.json").read_text())["all"]
    rows = []
    for task in TASKS:
        name = max((r for r in candidates if r["task"] == task and r["model"] == "xgb"), key=lambda r: r["fold9"])["features"]
        split = task_split(records, statements, tables[name], task)
        native, median = cell_dir(task, name, "xgb"), cell_dir(task, name, "xgb_median")
        if not (median / "meta.json").exists():
            started = time.time()
            pred_val, pred_test, params, val_auc = run_cell(split, "xgb_median", 1, args.device)
            save(median, pred_val, pred_test, split, params, val_auc, time.time() - started)
        y, ids = split.y[split.test], split.ids[split.test]
        resamples = bootstrap_indices(y, 1000, seed=2026)
        preds = {"native": feature_runs(native, ids), "median": feature_runs(median, ids)}
        points = {k: mean_auc(y, p) for k, p in preds.items()}
        boots = {k: mean_boots(y, p, resamples) for k, p in preds.items()}
        rows.append({"task": task, "features": name,
                     "fold9": {"native": round(sum(cell_meta(native)["val_auc"]) / len(preds["native"]), 4),
                               "median": round(sum(cell_meta(median)["val_auc"]) / len(preds["median"]), 4)},
                     "fold10": {k: round(v, 4) for k, v in points.items()},
                     "native_minus_median": difference(points["native"], boots["native"], points["median"], boots["median"])})
        print(json.dumps(rows[-1]), flush=True)

    lines = ["# XGBoost: native missing values against median imputation", "",
             "| Task | Features | Fold 9 native | Fold 9 median | Fold 10 native | Fold 10 median | Native - median (95% CI) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        d = r["native_minus_median"]
        lines.append(f"| {r['task']} | {r['features']} | {r['fold9']['native']:.4f} | {r['fold9']['median']:.4f} "
                     f"| {r['fold10']['native']:.4f} | {r['fold10']['median']:.4f} "
                     f"| {d['diff']:+.4f} ({d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}) |")
    (ROOT / "reports/check_imputation.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/check_imputation.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
