"""Late fusion: a weighted average of CNN and XGBoost probabilities, as a check for complementary information.

For each task, seed k of the CNN (xresnet1d101) is paired with seed k of XGBoost on all three feature sets. The
weight w in p = w * CNN + (1 - w) * XGBoost is chosen on fold 9 from 0, 0.1, ..., 1 by mean macro-AUC over the
three pairs. On fold 10 the fused model is compared with each part on identical records with the same 1,000
resamples as the other comparisons.

Usage: late_fusion.py [HZ ...]    (default: 100, and 500 if those runs are finished)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, VAL_FOLD, load_metadata, task_targets  # noqa: E402
from evaluate import align, cnn_runs, difference, feature_runs, mean_auc, mean_boots  # noqa: E402
from features import UNION, load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices, macro_auc  # noqa: E402

RUNS = {100: ROOT / "runs/repro", 500: ROOT / "runs/hz500"}
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)


def cnn_val(dirs, records, statements, task, ids):
    """Fold 9 predictions of each run, reordered to `ids`. Rows follow load_task's record order."""
    keep = task_targets(records, statements, task)[0]
    kept = records[keep]
    run_ids = kept.index[kept["strat_fold"] == VAL_FOLD].to_numpy()
    return [align(np.load(d / "pred_val.npy"), run_ids, ids) for d in dirs]


def main():
    rates = [int(a) for a in sys.argv[1:]] or [hz for hz in RUNS if len(list(RUNS[hz].glob("*/xresnet1d101/seed?/metrics.json"))) == 18]
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    table = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")[UNION]
    rows = []
    for task in TASKS:
        split = task_split(records, statements, table, task)
        y_val, ids_val = split.y[split.val], split.ids[split.val]
        y, ids = split.y[split.test], split.ids[split.test]
        resamples = bootstrap_indices(y, 1000, seed=2026)
        cell = ROOT / "runs/features" / task / UNION.replace(" ", "_") / "xgb"
        x_val = [align(p, np.load(cell / "ids_val.npy"), ids_val) for p in np.load(cell / "pred_val.npy")]
        x_test = feature_runs(cell, ids)
        x_auc, x_boots = mean_auc(y, x_test), mean_boots(y, x_test, resamples)
        for hz in rates:
            dirs = sorted((RUNS[hz] / task / "xresnet1d101").glob("seed?"))
            c_val = cnn_val(dirs, records, statements, task, ids_val)
            c_test = cnn_runs(dirs, ids)
            fold9 = {float(w): float(np.mean([macro_auc(y_val, w * c + (1 - w) * x) for c, x in zip(c_val, x_val)]))
                     for w in WEIGHTS}
            w = max(fold9, key=fold9.get)
            fused = [w * c + (1 - w) * x for c, x in zip(c_test, x_test)]
            f_auc, f_boots = mean_auc(y, fused), mean_boots(y, fused, resamples)
            c_auc, c_boots = mean_auc(y, c_test), mean_boots(y, c_test, resamples)
            row = {"task": task, "hz": hz, "weight_cnn": w, "fold9": {k: round(v, 4) for k, v in fold9.items()},
                   "cnn": round(c_auc, 4), "xgb": round(x_auc, 4), "fused": round(f_auc, 4),
                   "fused_minus_xgb": difference(f_auc, f_boots, x_auc, x_boots),
                   "fused_minus_cnn": difference(f_auc, f_boots, c_auc, c_boots)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    def diff(d):
        return f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"

    lines = ["# Late fusion of xresnet1d101 and XGBoost", "",
             "p = w * CNN + (1 - w) * XGBoost on all three feature sets, w chosen on fold 9. Fold 10 macro-AUC, mean of 3",
             "seed pairs, identical records; paired 95% bootstrap intervals (1,000 resamples).", "",
             "| Task | CNN input | w (CNN) | CNN | XGBoost | Fused | Fused minus XGBoost | Fused minus CNN |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['task']} | {r['hz']} Hz | {r['weight_cnn']:.1f} | {r['cnn']:.3f} | {r['xgb']:.3f} | {r['fused']:.3f} "
              f"| {diff(r['fused_minus_xgb'])} | {diff(r['fused_minus_cnn'])} |" for r in rows]
    (ROOT / "reports/late_fusion.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/late_fusion.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
