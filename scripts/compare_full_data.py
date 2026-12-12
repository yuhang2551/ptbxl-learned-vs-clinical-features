"""CNNs against Random Forests on PTB-XL+ features, on identical fold 10 records, at full training size.

This is the like-for-like version of the comparison in PTB-XL+ Table 2. Unlike the released code:
ecg_id is not a feature; missing values are filled with training medians; train, fold 9 and fold 10
keep only records with at least one label in the task, as in the 2021 benchmark; tree depth is
chosen on fold 9; and both sides are scored on the same fold 10 records with paired resamples.

The forest itself is the release's: scikit-learn defaults with 100 trees. Depth is chosen with seed 0, and
the reported value is the mean over forest seeds, as the CNN value is the mean over its three seeds.

Usage: compare_full_data.py [--jobs 12] [--seeds 5]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_metadata, task_targets  # noqa: E402
from metrics import bootstrap_indices, bootstrap_macro_auc, interval, macro_auc  # noqa: E402

DATA_DIR = ROOT / "data/ptbxl_v1.0.1"
FEATURES = ROOT / "data/ptbxl_plus_v1.0.1/features"
RUNS = ROOT / "runs/repro"
OUT = ROOT / "runs/full_data"
DEPTHS = [5, 10, 15, 20, 30, None]
FEATURE_SETS = {"Uni-G": "unig", "12SL": "12sl", "ECGDeli": "ecgdeli"}


def positive_probability(forest, X):
    """Probability of the positive class per label, from a multi-output forest."""
    probs = forest.predict_proba(X)
    return np.stack([
        p[:, list(c).index(1)] if 1 in c else np.zeros(len(X))
        for p, c in zip(probs, forest.classes_)
    ], axis=1)


def fit_forest(X, y, depth, jobs, seed=0):
    forest = RandomForestClassifier(max_depth=depth, n_jobs=jobs, random_state=seed)
    return forest.fit(X, y.astype(int))


def cnn_predictions(task, model, ids):
    """Fold 10 predictions per seed, reordered to `ids`."""
    preds = []
    for run in sorted((RUNS / task / model).glob("seed?")):
        run_ids = np.load(run / "ids_test.npy")
        position = {int(i): n for n, i in enumerate(run_ids)}
        preds.append(np.load(run / "pred_test.npy")[[position[int(i)] for i in ids]])
    return preds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    records, statements = load_metadata(DATA_DIR)
    tables = {name: pd.read_csv(FEATURES / f"{stem}_features.csv").set_index("ecg_id")
              for name, stem in FEATURE_SETS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASKS:
        keep, y, classes = task_targets(records, statements, task)
        ids = records.index[keep].to_numpy()
        folds = records["strat_fold"].to_numpy()[keep]
        for name, table in tables.items():
            has_features = np.isin(ids, table.index)
            X = table.reindex(ids[has_features]).to_numpy(dtype=np.float32)
            y_kept, folds_kept, ids_kept = y[has_features], folds[has_features], ids[has_features]
            train = np.isin(folds_kept, list(TRAIN_FOLDS))
            val, test = folds_kept == VAL_FOLD, folds_kept == TEST_FOLD

            medians = np.nanmedian(X[train], axis=0)
            medians[np.isnan(medians)] = 0.0
            X = np.where(np.isnan(X), medians, X)

            scores = {}
            for depth in DEPTHS:
                forest = fit_forest(X[train], y_kept[train], depth, args.jobs)
                scores[depth] = macro_auc(y_kept[val], positive_probability(forest, X[val]))
            best = max(scores, key=scores.get)
            forest_preds = [
                positive_probability(fit_forest(X[train], y_kept[train], best, args.jobs, seed), X[test])
                for seed in range(args.seeds)
            ]
            y_test, ids_test = y_kept[test], ids_kept[test]
            np.save(OUT / f"{task}_{FEATURE_SETS[name]}_rf_pred_test.npy", np.stack(forest_preds))

            resamples = bootstrap_indices(y_test, 1000, seed=2026)
            rf_boots = np.mean([bootstrap_macro_auc(y_test, p, resamples) for p in forest_preds], axis=0)
            rf_points = [macro_auc(y_test, p) for p in forest_preds]
            rf_auc = float(np.mean(rf_points))
            row = {"task": task, "features": name, "n_test": len(y_test), "best_depth": best,
                   "val_auc_by_depth": {str(k): round(v, 4) for k, v in scores.items()},
                   "rf_auc": round(rf_auc, 4), "rf_sd": round(float(np.std(rf_points, ddof=1)), 4),
                   "rf_ci95": [round(v, 4) for v in interval(rf_boots, 0.95)]}
            for model in ("xresnet1d101", "inception1d"):
                preds = cnn_predictions(task, model, ids_test)
                points = [macro_auc(y_test, p) for p in preds]
                boots = np.mean([bootstrap_macro_auc(y_test, p, resamples) for p in preds], axis=0)
                low, high = interval(boots - rf_boots, 0.95)
                row[model] = {"auc": round(float(np.mean(points)), 4),
                              "minus_rf": round(float(np.mean(points) - rf_auc), 4),
                              "minus_rf_ci95": [round(low, 4), round(high, 4)]}
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "val_auc_by_depth"}), flush=True)

    lines = [
        "| Task | Features | Test records | Depth (fold 9) | Forest, mean of seeds | xresnet1d101 | Difference | 95% CI of difference | inception1d |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        x, i = r["xresnet1d101"], r["inception1d"]
        lines.append(f"| {r['task']} | {r['features']} | {r['n_test']} | {r['best_depth']} | {r['rf_auc']:.3f} "
                     f"| {x['auc']:.3f} | {x['minus_rf']:+.3f} | {x['minus_rf_ci95'][0]:+.3f} to {x['minus_rf_ci95'][1]:+.3f} "
                     f"| {i['auc']:.3f} |")
    (ROOT / "reports/full_data_comparison.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/full_data_comparison.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
