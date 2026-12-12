"""XGBoost and logistic regression on each PTB-XL+ feature set and on all three, at full training size.

Records and folds follow compare_full_data.py, and all settings are chosen on fold 9. XGBoost is refitted
with three seeds at the depth chosen with seed 0, as the CNN value is a mean over three seeds. Logistic
regression has no seed. Predictions go to runs/features/<task>/<feature set>/<model>/, and finished cells
are skipped, so this can be restarted.

Usage: feature_models.py [--models xgb lr] [--tasks all form] [--sets Uni-G] [--device cuda] [--jobs 6]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, load_metadata  # noqa: E402
from features import UNION, fit_lr, fit_xgb, fit_xgb_once, load_tables, median_impute, task_split  # noqa: E402

OUT = ROOT / "runs/features"
XGB_SEEDS = (0, 1, 2)


def cell_dir(task, feature_set, model):
    return OUT / task / feature_set.replace(" ", "_") / model


def save(out, pred_val, pred_test, split, params, val_auc, seconds):
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "pred_val.npy", pred_val)
    np.save(tmp / "pred_test.npy", pred_test)
    np.save(tmp / "ids_val.npy", split.ids[split.val])
    np.save(tmp / "ids_test.npy", split.ids[split.test])
    (tmp / "meta.json").write_text(json.dumps(
        {"params": params, "val_auc": val_auc, "classes": split.classes, "n_train": int(split.train.sum()),
         "n_features": split.X.shape[1], "seconds": round(seconds, 1)}, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)


def run_cell(split, model, jobs, device):
    arrays = split.X[split.train], split.y[split.train], split.X[split.val], split.y[split.val], split.X[split.test]
    if model == "lr":
        fit = fit_lr(*arrays, jobs=jobs)
        return fit.pred_val[None], fit.pred_test[None], [fit.params], [fit.val_auc]
    if model == "xgb_median":
        X_train, X_val, X_test = median_impute(arrays[0], arrays[2], arrays[4])
        arrays = X_train, arrays[1], X_val, arrays[3], X_test
    fits = [fit_xgb(*arrays, seed=XGB_SEEDS[0], device=device)]
    fits += [fit_xgb_once(*arrays, fits[0].params["depth"], seed, device) for seed in XGB_SEEDS[1:]]
    return (np.stack([f.pred_val for f in fits]), np.stack([f.pred_test for f in fits]),
            [f.params for f in fits], [f.val_auc for f in fits])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["xgb", "lr"])
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--sets", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    for task in args.tasks:
        for name in args.sets or tables:
            for model in args.models:
                out = cell_dir(task, name, model)
                if (out / "meta.json").exists():
                    continue
                split = task_split(records, statements, tables[name], task)
                started = time.time()
                pred_val, pred_test, params, val_auc = run_cell(split, model, args.jobs, args.device)
                save(out, pred_val, pred_test, split, params, val_auc, time.time() - started)
                print(task, name, model, "fold 9", [round(v, 4) for v in val_auc], params[0],
                      f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
