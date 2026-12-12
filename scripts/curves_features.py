"""Feature models on the nested patient subsets of the CNN learning curves.

The feature set is the one with the best fold 9 XGBoost score at full size, per task. XGBoost is the model
the proposal names; logistic regression runs alongside, because a simple model may hold up better on few
records. Both tune their settings on fold 9 at every size. Results go to runs/curves_features/, and finished
cells are skipped, so this can be restarted.

Usage: curves_features.py [--device cuda] [--jobs 6]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import load_metadata, patient_subset  # noqa: E402
from evaluate import cell_meta  # noqa: E402
from features import fit_lr, fit_xgb, load_tables, task_split  # noqa: E402
from run_curves import FRACTIONS, REPEATS, TASKS  # noqa: E402

OUT = ROOT / "runs/curves_features"


def best_feature_set(task, tables):
    """The feature set with the best fold 9 XGBoost score at full size, as a mean over seeds."""
    scores = {name: float(np.mean(cell_meta(ROOT / "runs/features" / task / name.replace(" ", "_") / "xgb")["val_auc"]))
              for name in tables}
    return max(scores, key=scores.get), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for task in TASKS:
        name, scores = best_feature_set(task, tables)
        chosen[task] = {"features": name, "fold9": scores}
        split = task_split(records, statements, tables[name], task)
        for fraction in FRACTIONS[:-1]:
            for repeat in REPEATS:
                out = OUT / task / f"f{fraction}" / f"r{repeat}"
                if (out / "meta.json").exists():
                    continue
                train = split.train & np.isin(split.patients, patient_subset(records, fraction, repeat))
                arrays = split.X[train], split.y[train], split.X[split.val], split.y[split.val], split.X[split.test]
                xgb_fit = fit_xgb(*arrays, seed=repeat, device=args.device)
                lr_fit = fit_lr(*arrays, jobs=args.jobs)
                out.mkdir(parents=True, exist_ok=True)
                np.savez(out / "preds.npz", ids_test=split.ids[split.test], present=xgb_fit.present,
                         xgb_test=xgb_fit.pred_test, lr_test=lr_fit.pred_test)
                meta = {"features": name, "n_train": int(train.sum()), "labels_in_train": int(xgb_fit.present.sum()),
                        "xgb": {**xgb_fit.params, "val_auc": xgb_fit.val_auc},
                        "lr": {**lr_fit.params, "val_auc": lr_fit.val_auc}}
                (out / "meta.json").write_text(json.dumps(meta, indent=1))
                print(task, fraction, repeat, name, meta["n_train"], meta["labels_in_train"],
                      "xgb", round(xgb_fit.val_auc, 4), xgb_fit.params,
                      "lr", round(lr_fit.val_auc, 4), lr_fit.params, flush=True)
    (OUT / "feature_sets.json").write_text(json.dumps(chosen, indent=1))
    print("feature curves finished", flush=True)


if __name__ == "__main__":
    main()
