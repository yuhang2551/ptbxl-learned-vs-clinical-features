"""Run the released PTB-XL+ Random Forest benchmark for one feature set and one label class.

This calls the release's own get_split, get_model and evaluate_model, in the order of its
run_feature_benchmark.py. The differences are operational: a fixed seed, all cores (which does
not change the forest), and no saving of the very large model pickle.

As in the release, the value named val_auc is computed on fold 10 and test_auc on fold 9.
They are stored here under their real folds.

Usage: run_released_rf.py RELEASE_CODE_DIR WORK_DIR DATASET LABEL_CLASS SEED OUT_JSON [MAX_DEPTH]

MAX_DEPTH is the release's --rf_max_depth option; its default leaves the trees unlimited.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    code_dir, work, dataset, label_class, seed, out = sys.argv[1:7]
    max_depth = int(sys.argv[7]) if len(sys.argv) > 7 else None
    out = Path(out).resolve()
    if out.exists():
        print(f"skip finished {out}")
        return
    sys.path.insert(0, code_dir)
    os.chdir(work)
    from feature_utils.methods import evaluate_model, get_model
    from feature_utils.utils import get_split

    X_train, X_valid, X_test, y_train, y_valid, y_test, features = get_split(dataset, label_class, None)
    np.random.seed(int(seed))
    model = get_model("rf", None, max_depth)
    model.n_jobs = int(os.environ.get("RF_JOBS", "6"))
    started = time.time()
    model.fit(X_train, y_train.astype("int"))
    fold10 = evaluate_model(model, X_test, y_test, label_class, "rf", dataset, save=False)
    fold9 = evaluate_model(model, X_valid, y_valid, label_class, "rf", dataset, save=False)
    result = {
        "dataset": dataset, "label_class": label_class, "seed": int(seed), "max_depth": max_depth,
        "macro_auc_fold10": float(fold10), "macro_auc_fold9": float(fold9),
        "n_train": len(X_train), "n_fold9": len(X_valid), "n_fold10": len(X_test),
        "n_features_including_ecg_id": X_train.shape[1], "n_labels": y_train.shape[1],
        "fit_seconds": round(time.time() - started, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(out)
    print(result, flush=True)


if __name__ == "__main__":
    main()
