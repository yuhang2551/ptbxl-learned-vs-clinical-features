"""Comparison helpers: align predictions to given records, average over seeds, paired bootstrap."""
import json
from pathlib import Path

import numpy as np

from metrics import bootstrap_macro_auc, interval, macro_auc


def align(pred, pred_ids, ids):
    """Rows of `pred` reordered to `ids`."""
    position = {int(i): n for n, i in enumerate(pred_ids)}
    return pred[[position[int(i)] for i in ids]]


def cnn_runs(dirs, ids):
    """Fold 10 predictions of each run directory, reordered to `ids`."""
    return [align(np.load(Path(d) / "pred_test.npy"), np.load(Path(d) / "ids_test.npy"), ids) for d in dirs]


def feature_runs(cell, ids):
    """Fold 10 predictions per seed of one cell of runs/features, reordered to `ids`."""
    run_ids = np.load(Path(cell) / "ids_test.npy")
    return [align(p, run_ids, ids) for p in np.load(Path(cell) / "pred_test.npy")]


def cell_meta(cell):
    return json.loads((Path(cell) / "meta.json").read_text())


def mean_auc(y, preds, labels=None):
    """Macro-AUC averaged over seeds or repeats. `labels` restricts the columns; it may differ per prediction."""
    if labels is None:
        labels = [np.ones(y.shape[1], dtype=bool)] * len(preds)
    return float(np.mean([macro_auc(y[:, m], p[:, m]) for p, m in zip(preds, labels)]))


def mean_boots(y, preds, resamples, labels=None):
    """Macro-AUC of each resample, averaged over seeds or repeats."""
    if labels is None:
        labels = [np.ones(y.shape[1], dtype=bool)] * len(preds)
    return np.mean([bootstrap_macro_auc(y[:, m], p[:, m], resamples) for p, m in zip(preds, labels)], axis=0)


def difference(point_a, boots_a, point_b, boots_b):
    """a - b with its paired 95% interval. Both bootstraps must use the same resamples."""
    low, high = interval(boots_a - boots_b, 0.95)
    return {"diff": round(point_a - point_b, 4), "ci95": [round(low, 4), round(high, 4)]}
