"""Macro-AUC and bootstrap resampling.

The bootstrap follows the official code: draw records with replacement, and
redraw any resample in which a label has no positive record.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(y_true, y_score):
    return float(roc_auc_score(y_true, y_score, average="macro"))


def per_label_auc(y_true, y_score):
    return np.array([roc_auc_score(y_true[:, j], y_score[:, j]) for j in range(y_true.shape[1])])


def bootstrap_indices(y_true, n_resamples, seed):
    """Resampled record indices, shape (n_resamples, records)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accepted = []
    while len(accepted) < n_resamples:
        idx = rng.integers(0, n, n)
        if y_true[idx].sum(axis=0).min() > 0:
            accepted.append(idx)
    return np.stack(accepted)


def _resample_counts(indices, n):
    """How often each record appears in each resample."""
    counts = np.zeros((len(indices), n), dtype=np.int32)
    for row, idx in enumerate(indices):
        counts[row] = np.bincount(idx, minlength=n)
    return counts


def _weighted_auc(score, positive, counts):
    """AUC of one label under each row of `counts`, using the Mann-Whitney statistic."""
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    is_pos = positive[order]
    weights = counts[:, order]
    groups = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    pos = np.add.reduceat(weights * is_pos, groups, axis=1).astype(np.float64)
    neg = np.add.reduceat(weights * ~is_pos, groups, axis=1).astype(np.float64)
    neg_below = np.cumsum(neg, axis=1) - neg
    wins = (pos * (neg_below + 0.5 * neg)).sum(axis=1)
    return wins / (pos.sum(axis=1) * neg.sum(axis=1))


def bootstrap_macro_auc(y_true, y_score, indices):
    """Macro-AUC of each resample. Vectorised, so 1,000 resamples take seconds."""
    counts = _resample_counts(indices, len(y_true))
    aucs = [
        _weighted_auc(y_score[:, j], y_true[:, j].astype(bool), counts)
        for j in range(y_true.shape[1])
    ]
    return np.mean(aucs, axis=0)


def interval(values, level):
    """Percentile interval of bootstrap values; `level` 0.95 gives 2.5% and 97.5%."""
    tail = (1 - level) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))
