"""PTB-XL metadata, the six benchmark tasks, and standardised train/val/test tensors.

Label handling follows `compute_label_aggregations` and `select_data` of the
official code: a task keeps only records with at least one label in that task.
"""
import ast
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("all", "diagnostic", "subdiagnostic", "superdiagnostic", "form", "rhythm")
TRAIN_FOLDS = range(1, 9)
VAL_FOLD = 9
TEST_FOLD = 10
LEAD_SETS = {"12": None, "limb": list(range(6)), "I": [0]}  # on disk: I II III aVR aVL aVF V1-V6


def load_metadata(data_dir):
    """Return the record table (one row per ECG, in raw-array order) and the statement table."""
    data_dir = Path(data_dir)
    records = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    records["scp_codes"] = records["scp_codes"].apply(ast.literal_eval)
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    return records, statements


def record_labels(records, statements, task):
    """List of label sets per record for one benchmark task."""
    if task == "all":
        return [set(codes) for codes in records["scp_codes"]]
    if task == "form":
        keep = set(statements.index[statements["form"] == 1.0])
        return [set(codes) & keep for codes in records["scp_codes"]]
    if task == "rhythm":
        keep = set(statements.index[statements["rhythm"] == 1.0])
        return [set(codes) & keep for codes in records["scp_codes"]]

    diagnostic = statements[statements["diagnostic"] == 1.0]
    if task == "diagnostic":
        keep = set(diagnostic.index)
        return [set(codes) & keep for codes in records["scp_codes"]]
    column = {"subdiagnostic": "diagnostic_subclass", "superdiagnostic": "diagnostic_class"}[task]
    mapping = diagnostic[column].dropna().to_dict()
    return [{mapping[c] for c in codes if c in mapping} for codes in records["scp_codes"]]


def task_targets(records, statements, task):
    """Keep-mask over all records, multi-hot targets for the kept records, sorted class names."""
    label_sets = record_labels(records, statements, task)
    keep = np.array([len(s) > 0 for s in label_sets])
    classes = sorted(set().union(*label_sets))
    index = {c: i for i, c in enumerate(classes)}
    kept = [s for s in label_sets if s]
    y = np.zeros((len(kept), len(classes)), dtype=np.float32)
    for row, labels in enumerate(kept):
        y[row, [index[c] for c in labels]] = 1.0
    return keep, y, classes


@dataclass
class TaskData:
    """Arrays are (records, leads, samples) for X and (records, labels) for y."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    ids_train: np.ndarray
    ids_val: np.ndarray
    ids_test: np.ndarray
    classes: list
    mean: float
    std: float


def patient_subset(records, fraction, repeat):
    """The first `fraction` of the training patients, in an order fixed by `repeat`.

    The order does not depend on the fraction, so the subsets of one repeat are nested.
    """
    train = records[records["strat_fold"].isin(list(TRAIN_FOLDS))]
    order = np.random.default_rng(2026 + repeat).permutation(np.sort(train["patient_id"].unique()))
    return order[:math.ceil(fraction * len(order))]


def load_task(data_dir, signals_path, task, fraction=1.0, repeat=0, leads="12"):
    """Load one task and standardise with a single mean and std fitted on its training records.

    `fraction` and `repeat` select a patient subset of the training folds, and `leads` a key of LEAD_SETS.
    """
    records, statements = load_metadata(data_dir)
    keep, y, classes = task_targets(records, statements, task)
    signals = np.load(signals_path, mmap_mode="r")
    if len(signals) != len(records):
        raise ValueError(f"{len(signals)} signals for {len(records)} records")

    kept = records[keep]
    folds = kept["strat_fold"].to_numpy()
    ids = kept.index.to_numpy()
    rows = np.flatnonzero(keep)
    train = np.isin(folds, list(TRAIN_FOLDS))
    if fraction < 1.0:
        train &= np.isin(kept["patient_id"].to_numpy(), patient_subset(records, fraction, repeat))
    val = folds == VAL_FOLD
    test = folds == TEST_FOLD

    def read(mask):
        X = np.asarray(signals[rows[mask]])
        return X if LEAD_SETS[leads] is None else X[:, :, LEAD_SETS[leads]]

    X_train = read(train)
    mean = float(X_train.mean(dtype=np.float64))
    std = float(X_train.std(dtype=np.float64))

    def prepare(X):
        # (records, samples, leads) on disk; the networks take (records, leads, samples).
        return ((X - mean) / std).astype(np.float32).transpose(0, 2, 1)

    return TaskData(
        X_train=prepare(X_train), y_train=y[train],
        X_val=prepare(read(val)), y_val=y[val],
        X_test=prepare(read(test)), y_test=y[test],
        ids_train=ids[train], ids_val=ids[val], ids_test=ids[test],
        classes=classes, mean=mean, std=std,
    )
