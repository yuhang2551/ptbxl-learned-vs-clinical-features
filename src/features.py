"""PTB-XL+ feature tables and the two feature models, XGBoost and logistic regression.

Every setting is chosen on fold 9 by macro-AUC over the labels present in the training records. XGBoost
keeps missing values as they are, because its splits handle them natively; a missing P wave is itself a
signal. Logistic regression gets training-set clipping and medians, a missing-value column for each
feature that has gaps, and standardisation.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, task_targets
from metrics import macro_auc

FEATURE_SETS = {"Uni-G": "unig", "12SL": "12sl", "ECGDeli": "ecgdeli"}
UNION = "All three"
XGB_DEPTHS = (2, 3, 5)
XGB_ROUNDS = (10, 25, 50, 100, 150, 200)
XGB_THREADS = {"cuda": 2, "cpu": 6}  # explicit, because the container shows far more cores than its quota
LR_CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def load_tables(feature_dir):
    """One table per feature set plus their union, indexed by ecg_id. Only records with all three join."""
    tables = {name: pd.read_csv(Path(feature_dir) / f"{stem}_features.csv").set_index("ecg_id")
              for name, stem in FEATURE_SETS.items()}
    tables[UNION] = pd.concat([t.add_prefix(f"{name}:") for name, t in tables.items()], axis=1, join="inner")
    return tables


@dataclass
class Split:
    """Records of one task that have features. The masks select training folds, fold 9 and fold 10."""
    X: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    patients: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    classes: list


def task_split(records, statements, table, task):
    """As in the 2021 benchmark, a task keeps the records with at least one of its labels."""
    keep, y, classes = task_targets(records, statements, task)
    ids = records.index[keep].to_numpy()
    has_features = np.isin(ids, table.index)
    ids, y = ids[has_features], y[has_features]
    kept = records.loc[ids]
    folds = kept["strat_fold"].to_numpy()
    return Split(table.reindex(ids).to_numpy(dtype=np.float32), y, ids, kept["patient_id"].to_numpy(),
                 np.isin(folds, list(TRAIN_FOLDS)), folds == VAL_FOLD, folds == TEST_FOLD, classes)


@dataclass
class Fit:
    """Predictions and the settings that produced them, chosen on fold 9."""
    pred_val: np.ndarray
    pred_test: np.ndarray
    present: np.ndarray  # labels with a positive in the training records; the columns of the predictions
    params: dict
    val_auc: float


def present_labels(y_train):
    return y_train.sum(axis=0) > 0


def fit_xgb_once(X_train, y_train, X_val, y_val, X_test, depth, seed, device):
    """One boosted model per label at one depth, with its number of rounds chosen on fold 9."""
    present = present_labels(y_train)
    threads = XGB_THREADS[device]
    params = {"objective": "binary:logistic", "tree_method": "hist", "device": device, "eta": 0.1,
              "max_depth": depth, "subsample": 0.8, "colsample_bytree": 0.3, "seed": seed, "nthread": threads}
    dtrain = xgb.DMatrix(X_train, label=y_train[:, present], nthread=threads)
    dval = xgb.DMatrix(X_val, nthread=threads)
    booster = xgb.train(params, dtrain, num_boost_round=max(XGB_ROUNDS))
    val = {r: booster.predict(dval, iteration_range=(0, r)) for r in XGB_ROUNDS}
    scores = {r: macro_auc(y_val[:, present], p) for r, p in val.items()}
    rounds = max(scores, key=scores.get)
    pred_test = booster.predict(xgb.DMatrix(X_test, nthread=threads), iteration_range=(0, rounds))
    return Fit(val[rounds], pred_test, present, {"depth": depth, "rounds": rounds, "seed": seed}, scores[rounds])


def fit_xgb(X_train, y_train, X_val, y_val, X_test, seed=0, device="cuda"):
    """Depth and number of rounds chosen on fold 9."""
    fits = [fit_xgb_once(X_train, y_train, X_val, y_val, X_test, d, seed, device) for d in XGB_DEPTHS]
    return max(fits, key=lambda f: f.val_auc)


def median_impute(X_train, *others):
    """Gaps filled with training-fold medians; a column empty in training becomes 0."""
    medians = np.nan_to_num(np.nanmedian(X_train, axis=0))
    return [np.where(np.isnan(X), medians, X) for X in (X_train, *others)]


def lr_design(X_train, X_val, X_test):
    """Clip, impute, flag gaps and standardise, all fitted on the training records."""
    low, high = np.nanquantile(X_train, [0.001, 0.999], axis=0)
    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(np.clip(X_train, low, high))
    scaler = StandardScaler().fit(imputer.transform(np.clip(X_train, low, high)))
    return [scaler.transform(imputer.transform(np.clip(X, low, high))).astype(np.float32)
            for X in (X_train, X_val, X_test)]


def fit_lr_label(Z_train, y, Z_val, Z_test, C):
    model = LogisticRegression(C=C, max_iter=3000).fit(Z_train, y)
    return model.decision_function(Z_val), model.decision_function(Z_test)


def fit_lr(X_train, y_train, X_val, y_val, X_test, jobs=6):
    """One regularised logistic regression per label, with a common C chosen on fold 9."""
    present = present_labels(y_train)
    Z_train, Z_val, Z_test = lr_design(X_train, X_val, X_test)
    best = None
    for C in LR_CS:
        outputs = Parallel(n_jobs=jobs)(delayed(fit_lr_label)(Z_train, y_train[:, j].astype(int), Z_val, Z_test, C)
                                        for j in np.flatnonzero(present))
        pred_val, pred_test = (np.stack(p, axis=1) for p in zip(*outputs))
        score = macro_auc(y_val[:, present], pred_val)
        if best is None or score > best.val_auc:
            best = Fit(pred_val, pred_test, present, {"C": C}, score)
    return best
