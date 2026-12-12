"""Learning curves: xresnet1d101 against the feature models on identical fold 10 records.

Each size and repeat is scored on the labels with a positive in that subset. The all-statements model is also
scored per statement category, and the superdiagnostic model on its five classes. A size counts as a CNN win
only if the paired 95% interval of CNN minus XGBoost lies above zero. "Features, best on fold 9" picks XGBoost
or logistic regression per size and repeat with fold 9, and is a check on the proposal's XGBoost comparison.

Usage: summarize_curves.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import load_metadata  # noqa: E402
from evaluate import align, cnn_runs, cell_meta, difference, feature_runs, mean_auc, mean_boots  # noqa: E402
from features import load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices  # noqa: E402
from run_curves import FRACTIONS, REPEATS, TASKS, run_dir  # noqa: E402

RESULTS = ROOT / "runs/curves_features"
FEATURES = ROOT / "runs/features"


def categories(task, classes, statements):
    """Label masks to score. Statements can be diagnostic and form at once, as in the SCP table."""
    if task == "superdiagnostic":
        return {"superdiagnostic classes": np.ones(len(classes), dtype=bool)}
    table = statements.reindex(classes)
    return {"all statements": np.ones(len(classes), dtype=bool),
            "diagnostic statements": (table["diagnostic"] == 1).to_numpy(),
            "form statements": (table["form"] == 1).to_numpy(),
            "rhythm statements": (table["rhythm"] == 1).to_numpy()}


def size_predictions(task, fraction, feature_set, ids, lengths, n_labels):
    """CNN, XGBoost and logistic regression predictions per repeat, with each repeat's label mask."""
    length = lengths[f"{task}/{fraction}"]["length"]
    cnn = cnn_runs([run_dir(task, fraction, length, r) for r in REPEATS], ids)
    if fraction == 1.0:
        cell = FEATURES / task / feature_set.replace(" ", "_")
        xgb, lr = feature_runs(cell / "xgb", ids), feature_runs(cell / "lr", ids)
        lr = lr * len(REPEATS)  # no seed: the same model at each repeat
        meta_x, meta_l = cell_meta(cell / "xgb"), cell_meta(cell / "lr")
        val = [{"xgb": v, "lr": meta_l["val_auc"][0]} for v in meta_x["val_auc"]]
        present = [np.ones(n_labels, dtype=bool)] * len(REPEATS)
        n_train = [meta_x["n_train"]] * len(REPEATS)
        return cnn, xgb, lr, present, val, n_train
    xgb, lr, present, val, n_train = [], [], [], [], []
    for repeat in REPEATS:
        out = RESULTS / task / f"f{fraction}" / f"r{repeat}"
        saved = np.load(out / "preds.npz")
        meta = json.loads((out / "meta.json").read_text())
        mask = saved["present"]

        def expand(column_pred):
            full = np.zeros((len(column_pred), n_labels), dtype=np.float32)
            full[:, mask] = column_pred
            return align(full, saved["ids_test"], ids)

        xgb.append(expand(saved["xgb_test"]))
        lr.append(expand(saved["lr_test"]))
        present.append(mask)
        val.append({"xgb": meta["xgb"]["val_auc"], "lr": meta["lr"]["val_auc"]})
        n_train.append(meta["n_train"])
    return cnn, xgb, lr, present, val, n_train


def summarise(y, cnn, xgb, lr, present, val, mask, resamples):
    labels = [p & mask for p in present]
    # Labels without a positive in this subset are not scored, so a category may lose some at small sizes.
    best = [x if v["xgb"] >= v["lr"] else l for x, l, v in zip(xgb, lr, val)]
    points = {name: mean_auc(y, preds, labels) for name, preds in
              (("cnn", cnn), ("xgb", xgb), ("lr", lr), ("best", best))}
    boots = {name: mean_boots(y, preds, resamples, labels) for name, preds in
             (("cnn", cnn), ("xgb", xgb), ("lr", lr), ("best", best))}
    per_repeat = [mean_auc(y, [p], [m]) for p, m in zip(cnn, labels)]
    per_repeat_x = [mean_auc(y, [p], [m]) for p, m in zip(xgb, labels)]
    return {"n_labels": [int(m.sum()) for m in labels],
            **{k: round(v, 4) for k, v in points.items()},
            "cnn_sd": round(float(np.std(per_repeat, ddof=1)), 4),
            "xgb_sd": round(float(np.std(per_repeat_x, ddof=1)), 4),
            "cnn_minus_xgb": difference(points["cnn"], boots["cnn"], points["xgb"], boots["xgb"]),
            "cnn_minus_lr": difference(points["cnn"], boots["cnn"], points["lr"], boots["lr"]),
            "cnn_minus_best": difference(points["cnn"], boots["cnn"], points["best"], boots["best"])}


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    chosen = json.loads((RESULTS / "feature_sets.json").read_text())
    lengths = json.loads((ROOT / "runs/curves/lengths.json").read_text())
    results = []
    for task in TASKS:
        feature_set = chosen[task]["features"]
        split = task_split(records, statements, tables[feature_set], task)
        y, ids = split.y[split.test], split.ids[split.test]
        resamples = bootstrap_indices(y, 1000, seed=2026)
        for fraction in FRACTIONS:
            cnn, xgb, lr, present, val, n_train = size_predictions(task, fraction, feature_set, ids, lengths, y.shape[1])
            for category, mask in categories(task, split.classes, statements).items():
                row = {"task": task, "category": category, "fraction": fraction, "features": feature_set,
                       "n_train": n_train, "length": lengths[f"{task}/{fraction}"]["length"],
                       **summarise(y, cnn, xgb, lr, present, val, mask, resamples)}
                results.append(row)
                print(json.dumps(row), flush=True)

    def status(ci):
        return "CNN" if ci[0] > 0 else "features" if ci[1] < 0 else "tie"

    lines = ["# Learning curves", "",
             "xresnet1d101 against feature models on identical fold 10 records. Each size is a mean over 3 repeats of "
             "nested patient subsets, scored on the labels with a positive in that subset. The difference is CNN minus "
             "XGBoost, with a paired 95% interval over the fold 10 records; it does not include the spread between repeats, "
             "which the SD columns show.", ""]
    for key in sorted({(r["task"], r["category"]) for r in results}, key=lambda k: (k[0] != "superdiagnostic", k[1])):
        rows = [r for r in results if (r["task"], r["category"]) == key]
        lines += [f"## {key[1]} ({key[0]} model, {rows[0]['features']} features)", "",
                  "| Patients | Records | Labels | Updates | CNN (SD) | XGBoost (SD) | Logistic | CNN - XGBoost (95% CI) | Winner | CNN - best on fold 9 (95% CI) | Winner |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            x, b = r["cnn_minus_xgb"], r["cnn_minus_best"]
            lines.append(f"| {r['fraction']:.0%} | {int(np.mean(r['n_train']))} | {int(np.mean(r['n_labels']))} | {r['length']} "
                         f"| {r['cnn']:.3f} ({r['cnn_sd']:.3f}) | {r['xgb']:.3f} ({r['xgb_sd']:.3f}) | {r['lr']:.3f} "
                         f"| {x['diff']:+.3f} ({x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f}) | {status(x['ci95'])} "
                         f"| {b['diff']:+.3f} ({b['ci95'][0]:+.3f} to {b['ci95'][1]:+.3f}) | {status(b['ci95'])} |")
        wins = [r["fraction"] for r in rows if r["cnn_minus_xgb"]["ci95"][0] > 0]
        lines += ["", f"Smallest size with a CNN win over XGBoost: {f'{min(wins):.0%}' if wins else 'none'}.", ""]
    (ROOT / "reports/learning_curves.md").write_text("\n".join(lines))
    (ROOT / "reports/learning_curves.json").write_text(json.dumps(results, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
