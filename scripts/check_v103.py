"""Final models on PTB-XL v1.0.3 labels.

v1.0.3 removes 38 duplicate records (5 in fold 10) and changes the labels of 11 others (1 in fold 10). Folds and
classes stay the same. The models are not retrained: their fold 10 predictions are rescored on the records v1.0.3
keeps, with the labels of each version, so the two columns differ only through those labels.

Usage: check_v103.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, TEST_FOLD, load_metadata, task_targets  # noqa: E402
from evaluate import align, cnn_runs, feature_runs, mean_auc  # noqa: E402
from features import load_tables  # noqa: E402


def fold10_labels(version, task):
    records, statements = load_metadata(ROOT / f"data/ptbxl_{version}")
    keep, y, classes = task_targets(records, statements, task)
    test = records["strat_fold"].to_numpy()[keep] == TEST_FOLD
    return y[test], records.index[keep].to_numpy()[test], classes


def main():
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    best_rows = json.loads((ROOT / "reports/feature_models.json").read_text())["best"]
    rows = []
    for task in TASKS:
        y_old, ids_old, classes_old = fold10_labels("v1.0.1", task)
        y_new, ids_new, classes_new = fold10_labels("v1.0.3", task)
        assert classes_old == classes_new
        best = next(r for r in best_rows if r["task"] == task)
        ids = [i for i in ids_new if i in set(ids_old) and i in tables[best["features"]].index]
        y_1, y_3 = align(y_old, ids_old, ids), align(y_new, ids_new, ids)
        models = {cnn: cnn_runs(sorted((ROOT / "runs/repro" / task / cnn).glob("seed?")), ids)
                  for cnn in ("xresnet1d101", "inception1d")}
        cell = ROOT / "runs/features" / task / best["features"].replace(" ", "_") / best["model"]
        models[f"{best['model']} on {best['features']}"] = feature_runs(cell, ids)
        for name, preds in models.items():
            rows.append({"task": task, "model": name, "records": len(ids), "records_with_changed_labels": int((y_1 != y_3).any(axis=1).sum()),
                         "v1.0.1 labels": round(mean_auc(y_1, preds), 4), "v1.0.3 labels": round(mean_auc(y_3, preds), 4)})
            print(json.dumps(rows[-1]), flush=True)
    lines = ["# Fold 10 on v1.0.1 and v1.0.3 labels", "",
             "| Task | Model | Records | Changed | v1.0.1 labels | v1.0.3 labels |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['model']} | {r['records']} | {r['records_with_changed_labels']} "
                     f"| {r['v1.0.1 labels']:.4f} | {r['v1.0.3 labels']:.4f} |")
    (ROOT / "reports/check_v103.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/check_v103.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
