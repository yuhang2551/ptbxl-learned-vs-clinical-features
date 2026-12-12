"""The CNNs on 500 Hz input, against the same CNNs on 100 Hz and against the best feature model.

The 500 Hz runs use the recipe and seeds of the reproduction; only the input changes. Every comparison scores
both sides on the same fold 10 records with the same 1,000 resamples as compare_feature_models.py. A difference
counts only if its paired 95% interval excludes zero. Fold 9 picks one CNN setting (model and sampling rate)
per task; fold 10 is read for the final numbers only. The all-statements model is also scored per statement
category.

Usage: compare_500hz.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import TASKS, load_metadata  # noqa: E402
from evaluate import cnn_runs, difference, feature_runs, mean_auc, mean_boots  # noqa: E402
from features import load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices  # noqa: E402
from summarize_curves import categories  # noqa: E402

CNNS = ("xresnet1d101", "inception1d")
RUNS = {100: ROOT / "runs/repro", 500: ROOT / "runs/hz500"}
WHOLE = ("all statements", "superdiagnostic classes", "all labels")  # categories that cover a whole task


def task_categories(task, classes, statements):
    if task in ("all", "superdiagnostic"):
        return categories(task, classes, statements)
    return {"all labels": np.ones(len(classes), dtype=bool)}


def finished(hz, task, cnn):
    """The three seed directories of one setting; all must be finished."""
    dirs = sorted((RUNS[hz] / task / cnn).glob("seed?"))
    if len(dirs) != 3 or not all((d / "metrics.json").exists() for d in dirs):
        raise RuntimeError(f"{task} {cnn} at {hz} Hz: not all three seeds are finished")
    return dirs


def metrics(dirs, key):
    return [json.loads((d / "metrics.json").read_text())[key] for d in dirs]


def outcome(d):
    """CNN, features or tie, from a CNN-minus-features difference."""
    low, high = d["ci95"]
    return "CNN" if low > 0 else "features" if high < 0 else "tie"


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    best = {r["task"]: r for r in json.loads((ROOT / "reports/feature_models.json").read_text())["best"]}
    rows, timing = [], {}
    for task in TASKS:
        feature = best[task]
        split = task_split(records, statements, tables[feature["features"]], task)
        y, ids = split.y[split.test], split.ids[split.test]
        resamples = bootstrap_indices(y, 1000, seed=2026)
        cell = ROOT / "runs/features" / task / feature["features"].replace(" ", "_") / feature["model"]
        f_preds = feature_runs(cell, ids)

        settings = {}
        for cnn in CNNS:
            for hz in RUNS:
                dirs = finished(hz, task, cnn)
                settings[cnn, hz] = {"fold9": float(np.mean(metrics(dirs, "macro_auc_val"))),
                                     "preds": cnn_runs(dirs, ids)}
                timing.setdefault(f"{cnn} at {hz} Hz", []).extend(metrics(dirs, "train_seconds"))
        chosen = max(settings, key=lambda k: settings[k]["fold9"])

        for category, mask in task_categories(task, split.classes, statements).items():

            def score(preds):
                masks = [mask] * len(preds)
                return mean_auc(y, preds, masks), mean_boots(y, preds, resamples, masks)

            f_auc, f_boots = score(f_preds)
            scored = {k: score(v["preds"]) for k, v in settings.items()}
            row = {"task": task, "category": category, "n_test": len(y), "n_labels": int(mask.sum()),
                   "features": {"set": feature["features"], "model": feature["model"], "auc": round(f_auc, 4)},
                   "chosen": {"model": chosen[0], "hz": chosen[1],
                              "fold9": {f"{m} {hz}": round(v["fold9"], 4) for (m, hz), v in settings.items()},
                              "auc": round(scored[chosen][0], 4),
                              "vs_features": difference(*scored[chosen], f_auc, f_boots)}}
            for cnn in CNNS:
                (a100, b100), (a500, b500) = scored[cnn, 100], scored[cnn, 500]
                row[cnn] = {"auc_100": round(a100, 4), "auc_500": round(a500, 4),
                            "500_minus_100": difference(a500, b500, a100, b100),
                            "100_vs_features": difference(a100, b100, f_auc, f_boots),
                            "500_vs_features": difference(a500, b500, f_auc, f_boots)}
            rows.append(row)
            print(json.dumps(row), flush=True)

    def diff(d):
        return f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"

    def name(r):
        return r["task"] if r["category"] in WHOLE else f"{r['task']}: {r['category']}"

    task_rows = [r for r in rows if r["category"] in WHOLE]
    lines = ["# CNNs on 500 Hz input", "",
             "Same recipe and seeds as the reproduction; only the input changes (2.5-s windows of 1,250 samples).",
             "All numbers are fold 10 macro-AUC, mean of 3 seeds, on the records of compare_feature_models.py.",
             "Intervals are paired 95% bootstrap intervals (1,000 resamples).", "",
             "## 500 Hz against 100 Hz", "",
             "A difference above zero favours 500 Hz.", "",
             "| Task | xresnet1d101 100 Hz | 500 Hz | Difference (95% CI) | inception1d 100 Hz | 500 Hz | Difference (95% CI) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        x, i = r["xresnet1d101"], r["inception1d"]
        lines.append(f"| {name(r)} | {x['auc_100']:.3f} | {x['auc_500']:.3f} | {diff(x['500_minus_100'])} "
                     f"| {i['auc_100']:.3f} | {i['auc_500']:.3f} | {diff(i['500_minus_100'])} |")
    lines += ["", "## Against the best feature model", "",
              "The feature model is XGBoost on all three sets, the best on fold 9 for every task. "
              "A difference above zero favours the CNN. The last column uses the CNN setting with the best fold 9 score.", "",
              "| Task | Features | xresnet1d101 500 Hz | inception1d 500 Hz | CNN picked on fold 9 | Picked CNN minus features |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        c = r["chosen"]
        lines.append(f"| {name(r)} | {r['features']['auc']:.3f} | {diff(r['xresnet1d101']['500_vs_features'])} "
                     f"| {diff(r['inception1d']['500_vs_features'])} | {c['model']}, {c['hz']} Hz ({c['auc']:.3f}) "
                     f"| {diff(c['vs_features'])} |")

    counts = {}
    for label, get in (("xresnet1d101, 100 Hz", lambda r: r["xresnet1d101"]["100_vs_features"]),
                       ("xresnet1d101, 500 Hz", lambda r: r["xresnet1d101"]["500_vs_features"]),
                       ("inception1d, 100 Hz", lambda r: r["inception1d"]["100_vs_features"]),
                       ("inception1d, 500 Hz", lambda r: r["inception1d"]["500_vs_features"]),
                       ("picked on fold 9", lambda r: r["chosen"]["vs_features"])):
        found = [outcome(get(r)) for r in task_rows]
        counts[label] = {k: found.count(k) for k in ("features", "tie", "CNN")}
    lines += ["", "## Outcomes over the six tasks", "",
              "| CNN | Features win | Tie | CNN wins |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {v['features']} | {v['tie']} | {v['CNN']} |" for k, v in counts.items()]

    lines += ["", "## Fold 9 scores used for the pick", "",
              "| Task | " + " | ".join(task_rows[0]["chosen"]["fold9"]) + " |",
              "| --- |" + " --- |" * len(task_rows[0]["chosen"]["fold9"])]
    for r in task_rows:
        lines.append(f"| {r['task']} | " + " | ".join(f"{v:.4f}" for v in r["chosen"]["fold9"].values()) + " |")

    minutes = {k: round(float(np.mean(v)) / 60, 1) for k, v in timing.items()}
    lines += ["", "## Training time", "", "Mean minutes per run, training only, as recorded in metrics.json:", ""]
    lines += [f"- {k}: {v}" for k, v in minutes.items()]

    (ROOT / "reports/hz500.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/hz500.json").write_text(json.dumps({"rows": rows, "outcomes": counts, "minutes": minutes}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
