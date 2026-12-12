"""Combining window lengths: xresnet1d101 with 2.5-s windows (the reproduction) and with 5-s windows, averaged.

An average of two models gains from seed diversity alone, so the mixed pairs are compared with pairs of the same
size: two 2.5-s seeds, two 5-s seeds, and two XGBoost seeds on the feature side. A mixed pair averages a 2.5-s and a
5-s model, and every one of the nine combinations is used; same-window pairs are the three pairs of seeds.
Probabilities are averaged with equal weights, so nothing is chosen and fold 9 is not used. Each arm scores the mean
macro-AUC over its models or pairs, on the records with features and with the same 1,000 resamples as the other
comparisons; a difference counts only if its paired 95% interval excludes zero.

Usage: window_ensemble.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_500hz import WHOLE, outcome, task_categories  # noqa: E402
from data import TASKS, load_metadata  # noqa: E402
from evaluate import cnn_runs, feature_runs  # noqa: E402
from features import load_tables, task_split  # noqa: E402
from metrics import _resample_counts, bootstrap_indices, interval, per_label_auc  # noqa: E402
from per_label import label_boots  # noqa: E402
from summarize_curves import categories  # noqa: E402

WINDOWS = {"2.5 s": "repro", "5 s": "window5"}  # window: directory under runs/
MIX = "2.5 s + 5 s"
REFERENCE = {"2.5 s": "XGBoost", "5 s": "XGBoost", "2.5 s pair": "XGBoost pair", "5 s pair": "XGBoost pair",
             MIX: "XGBoost pair"}  # each CNN arm against the feature arm of the same size
CONTROLS = ["2.5 s pair", "5 s pair"]
SINUS = ["SR", "SARRH", "SBRAD"]


def finished(folder, task):
    """The three seed directories of one window length; all must be finished."""
    dirs = sorted((ROOT / "runs" / folder / task / "xresnet1d101").glob("seed?"))
    if len(dirs) != 3 or not all((d / "metrics.json").exists() for d in dirs):
        raise RuntimeError(f"{folder} on {task}: not all three seeds are finished")
    return dirs


def pairs(preds):
    return [(p + q) / 2 for p, q in itertools.combinations(preds, 2)]


def arms(task, ids, cell):
    """Fold 10 predictions per arm: single models, pairs of seeds and mixed pairs."""
    single = {w: cnn_runs(finished(folder, task), ids) for w, folder in WINDOWS.items()}
    xgb = feature_runs(cell, ids)
    return {"XGBoost": xgb, "XGBoost pair": pairs(xgb), **single, **{f"{w} pair": pairs(p) for w, p in single.items()},
            MIX: [(p + q) / 2 for p, q in itertools.product(single["2.5 s"], single["5 s"])]}


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    best = {r["task"]: r for r in json.loads((REPORTS / "feature_models.json").read_text())["best"]}
    rows, labels, summary = [], [], {}
    for task in TASKS:
        feature = best[task]
        split = task_split(records, statements, tables[feature["features"]], task)
        y, ids = split.y[split.test], split.ids[split.test]
        counts = _resample_counts(bootstrap_indices(y, 1000, seed=2026), len(y))
        cell = ROOT / "runs/features" / task / feature["features"].replace(" ", "_") / feature["model"]
        preds = arms(task, ids, cell)
        point = {k: np.mean([per_label_auc(y, p) for p in v], axis=0) for k, v in preds.items()}  # (labels,)
        boots = {k: label_boots(y, v, counts) for k, v in preds.items()}  # (labels, resamples)

        def difference(a, b, mask):
            """a - b on the labels in `mask` (a boolean mask or one index), with its paired 95% interval."""
            low, high = interval(np.atleast_2d(boots[a][mask]).mean(axis=0) - np.atleast_2d(boots[b][mask]).mean(axis=0), 0.95)
            return {"diff": round(float(np.mean(point[a][mask]) - np.mean(point[b][mask])), 4),
                    "ci95": [round(low, 4), round(high, 4)]}

        for category, mask in task_categories(task, split.classes, statements).items():
            rows.append({"task": task, "category": category, "n_test": len(y), "n_labels": int(mask.sum()),
                         "auc": {k: round(float(point[k][mask].mean()), 4) for k in preds},
                         "mix_minus": {c: difference(MIX, c, mask) for c in CONTROLS},
                         "pair_minus_single": {w: difference(f"{w} pair", w, mask) for w in WINDOWS},
                         "minus_features": {k: difference(k, f, mask) for k, f in REFERENCE.items()}})
            print(json.dumps({k: rows[-1][k] for k in ("task", "category", "auc")}), flush=True)

        if task == "all":  # per label on all statements
            groups = {k.replace(" statements", ""): v for k, v in categories(task, split.classes, statements).items()
                      if k != "all statements"}
            for j, c in enumerate(split.classes):
                labels.append({"label": c, "description": str(statements.loc[c, "description"]),
                               "categories": [g for g, m in groups.items() if m[j]], "positives": int(y[:, j].sum()),
                               "auc": {k: round(float(point[k][j]), 4) for k in preds},
                               "minus_features": {k: difference(k, f, j) for k, f in REFERENCE.items()},
                               "mix_minus": {k: difference(MIX, k, j) for k in CONTROLS}})
            masks = {"all": np.ones(len(labels), dtype=bool), **groups}
            tally = {k: {g: {o: sum(1 for j, r in enumerate(labels) if m[j] and outcome(r["minus_features"][k]) == o)
                             for o in ("features", "tie", "CNN")} for g, m in masks.items()} for k in REFERENCE}
            mixed = {c: {g: {o: sum(1 for j, r in enumerate(labels) if m[j] and outcome(r["mix_minus"][c]) == o)
                             for o in ("CNN", "tie", "features")} for g, m in masks.items()} for c in CONTROLS}
            summary = {"minus_features": tally, "mix_minus": mixed}

    def diff(d):
        return f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"

    def name(r):
        return r["task"] if r["category"] in WHOLE else f"{r['task']}: {r['category']}"

    task_rows = [r for r in rows if r["category"] in WHOLE]
    columns = ["XGBoost", "XGBoost pair", "2.5 s", "5 s", "2.5 s pair", "5 s pair", MIX]
    cnn_arms = list(REFERENCE)
    lines = ["# Combining window lengths", "",
             "xresnet1d101 at 100 Hz with 2.5-s windows (the reproduction) and with 5-s windows. A pair averages the",
             "probabilities of two models with equal weights: two seeds with the same window, or a 2.5-s and a 5-s model",
             f"({MIX}, all nine combinations). Each arm is the mean macro-AUC over its models or pairs on fold 10, on the",
             "records with features; intervals are paired 95% bootstrap intervals (1,000 resamples). Single networks",
             "are compared with single XGBoost models on all three feature sets, pairs with pairs of XGBoost seeds.",
             "Nothing is tuned, so fold 9 is not used.", "",
             "## Macro-AUC", "",
             "| Task | " + " | ".join(columns) + " |", "| --- |" + " --- |" * len(columns)]
    lines += [f"| {name(r)} | " + " | ".join(f"{r['auc'][c]:.3f}" for c in columns) + " |" for r in rows]
    lines += ["", "## The mixed pair against pairs of the same size", "",
              "A difference above zero favours the first arm. The last two columns show what a second seed adds.", "",
              f"| Task | {MIX} minus 2.5 s pair | {MIX} minus 5 s pair | 2.5 s pair minus 2.5 s | 5 s pair minus 5 s |",
              "| --- | --- | --- | --- | --- |"]
    lines += [f"| {name(r)} | {diff(r['mix_minus']['2.5 s pair'])} | {diff(r['mix_minus']['5 s pair'])} "
              f"| {diff(r['pair_minus_single']['2.5 s'])} | {diff(r['pair_minus_single']['5 s'])} |" for r in rows]
    lines += ["", "## Against the features", "",
              "Each network arm minus the XGBoost arm of the same size; above zero favours the network.", "",
              "| Task | " + " | ".join(cnn_arms) + " |", "| --- |" + " --- |" * len(cnn_arms)]
    lines += [f"| {name(r)} | " + " | ".join(diff(r["minus_features"][k]) for k in cnn_arms) + " |" for r in rows]

    outcomes = {}
    for k in cnn_arms:
        found = [outcome(r["minus_features"][k]) for r in task_rows]
        outcomes[k] = {o: found.count(o) for o in ("features", "tie", "CNN")}
    against = {}
    for c in CONTROLS:
        found = [outcome(r["mix_minus"][c]) for r in task_rows]
        against[c] = {"better": found.count("CNN"), "tie": found.count("tie"), "worse": found.count("features")}
    lines += ["", "## Outcomes over the six tasks", "", "| Arm | Features win | Tie | Network wins |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {v['features']} | {v['tie']} | {v['CNN']} |" for k, v in outcomes.items()]
    lines += ["", f"| {MIX} against | Better | Tie | Worse |", "| --- | --- | --- | --- |"]
    lines += [f"| {c} | {v['better']} | {v['tie']} | {v['worse']} |" for c, v in against.items()]

    lines += ["", "## Per label on all statements", "",
              "71 intervals without correction for multiple testing, so the counts matter more than any single label.", "",
              "Each network arm against the XGBoost arm of the same size:", "",
              "| Arm | Category | Features better | Tie | Network better |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {k} | {g} | {v['features']} | {v['tie']} | {v['CNN']} |"
              for k, by_group in summary["minus_features"].items() for g, v in by_group.items()]
    lines += ["", f"{MIX} against the pairs of the same size:", "",
              "| Against | Category | Mixed pair better | Tie | Mixed pair worse |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {c} | {g} | {v['CNN']} | {v['tie']} | {v['features']} |"
              for c, by_group in summary["mix_minus"].items() for g, v in by_group.items()]
    by_label = {r["label"]: r for r in labels}
    lines += ["", "Sinus labels, each network arm minus the XGBoost arm of the same size:", "",
              "| Label | Positives | " + " | ".join(cnn_arms) + " |", "| --- | --- |" + " --- |" * len(cnn_arms)]
    lines += [f"| {c} | {by_label[c]['positives']} | " + " | ".join(diff(by_label[c]["minus_features"][k]) for k in cnn_arms)
              + " |" for c in SINUS]
    moved = [r for r in labels if outcome(r["mix_minus"]["2.5 s pair"]) != "tie"]
    lines += ["", f"Labels where {MIX} differs significantly from the 2.5 s pair:", "",
              f"| Label | Description | Category | Positives | {MIX} minus 2.5 s pair |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {r['label']} | {r['description']} | {', '.join(r['categories'])} | {r['positives']} "
              f"| {diff(r['mix_minus']['2.5 s pair'])} |" for r in sorted(moved, key=lambda r: r["mix_minus"]["2.5 s pair"]["diff"])]

    (REPORTS / "window_ensemble.md").write_text("\n".join(lines) + "\n")
    (REPORTS / "window_ensemble.json").write_text(json.dumps({"rows": rows, "outcomes": outcomes, "mix_against": against,
                                                              "per_label": summary, "labels": labels}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
