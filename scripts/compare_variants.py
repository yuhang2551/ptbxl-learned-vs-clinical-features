"""Every network variant against the reproduction's xresnet1d101 and against the best feature model.

The variants use the reproduction's recipe and seeds (run_500hz.sh, run_variants.sh):
- xresnet1d101 with 5-s and 10-s windows at 100 Hz. A 10-s window is the whole record, so that model trains
  without random crops and is tested on one window.
- xresnet1d101 and inception1d on 500 Hz input, with 2.5-s windows.
- xresnet1d101 in the 500 Hz setting of the paper's appendix (run_hz500_paper.sh): 5-s windows, kernels x5.
- the patch Transformer at 100 Hz with 2.5-s windows; its peak learning rate was chosen on fold 9.
- fusion: xresnet1d101 whose head also reads the PTB-XL+ features, trained on the records with features only.

Every comparison scores both sides on the same fold 10 records with the same 1,000 resamples as
compare_feature_models.py, and a difference counts only if its paired 95% interval excludes zero. Fold 9 picks one
signal-only network per task; fusion is left out of the pick because it reads the features. Fold 10 is read for
the final numbers only. Fusion is also compared with late fusion (late_fusion.py), the weighted average of the
100 Hz xresnet1d101 and XGBoost with the weight chosen on fold 9.

Usage: compare_variants.py
"""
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
from evaluate import cnn_runs, difference, feature_runs, mean_auc, mean_boots  # noqa: E402
from features import load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices  # noqa: E402

BASE = "xresnet1d101"
VARIANTS = {  # name: (directory under runs/, model)
    "xresnet1d101": ("repro", "xresnet1d101"),
    "5-s windows": ("window5", "xresnet1d101"),
    "10-s windows": ("window10", "xresnet1d101"),
    "500 Hz": ("hz500", "xresnet1d101"),
    "500 Hz, paper setting": ("hz500_paper", "xresnet1d101"),
    "inception1d": ("repro", "inception1d"),
    "inception1d 500 Hz": ("hz500", "inception1d"),
    "Transformer": ("transformer", "transformer"),
    "Fusion": ("fusion", "fusion"),
}
SIGNAL_ONLY = [k for k in VARIANTS if k != "Fusion"]
SHOWN = ["5-s windows", "10-s windows", "500 Hz", "500 Hz, paper setting", "Transformer",
         "Fusion"]  # columns of the difference tables
PILOT = ROOT / "runs/transformer_lr"


def finished(name, task):
    """The three seed directories of one variant; all must be finished."""
    folder, model = VARIANTS[name]
    dirs = sorted((ROOT / "runs" / folder / task / model).glob("seed?"))
    if len(dirs) != 3 or not all((d / "metrics.json").exists() for d in dirs):
        raise RuntimeError(f"{name} on {task}: not all three seeds are finished")
    return dirs


def metrics(dirs, key):
    return [json.loads((d / "metrics.json").read_text())[key] for d in dirs]


def pilot():
    """Fold 9 macro-AUC of each pilot learning rate (seed 0), and the rate run_variants.sh chose."""
    scores = {}
    for path in sorted(PILOT.glob("lr*/*/transformer/seed0/metrics.json")):
        lr = path.parts[-5][2:]
        scores.setdefault(lr, {})[path.parts[-4]] = json.loads(path.read_text())["macro_auc_val"]
    chosen = (PILOT / "chosen.txt").read_text().strip()
    complete = {lr: np.mean(list(v.values())) for lr, v in scores.items() if len(v) == 2}
    if chosen != max(complete, key=complete.get):
        raise RuntimeError(f"chosen.txt says {chosen}, but the fold 9 scores pick another rate")
    return scores, chosen


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    best = {r["task"]: r for r in json.loads((REPORTS / "feature_models.json").read_text())["best"]}
    weights = {r["task"]: r["weight_cnn"] for r in json.loads((REPORTS / "late_fusion.json").read_text()) if r["hz"] == 100}
    rows, timing = [], {}
    for task in TASKS:
        feature = best[task]
        split = task_split(records, statements, tables[feature["features"]], task)
        y, ids = split.y[split.test], split.ids[split.test]
        resamples = bootstrap_indices(y, 1000, seed=2026)
        cell = ROOT / "runs/features" / task / feature["features"].replace(" ", "_") / feature["model"]
        f_preds = feature_runs(cell, ids)

        preds, fold9 = {}, {}
        for name in VARIANTS:
            dirs = finished(name, task)
            preds[name] = cnn_runs(dirs, ids)
            fold9[name] = float(np.mean(metrics(dirs, "macro_auc_val")))
            timing.setdefault(name, []).extend(metrics(dirs, "train_seconds"))
        w = weights[task]
        preds["Late fusion"] = [w * c + (1 - w) * x for c, x in zip(preds[BASE], f_preds)]
        chosen = max(SIGNAL_ONLY, key=fold9.get)

        for category, mask in task_categories(task, split.classes, statements).items():

            def score(p):
                masks = [mask] * len(p)
                return mean_auc(y, p, masks), mean_boots(y, p, resamples, masks)

            f_auc, f_boots = score(f_preds)
            scored = {name: score(p) for name, p in preds.items()}
            row = {"task": task, "category": category, "n_test": len(y), "n_labels": int(mask.sum()),
                   "features": {"set": feature["features"], "model": feature["model"], "auc": round(f_auc, 4)},
                   "auc": {name: round(a, 4) for name, (a, _) in scored.items()},
                   "minus_base": {name: difference(*scored[name], *scored[BASE]) for name in VARIANTS if name != BASE},
                   "minus_features": {name: difference(*scored[name], f_auc, f_boots) for name in scored},
                   "fusion_minus_late": difference(*scored["Fusion"], *scored["Late fusion"]),
                   "late_fusion_weight": w,
                   "chosen": {"name": chosen, "fold9": {k: round(fold9[k], 4) for k in SIGNAL_ONLY},
                              "auc": round(scored[chosen][0], 4),
                              "minus_features": difference(*scored[chosen], f_auc, f_boots)}}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("task", "category", "auc")}), flush=True)

    def diff(d):
        return f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"

    def name(r):
        return r["task"] if r["category"] in WHOLE else f"{r['task']}: {r['category']}"

    task_rows = [r for r in rows if r["category"] in WHOLE]
    columns = ["xresnet1d101", *SHOWN, "Late fusion"]
    lines = ["# Network variants against the reproduction and the features", "",
             "Fold 10 macro-AUC, mean of 3 seeds, on the records of compare_feature_models.py (records with features).",
             "Intervals are paired 95% bootstrap intervals (1,000 resamples). All variants run at 100 Hz with 2.5-s",
             "windows unless named otherwise. The paper setting is the 500 Hz setting of the paper's appendix: 5-s",
             "windows and kernels five times longer. The features are XGBoost on all three sets.", "",
             "## Macro-AUC", "",
             "| Task | Features | " + " | ".join(columns) + " |", "| --- |" + " --- |" * (len(columns) + 1)]
    lines += [f"| {name(r)} | {r['features']['auc']:.3f} | " + " | ".join(f"{r['auc'][c]:.3f}" for c in columns) + " |"
              for r in rows]
    lines += ["", "## Each variant minus the reproduction's xresnet1d101", "", "A difference above zero favours the variant.",
              "", "| Task | " + " | ".join(SHOWN) + " |", "| --- |" + " --- |" * len(SHOWN)]
    lines += [f"| {name(r)} | " + " | ".join(diff(r["minus_base"][c]) for c in SHOWN) + " |" for r in rows]
    lines += ["", "## Each variant minus the features", "",
              "A difference above zero favours the network. The last column is the signal-only network with the best",
              "fold 9 score (all variants except fusion, including inception1d at 100 and 500 Hz).", "",
              "| Task | xresnet1d101 | " + " | ".join(SHOWN) + " | Picked on fold 9 |", "| --- |" + " --- |" * (len(SHOWN) + 2)]
    lines += [f"| {name(r)} | {diff(r['minus_features']['xresnet1d101'])} | "
              + " | ".join(diff(r["minus_features"][c]) for c in SHOWN)
              + f" | {r['chosen']['name']}: {diff(r['chosen']['minus_features'])} |" for r in rows]
    lines += ["", "## Fusion against late fusion", "",
              "Late fusion averages the 100 Hz xresnet1d101 and XGBoost probabilities with the CNN weight w chosen on fold 9.",
              "", "| Task | Fusion | Late fusion | w | Fusion minus late fusion |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {name(r)} | {r['auc']['Fusion']:.3f} | {r['auc']['Late fusion']:.3f} | {r['late_fusion_weight']:.1f} "
              f"| {diff(r['fusion_minus_late'])} |" for r in rows]

    counts = {}
    for c in ["xresnet1d101", *SHOWN, "Late fusion"]:
        found = [outcome(r["minus_features"][c]) for r in task_rows]
        counts[c] = {"vs_base": None, "vs_features": {k: found.count(k) for k in ("features", "tie", "CNN")}}
        if c in SHOWN:  # outcome() calls a positive difference "CNN"; here that means the variant is better
            found = [outcome(r["minus_base"][c]) for r in task_rows]
            counts[c]["vs_base"] = {"better": found.count("CNN"), "tie": found.count("tie"), "worse": found.count("features")}
    picked = [outcome(r["chosen"]["minus_features"]) for r in task_rows]
    counts["Picked on fold 9"] = {"vs_base": None, "vs_features": {k: picked.count(k) for k in ("features", "tie", "CNN")}}
    lines += ["", "## Outcomes over the six tasks", "",
              "| Network | Better than xresnet1d101 | Tie | Worse | Features win | Tie | Network wins |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for c, v in counts.items():
        b, f = v["vs_base"], v["vs_features"]
        base_cells = f"{b['better']} | {b['tie']} | {b['worse']}" if b else "- | - | -"
        lines.append(f"| {c} | {base_cells} | {f['features']} | {f['tie']} | {f['CNN']} |")

    lines += ["", "## Fold 9 scores used for the pick", "",
              "| Task | " + " | ".join(SIGNAL_ONLY) + " | Picked |", "| --- |" + " --- |" * (len(SIGNAL_ONLY) + 1)]
    lines += [f"| {r['task']} | " + " | ".join(f"{r['chosen']['fold9'][k]:.4f}" for k in SIGNAL_ONLY)
              + f" | {r['chosen']['name']} |" for r in task_rows]

    scores, lr = pilot()
    lines += ["", "## Transformer learning rate", "",
              f"Seed 0, fold 9 macro-AUC; the mean over both tasks picked {lr}. The CNNs use 0.01.", "",
              "| Peak learning rate | all | superdiagnostic | Mean |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {v.get('all', float('nan')):.4f} | {v.get('superdiagnostic', float('nan')):.4f} "
              f"| {np.mean(list(v.values())):.4f} |" for k, v in sorted(scores.items(), key=lambda kv: -float(kv[0]))]

    minutes = {k: round(float(np.mean(v)) / 60, 1) for k, v in timing.items()}
    lines += ["", "## Training time", "", "Mean minutes per run, training only, as recorded in metrics.json:", ""]
    lines += [f"- {k}: {v}" for k, v in minutes.items()]

    (REPORTS / "variants.md").write_text("\n".join(lines) + "\n")
    (REPORTS / "variants.json").write_text(json.dumps({"rows": rows, "outcomes": counts, "pilot": scores,
                                                       "transformer_lr": lr, "minutes": minutes}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
