"""Compare the finished CNN runs with the paper and write reports/repro_results.md.

For each task and model: macro-AUC on fold 10 per seed, mean and SD over seeds, whether the
mean falls inside the paper's interval, and a 95% bootstrap interval of the seed mean. All
models of a task share one set of 1,000 resamples, so differences are paired.

The paper's "±" is the larger distance from the point estimate to the 5th or 95th bootstrap
percentile in the official code, so it is a 90% interval even though the paper calls it 95%.
For comparison the same statistic is reported for our runs as "official-style ±".
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TEST_FOLD, TRAIN_FOLDS, load_metadata, task_targets  # noqa: E402
from metrics import bootstrap_indices, bootstrap_macro_auc, interval, macro_auc  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from verify_official import load_pickle  # noqa: E402

DATA_DIR = ROOT / "data/ptbxl_v1.0.1"
RUNS = ROOT / "runs/repro"
RESAMPLES = 1000
OFFICIAL_PRED = (Path(os.environ.get("CBIO_LOCAL", ROOT / "local"))
                 / "reference/official/output/exp0/models/fastai_xresnet1d101/y_test_pred.npy")

# (point, ±) from the benchmark leaderboard.
PAPER = {
    ("all", "xresnet1d101"): (0.925, 0.007), ("all", "inception1d"): (0.925, 0.008),
    ("diagnostic", "xresnet1d101"): (0.937, 0.008), ("diagnostic", "inception1d"): (0.931, 0.009),
    ("subdiagnostic", "xresnet1d101"): (0.929, 0.014), ("subdiagnostic", "inception1d"): (0.930, 0.010),
    ("superdiagnostic", "xresnet1d101"): (0.928, 0.005), ("superdiagnostic", "inception1d"): (0.921, 0.006),
    ("form", "xresnet1d101"): (0.896, 0.012), ("form", "inception1d"): (0.899, 0.022),
    ("rhythm", "xresnet1d101"): (0.957, 0.019), ("rhythm", "inception1d"): (0.953, 0.013),
}
TASK_ORDER = ["all", "diagnostic", "subdiagnostic", "superdiagnostic", "form", "rhythm"]


def main():
    records, statements = load_metadata(DATA_DIR)
    rows = []
    paired = None
    for task in TASK_ORDER:
        keep, y, classes = task_targets(records, statements, task)
        folds = records.loc[keep, "strat_fold"].to_numpy()
        y_test = y[folds == TEST_FOLD]
        resamples = bootstrap_indices(y_test, RESAMPLES, seed=2026)
        for model in ("xresnet1d101", "inception1d"):
            runs = sorted((RUNS / task / model).glob("seed?"))
            runs = [r for r in runs if (r / "metrics.json").exists()]
            if not runs:
                continue
            preds = [np.load(r / "pred_test.npy") for r in runs]
            points = np.array([macro_auc(y_test, p) for p in preds])
            boots = np.mean([bootstrap_macro_auc(y_test, p, resamples) for p in preds], axis=0)
            low95, high95 = interval(boots, 0.95)
            low90, high90 = interval(boots, 0.90)
            mean = points.mean()
            if (task, model) == ("all", "xresnet1d101") and OFFICIAL_PRED.exists():
                official = load_pickle(OFFICIAL_PRED)
                official_boots = bootstrap_macro_auc(y_test, official, resamples)
                diff_low, diff_high = interval(boots - official_boots, 0.95)
                paired = {"authors_run": macro_auc(y_test, official), "ours_mean": float(mean),
                          "difference": float(mean - macro_auc(y_test, official)),
                          "difference_ci95": [diff_low, diff_high]}
            paper, spread = PAPER[(task, model)]
            rows.append({
                "task": task, "model": model, "n_labels": len(classes),
                "n_train": int(np.isin(folds, list(TRAIN_FOLDS)).sum()), "n_test": len(y_test),
                "seeds": len(runs), "per_seed": [round(float(v), 4) for v in points],
                "mean": round(float(mean), 4), "sd": round(float(points.std(ddof=1)), 4) if len(runs) > 1 else None,
                "ci95": [round(low95, 4), round(high95, 4)],
                "official_style_pm": round(max(high90 - mean, mean - low90), 4),
                "paper": paper, "paper_pm": spread,
                "inside_paper_interval": bool(paper - spread <= mean <= paper + spread),
                "minutes_per_run": round(np.mean([json.load(open(r / "metrics.json"))["train_seconds"] for r in runs]) / 60, 1),
            })

    lines = [
        "| Task | Labels | Test records | Model | Paper | Ours, mean of seeds | SD | Seeds | 95% CI | Inside paper's interval |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        sd = "" if r["sd"] is None else f"{r['sd']:.4f}"
        lines.append(
            f"| {r['task']} | {r['n_labels']} | {r['n_test']} | {r['model']} | {r['paper']:.3f} ± {r['paper_pm']:.3f} "
            f"| {r['mean']:.4f} | {sd} | {r['seeds']} | {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} "
            f"| {'yes' if r['inside_paper_interval'] else 'no'} |"
        )
    if paired:
        lines += ["", (f"Paired with the authors' shipped run (all statements, xresnet1d101): theirs {paired['authors_run']:.4f}, "
                       f"ours {paired['ours_mean']:.4f}, difference {paired['difference']:+.4f}, "
                       f"95% CI {paired['difference_ci95'][0]:+.4f} to {paired['difference_ci95'][1]:+.4f}.")]
    out = ROOT / "reports/repro_results"
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "paired_with_authors": paired}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
