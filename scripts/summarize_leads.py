"""Reduced-lead retraining against the 12-lead reproduction on the same fold 10 records.

The first table gives each task's own model. The H3 test uses the all-statements model, where the lead sets
score the same records per statement category: is the loss from 12 leads to lead I larger on diagnostic or
form statements than on rhythm statements? A paired interval that excludes zero answers yes or no.

Usage: summarize_leads.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, load_metadata, task_targets, TEST_FOLD  # noqa: E402
from evaluate import cnn_runs, difference, mean_auc, mean_boots  # noqa: E402
from metrics import bootstrap_indices, interval  # noqa: E402

LEAD_NAMES = {"limb": "six limb leads", "I": "lead I"}
CATEGORIES = ("diagnostic", "form", "rhythm")


def runs(task, leads):
    base = ROOT / "runs/repro" / task / "xresnet1d101" if leads == "12" else ROOT / "runs/leads" / leads / task
    return sorted(base.glob("seed?"))


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    rows = []
    for task in TASKS:
        keep, y, classes = task_targets(records, statements, task)
        test = records["strat_fold"].to_numpy()[keep] == TEST_FOLD
        y_test, ids = y[test], records.index[keep].to_numpy()[test]
        resamples = bootstrap_indices(y_test, 1000, seed=2026)
        full = cnn_runs(runs(task, "12"), ids)
        full_auc, full_boots = mean_auc(y_test, full), mean_boots(y_test, full, resamples)
        row = {"task": task, "12 leads": round(full_auc, 4)}
        for leads in LEAD_NAMES:
            preds = cnn_runs(runs(task, leads), ids)
            auc, boots = mean_auc(y_test, preds), mean_boots(y_test, preds, resamples)
            row[leads] = {"auc": round(auc, 4), "loss": difference(full_auc, full_boots, auc, boots)}
        rows.append(row)
        print(json.dumps(row), flush=True)

    # H3: per-category loss on the all-statements model, on identical records.
    keep, y, classes = task_targets(records, statements, "all")
    test = records["strat_fold"].to_numpy()[keep] == TEST_FOLD
    y_test, ids = y[test], records.index[keep].to_numpy()[test]
    resamples = bootstrap_indices(y_test, 1000, seed=2026)
    table = statements.reindex(classes)
    full, lead_i = cnn_runs(runs("all", "12"), ids), cnn_runs(runs("all", "I"), ids)
    limb = cnn_runs(runs("all", "limb"), ids)
    category_rows, losses = [], {}
    for category in CATEGORIES:
        mask = (table[category] == 1).to_numpy()
        masks = [mask] * len(full)
        point = {name: mean_auc(y_test, preds, masks) for name, preds in (("12", full), ("I", lead_i), ("limb", limb))}
        boots = {name: mean_boots(y_test, preds, resamples, masks) for name, preds in (("12", full), ("I", lead_i), ("limb", limb))}
        losses[category] = (point["12"] - point["I"], boots["12"] - boots["I"])
        category_rows.append({"category": category, "labels": int(mask.sum()), **{k: round(v, 4) for k, v in point.items()},
                              "loss_I": difference(point["12"], boots["12"], point["I"], boots["I"]),
                              "loss_limb": difference(point["12"], boots["12"], point["limb"], boots["limb"])})
    contrasts = []
    for category in ("diagnostic", "form"):
        low, high = interval(losses[category][1] - losses["rhythm"][1], 0.95)
        contrasts.append({"contrast": f"{category} loss minus rhythm loss",
                          "diff": round(losses[category][0] - losses["rhythm"][0], 4),
                          "ci95": [round(low, 4), round(high, 4)]})

    lines = ["# Reduced-lead retraining", "", "xresnet1d101, official recipe, 3 seeds, fold 10. Loss is 12 leads minus the lead set.", "",
             "| Task | 12 leads | Six limb leads | Loss (95% CI) | Lead I | Loss (95% CI) |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lim, one = r["limb"], r["I"]
        lines.append(f"| {r['task']} | {r['12 leads']:.3f} | {lim['auc']:.3f} | {lim['loss']['diff']:+.3f} "
                     f"({lim['loss']['ci95'][0]:+.3f} to {lim['loss']['ci95'][1]:+.3f}) | {one['auc']:.3f} | {one['loss']['diff']:+.3f} "
                     f"({one['loss']['ci95'][0]:+.3f} to {one['loss']['ci95'][1]:+.3f}) |")
    lines += ["", "## By statement category, all-statements model, identical records", "",
              "| Category | Labels | 12 leads | Six limb leads | Lead I | Loss with lead I (95% CI) |", "| --- | --- | --- | --- | --- | --- |"]
    for r in category_rows:
        d = r["loss_I"]
        lines.append(f"| {r['category']} | {r['labels']} | {r['12']:.3f} | {r['limb']:.3f} | {r['I']:.3f} "
                     f"| {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) |")
    lines += ["", "## H3 contrasts", "", "| Contrast | Difference | 95% CI |", "| --- | --- | --- |"]
    for c in contrasts:
        lines.append(f"| {c['contrast']} | {c['diff']:+.3f} | {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f} |")
    (ROOT / "reports/reduced_leads.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/reduced_leads.json").write_text(json.dumps(
        {"tasks": rows, "categories": category_rows, "contrasts": contrasts}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
