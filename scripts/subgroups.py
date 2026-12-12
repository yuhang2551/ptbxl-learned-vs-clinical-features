"""Where the models fail: fold 10 macro-AUC by sex, age band and noise annotation.

Subgroups are scored on the 5 superdiagnostic classes, for xresnet1d101 and for the best feature model of that
task (chosen on fold 9, from reports/feature_models.json), and single classes are scored only where a subgroup
has at least 10 positives. Each subgroup is resampled on its own, so a gap between two subgroups is the
difference of two independent bootstraps. Gaps are unadjusted: subgroups differ in case mix as well as in
model quality, so a gap describes where a model does worse, not why.

Usage: subgroups.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import load_metadata  # noqa: E402
from evaluate import cnn_runs, feature_runs, mean_auc, mean_boots  # noqa: E402
from features import load_tables, task_split  # noqa: E402
from metrics import bootstrap_indices, interval, macro_auc, per_label_auc  # noqa: E402

TASK = "superdiagnostic"
NOISE = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
MIN_POSITIVES = 10


def group_definitions(kept):
    """Variable, reference group and masks over the fold 10 records in `kept`."""
    sex = kept["sex"].to_numpy()
    age = kept["age"].to_numpy()
    defs = {
        "sex": ("male", {"male": sex == 0, "female": sex == 1}),
        "age": ("40-59", {"under 40": age < 40, "40-59": (age >= 40) & (age < 60),
                          "60-74": (age >= 60) & (age < 75), "75 and over": age >= 75}),
    }
    for name, flag in (("static noise", kept["static_noise"].notna().to_numpy()),
                       ("baseline drift", kept["baseline_drift"].notna().to_numpy()),
                       ("any noise flag", kept[NOISE].notna().any(axis=1).to_numpy())):
        defs[name] = ("not flagged", {"flagged": flag, "not flagged": ~flag})
    return defs


def score_group(y, models, mask, seed):
    """Macro-AUC with interval per model, single-class AUCs where positives allow, and the bootstrap draws."""
    y_group = y[mask]
    assert y_group.sum(axis=0).min() > 0, "a class has no positive here, and the resampling would never finish"
    resamples = bootstrap_indices(y_group, 1000, seed=seed)
    result, draws = {}, {}
    for name, preds in models.items():
        group_preds = [p[mask] for p in preds]
        auc = mean_auc(y_group, group_preds)
        boots = mean_boots(y_group, group_preds, resamples)
        result[name] = {"auc": round(auc, 4), "ci95": [round(v, 4) for v in interval(boots, 0.95)]}
        draws[name] = boots
    low, high = interval(draws["cnn"] - draws["features"], 0.95)
    result["cnn_minus_features"] = {"diff": round(result["cnn"]["auc"] - result["features"]["auc"], 4),
                                    "ci95": [round(low, 4), round(high, 4)]}
    return result, draws


def main():
    records, statements = load_metadata(ROOT / "data/ptbxl_v1.0.1")
    tables = load_tables(ROOT / "data/ptbxl_plus_v1.0.1/features")
    best = next(r for r in json.loads((ROOT / "reports/feature_models.json").read_text())["best"] if r["task"] == TASK)
    if best["model"] == "rf":
        raise SystemExit("the best feature model is a forest: extend subgroups.py to read runs/full_data")
    split = task_split(records, statements, tables[best["features"]], TASK)
    y, ids = split.y[split.test], split.ids[split.test]
    kept = records.loc[ids]
    cell = ROOT / "runs/features" / TASK / best["features"].replace(" ", "_") / best["model"]
    models = {"cnn": cnn_runs(sorted((ROOT / "runs/repro" / TASK / "xresnet1d101").glob("seed?")), ids),
              "features": feature_runs(cell, ids)}

    rows, gaps, class_rows = [], [], []
    for variable, (reference, groups) in group_definitions(kept).items():
        draws = {}
        for n, (group, mask) in enumerate(groups.items()):
            positives = y[mask].sum(axis=0).astype(int)
            scores, draws[group] = score_group(y, models, mask, seed=2026 + n)
            rows.append({"variable": variable, "group": group, "n": int(mask.sum()),
                         "positives": dict(zip(split.classes, positives.tolist())), **scores})
            for j, label in enumerate(split.classes):
                if positives[j] >= MIN_POSITIVES:
                    for name, preds in models.items():
                        auc = float(np.mean([per_label_auc(y[mask], p[mask])[j] for p in preds]))
                        class_rows.append({"variable": variable, "group": group, "class": label, "model": name,
                                           "positives": int(positives[j]), "auc": round(auc, 4)})
        for group in groups:
            if group == reference:
                continue
            for name in models:
                row = next(r for r in rows if r["variable"] == variable and r["group"] == group)
                ref = next(r for r in rows if r["variable"] == variable and r["group"] == reference)
                low, high = interval(draws[group][name] - draws[reference][name], 0.95)
                gaps.append({"variable": variable, "group": group, "reference": reference, "model": name,
                             "gap": round(row[name]["auc"] - ref[name]["auc"], 4), "ci95": [round(low, 4), round(high, 4)]})

    overall = {name: round(mean_auc(y, preds), 4) for name, preds in models.items()}
    lines = ["# Subgroup results", "",
             f"Fold 10, 5 superdiagnostic classes. CNN: xresnet1d101, 3 seeds. Features: {best['model']} on {best['features']} "
             f"(best on fold 9). Overall on these records: CNN {overall['cnn']:.3f}, features {overall['features']:.3f}. "
             "Gaps are unadjusted for case mix.", "",
             "| Variable | Group | Records | CNN (95% CI) | Features (95% CI) | CNN - features (95% CI) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        c, f, d = r["cnn"], r["features"], r["cnn_minus_features"]
        lines.append(f"| {r['variable']} | {r['group']} | {r['n']} | {c['auc']:.3f} ({c['ci95'][0]:.3f}-{c['ci95'][1]:.3f}) "
                     f"| {f['auc']:.3f} ({f['ci95'][0]:.3f}-{f['ci95'][1]:.3f}) "
                     f"| {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) |")
    lines += ["", "## Gaps against the reference group", "",
              "| Variable | Group | Reference | Model | Gap | 95% CI |", "| --- | --- | --- | --- | --- | --- |"]
    for g in gaps:
        lines.append(f"| {g['variable']} | {g['group']} | {g['reference']} | {g['model']} | {g['gap']:+.3f} "
                     f"| {g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f} |")
    lines += ["", f"## Single classes, CNN, where the group has at least {MIN_POSITIVES} positives", ""]
    table = pd.DataFrame([c for c in class_rows if c["model"] == "cnn"])
    pivot = table.pivot_table(index=["variable", "group"], columns="class", values="auc", sort=False)
    lines += ["| Variable | Group | " + " | ".join(pivot.columns) + " |", "| --- | --- | " + " | ".join("---" for _ in pivot.columns) + " |"]
    for (variable, group), row in pivot.iterrows():
        lines.append(f"| {variable} | {group} | " + " | ".join("" if np.isnan(v) else f"{v:.3f}" for v in row) + " |")
    (ROOT / "reports/subgroups.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/subgroups.json").write_text(json.dumps({"overall": overall, "groups": rows, "gaps": gaps,
                                                             "classes": class_rows}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
