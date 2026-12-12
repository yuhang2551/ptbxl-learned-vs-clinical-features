"""Compare the released Random Forest runs with PTB-XL+ Table 2 and write reports/rf_results.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs/rf_repro"

LABELS = {
    "label_all": "all", "label_diag": "diagnostic", "label_diag_subclass": "subdiagnostic",
    "label_diag_superclass": "superdiagnostic", "label_form": "form", "label_rhythm": "rhythm",
}
TABLE_2 = {
    "unig": [0.875, 0.907, 0.886, 0.921, 0.803, 0.945],
    "12sl": [0.856, 0.906, 0.878, 0.924, 0.794, 0.870],
    "ecgdeli": [0.864, 0.891, 0.883, 0.899, 0.776, 0.964],
}


def main():
    lines = [
        "| Feature set | Task | Table 2 | Fold 10 (val_auc in the code) | Fold 9 (test_auc in the code) | Closer fold |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    rows, closer = [], {"fold 10": 0, "fold 9": 0}
    gaps = {"fold 10": [], "fold 9": []}
    for dataset, published in TABLE_2.items():
        for (label, task), target in zip(LABELS.items(), published):
            path = RUNS / f"{dataset}_{label}_seed0.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            f10, f9 = run["macro_auc_fold10"], run["macro_auc_fold9"]
            best = "fold 10" if abs(f10 - target) <= abs(f9 - target) else "fold 9"
            closer[best] += 1
            gaps["fold 10"].append(abs(f10 - target))
            gaps["fold 9"].append(abs(f9 - target))
            rows.append({"dataset": dataset, "task": task, "table2": target, "fold10": f10, "fold9": f9})
            lines.append(f"| {dataset} | {task} | {target:.3f} | {f10:.3f} | {f9:.3f} | {best} |")
    n = len(rows)
    summary = (f"\n{n} cells. Closer to Table 2: fold 9 in {closer['fold 9']}, fold 10 in {closer['fold 10']}. "
               f"Mean absolute gap: fold 9 {sum(gaps['fold 9']) / max(n, 1):.4f}, "
               f"fold 10 {sum(gaps['fold 10']) / max(n, 1):.4f}. "
               f"Largest gap: fold 9 {max(gaps['fold 9'], default=0):.4f}, fold 10 {max(gaps['fold 10'], default=0):.4f}.")
    text = "\n".join(lines) + "\n" + summary + "\n"
    (ROOT / "reports/rf_results.md").write_text(text)
    (ROOT / "reports/rf_results.json").write_text(json.dumps(rows, indent=1))
    print(text)


if __name__ == "__main__":
    main()
