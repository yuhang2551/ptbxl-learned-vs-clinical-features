"""CNN learning curves: xresnet1d101 on nested patient subsets, training length tuned on fold 9.

Phase 1 trains repeat 0 at every size and length, and one doubling further wherever the longest length wins.
Phase 2 picks, per task and size, the length with the best fold 9 macro-AUC over the labels present in the
subset, and trains repeats 1 and 2 with it. At 100% of the patients, the 50-epoch reproduction runs stand in
for 6,800 updates.

Finished runs are skipped, so this can be restarted.

Usage: run_curves.py [--jobs 4]
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs/curves"
LOGS = ROOT / "runs/logs"
MODEL = "xresnet1d101"
TASKS = ("superdiagnostic", "all")
FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
LENGTHS = (425, 850, 1700, 3400, 6800)  # doublings down from 6,800 updates, 50 epochs at full size
EXTENSION = 13600  # one doubling further, tried only where fold 9 picks the longest length
REPEATS = (0, 1, 2)


def run_dir(task, fraction, length, repeat):
    if fraction == 1.0 and length == LENGTHS[-1]:
        return ROOT / "runs/repro" / task / MODEL / f"seed{repeat}"
    return OUT / task / f"f{fraction}" / f"s{length}" / f"r{repeat}"


def train(job):
    task, fraction, length, repeat = job
    out = run_dir(*job)
    if (out / "metrics.json").exists():
        return
    log = LOGS / f"curves-{task}-f{fraction}-s{length}-r{repeat}.log"
    with open(log, "w") as f:
        done = subprocess.run(
            [sys.executable, "train.py", "--task", task, "--model", MODEL, "--seed", str(repeat), "--out", str(out),
             "--fraction", str(fraction), "--repeat", str(repeat), "--steps", str(length)],
            cwd=ROOT / "src", stdout=f, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    print(f"{'FAILED' if done.returncode else 'done'} {job}", flush=True)


def val_score(job):
    metrics = json.loads((run_dir(*job) / "metrics.json").read_text())
    return metrics.get("macro_auc_val_labels_in_train", metrics["macro_auc_val"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    phase1 = sorted(((t, f, n, 0) for t in TASKS for f in FRACTIONS for n in LENGTHS), key=lambda j: (j[2], j[1]))
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(train, phase1))

    def scores(task, fraction):
        tried = [n for n in (*LENGTHS, EXTENSION) if (run_dir(task, fraction, n, 0) / "metrics.json").exists()]
        return {n: val_score((task, fraction, n, 0)) for n in tried}

    def pick(task, fraction):
        found = scores(task, fraction)
        return max(found, key=found.get)

    extended = [(t, f, EXTENSION, 0) for t in TASKS for f in FRACTIONS if pick(t, f) == LENGTHS[-1]]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(train, extended))

    chosen = {f"{t}/{f}": {"length": pick(t, f), "fold9": scores(t, f)} for t in TASKS for f in FRACTIONS}
    (OUT / "lengths.json").write_text(json.dumps(chosen, indent=1))

    phase2 = [(t, f, chosen[f"{t}/{f}"]["length"], r) for t in TASKS for f in FRACTIONS for r in REPEATS[1:]]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(train, phase2))
    print("curves finished", flush=True)


if __name__ == "__main__":
    main()
