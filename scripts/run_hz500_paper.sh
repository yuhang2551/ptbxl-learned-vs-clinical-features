#!/usr/bin/env bash
# xresnet1d101 on 500 Hz input in the setting of the paper's appendix B: 5-s windows (2,500 samples) and every
# kernel five times longer. Same recipe and seeds as run_repro.sh: 6 tasks, 3 seeds, JOBS at a time on one GPU.
# Finished runs are skipped, so this can be restarted.
set -u
export ROOT=${CBIO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PY=${PY:-$ROOT/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS=${JOBS:-2}
mkdir -p "$ROOT/runs/logs"
cd "$ROOT/src"
for seed in 0 1 2; do
  for task in all superdiagnostic diagnostic subdiagnostic form rhythm; do
    echo "$task $seed"
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  task=$0 seed=$1
  "$PY" train.py --hz 500 --window 5 --kernel-scale 5 --task "$task" --model xresnet1d101 --seed "$seed" \
    --out "$ROOT/runs/hz500_paper/$task/xresnet1d101/seed$seed" \
    > "$ROOT/runs/logs/hz500_paper-$task-xresnet1d101-seed$seed.log" 2>&1 \
    || echo "FAILED $task xresnet1d101 seed$seed"
'
