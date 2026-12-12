#!/usr/bin/env bash
# All reproduction runs: 2 models, 6 tasks, 3 seeds, JOBS at a time on one GPU.
# One process uses about a tenth of the GPU, because each step is limited by one CPU core.
# Finished runs are skipped, so this can be restarted.
set -u
export ROOT=${CBIO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PY=${PY:-$ROOT/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS=${JOBS:-4}
mkdir -p "$ROOT/runs/logs"
cd "$ROOT/src"
for seed in 0 1 2; do
  for task in all superdiagnostic diagnostic subdiagnostic form rhythm; do
    for model in xresnet1d101 inception1d; do
      echo "$task $model $seed"
    done
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  task=$0 model=$1 seed=$2
  "$PY" train.py --task "$task" --model "$model" --seed "$seed" \
    --out "$ROOT/runs/repro/$task/$model/seed$seed" > "$ROOT/runs/logs/$task-$model-seed$seed.log" 2>&1 \
    || echo "FAILED $task $model seed$seed"
'
