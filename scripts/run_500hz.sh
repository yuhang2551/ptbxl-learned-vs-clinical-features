#!/usr/bin/env bash
# Both CNNs on the 500 Hz records: 2 models, 6 tasks, 3 seeds, JOBS at a time on one GPU.
# Same recipe and seeds as run_repro.sh; only the input changes (2.5-s windows of 1,250 samples).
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
    for model in xresnet1d101 inception1d; do
      echo "$task $model $seed"
    done
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  task=$0 model=$1 seed=$2
  "$PY" train.py --hz 500 --task "$task" --model "$model" --seed "$seed" \
    --out "$ROOT/runs/hz500/$task/$model/seed$seed" > "$ROOT/runs/logs/hz500-$task-$model-seed$seed.log" 2>&1 \
    || echo "FAILED $task $model seed$seed"
'
