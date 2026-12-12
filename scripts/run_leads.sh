#!/usr/bin/env bash
# Reduced-lead retraining: xresnet1d101 on the six limb leads and on lead I, all tasks, 3 seeds, official recipe.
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
    for leads in I limb; do
      echo "$leads $task $seed"
    done
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  leads=$0 task=$1 seed=$2
  "$PY" train.py --task "$task" --model xresnet1d101 --seed "$seed" --leads "$leads" \
    --out "$ROOT/runs/leads/$leads/$task/seed$seed" > "$ROOT/runs/logs/leads-$leads-$task-seed$seed.log" 2>&1 \
    || echo "FAILED $leads $task seed$seed"
'
echo "leads finished"
