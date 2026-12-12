#!/usr/bin/env bash
# The variants after the 500 Hz round, all at 100 Hz with the reproduction's recipe and seeds, JOBS at a time.
#   window5, window10  xresnet1d101 with 5-s and 10-s windows (a 10-s window is the whole record)
#   fusion             xresnet1d101 whose head also reads the PTB-XL+ features (records with features only)
#   transformer        the patch Transformer; its peak learning rate is chosen first on fold 9 from four values,
#                      by the mean fold 9 macro-AUC of seed 0 on the all-statements and superdiagnostic tasks
# Finished runs are skipped, so this can be restarted.
set -u
export ROOT=${CBIO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PY=${PY:-$ROOT/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS=${JOBS:-5}
LRS="0.01 0.003 0.001 0.0003"
TASKS="all superdiagnostic diagnostic subdiagnostic form rhythm"
mkdir -p "$ROOT/runs/logs"
cd "$ROOT/src"

run() {
  xargs -P "$JOBS" -L 1 bash -c '
    name=$0 task=$1 model=$2 seed=$3; shift 3
    "$PY" train.py --task "$task" --model "$model" --seed "$seed" "$@" \
      --out "$ROOT/runs/$name/$task/$model/seed$seed" > "$ROOT/runs/logs/${name//\//-}-$task-$model-seed$seed.log" 2>&1 \
      || echo "FAILED $name $task $model seed$seed"
  '
}

{
  for lr in $LRS; do
    for task in all superdiagnostic; do
      echo "transformer_lr/lr$lr $task transformer 0 --lr $lr"
    done
  done
  for seed in 0 1 2; do
    for task in $TASKS; do
      echo "window10 $task xresnet1d101 $seed --window 10"
      echo "fusion $task fusion $seed"
      echo "window5 $task xresnet1d101 $seed --window 5"
    done
  done
} | run

lr=$("$PY" - "$ROOT/runs/transformer_lr" $LRS <<'EOF'
import json, sys
from pathlib import Path
root, rates = Path(sys.argv[1]), sys.argv[2:]
scores = {}
for lr in rates:
    files = [root / f"lr{lr}" / task / "transformer/seed0/metrics.json" for task in ("all", "superdiagnostic")]
    if all(f.exists() for f in files):
        scores[lr] = sum(json.loads(f.read_text())["macro_auc_val"] for f in files) / 2
print("fold 9:", {k: round(v, 4) for k, v in scores.items()}, file=sys.stderr)
print(max(scores, key=scores.get))
EOF
) || { echo "FAILED no finished Transformer pilot"; exit 1; }
echo "Transformer peak learning rate: $lr"
echo "$lr" > "$ROOT/runs/transformer_lr/chosen.txt"

for seed in 0 1 2; do
  for task in $TASKS; do
    echo "transformer $task transformer $seed --lr $lr"
  done
done | run
