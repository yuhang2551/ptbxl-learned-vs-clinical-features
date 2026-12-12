#!/usr/bin/env bash
# Seed-to-seed spread of the released Random Forest, default depth and depth 10. Finished runs are skipped.
set -u
ROOT=${CBIO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
LOCAL=${CBIO_LOCAL:-$ROOT/local}
PY=${PY:-$ROOT/.venv/bin/python}
export RF_JOBS=${RF_JOBS:-5}
export OMP_NUM_THREADS=1
for seed in 1 2 3 4; do
  for label in label_all label_diag label_diag_subclass label_diag_superclass label_form label_rhythm; do
    for dataset in unig 12sl ecgdeli; do
      "$PY" -I "$ROOT/scripts/run_released_rf.py" "$LOCAL/reference/ptbxl_feature_benchmark/code" "$LOCAL/rf_work" \
        "$dataset" "$label" "$seed" "$ROOT/runs/rf_repro/${dataset}_${label}_seed$seed.json" \
        || echo "FAILED $dataset $label seed $seed"
      "$PY" -I "$ROOT/scripts/run_released_rf.py" "$LOCAL/reference/ptbxl_feature_benchmark/code" "$LOCAL/rf_work" \
        "$dataset" "$label" "$seed" "$ROOT/runs/rf_depth/depth10/${dataset}_${label}_seed$seed.json" 10 \
        || echo "FAILED $dataset $label seed $seed depth 10"
    done
  done
done
