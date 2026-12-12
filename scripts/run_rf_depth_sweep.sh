#!/usr/bin/env bash
# The released Random Forest at several values of its --rf_max_depth option. Finished runs are skipped.
set -u
ROOT=${CBIO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
LOCAL=${CBIO_LOCAL:-$ROOT/local}
PY=${PY:-$ROOT/.venv/bin/python}
export RF_JOBS=${RF_JOBS:-5}
export OMP_NUM_THREADS=1
for depth in 10 20 5 15 30; do
  for label in label_all label_rhythm label_form label_diag label_diag_subclass label_diag_superclass; do
    for dataset in unig 12sl ecgdeli; do
      "$PY" -I "$ROOT/scripts/run_released_rf.py" "$LOCAL/reference/ptbxl_feature_benchmark/code" "$LOCAL/rf_work" \
        "$dataset" "$label" 0 "$ROOT/runs/rf_depth/depth$depth/${dataset}_${label}_seed0.json" "$depth" \
        || echo "FAILED $dataset $label depth $depth"
    done
  done
done
