#!/usr/bin/env bash
# The released PTB-XL+ Random Forest benchmark: 3 feature sets, 6 label classes. Finished runs are skipped.
set -u
ROOT=${CBIO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
LOCAL=${CBIO_LOCAL:-$ROOT/local}
PY=${PY:-$ROOT/.venv/bin/python}
export RF_JOBS=${RF_JOBS:-8}
export OMP_NUM_THREADS=1
for label in label_diag_superclass label_rhythm label_form label_diag_subclass label_diag label_all; do
  for dataset in unig 12sl ecgdeli; do
    "$PY" -I "$ROOT/scripts/run_released_rf.py" "$LOCAL/reference/ptbxl_feature_benchmark/code" "$LOCAL/rf_work" \
      "$dataset" "$label" 0 "$ROOT/runs/rf_repro/${dataset}_${label}_seed0.json" || echo "FAILED $dataset $label"
  done
done
