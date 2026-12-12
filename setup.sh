#!/usr/bin/env bash
# Prepare a machine for this repository: the Python environment, the metadata and features from the
# PhysioNet archives, one signal array per sampling rate, and the official benchmark code.
# Safe to rerun: every finished step is skipped, and nothing that exists is overwritten.
#
# Run scripts/download_data.sh first; it puts the archives in data/raw/.
#
# Settings (environment variable, default):
#   CBIO_LOCAL       ./local                                   fast disk for the signal arrays (about 6.3 GB) and reference code
#   VENV             ./.venv                                   Python environment
#   PYTHON           python3                                   interpreter that creates the environment
#   TORCH_INDEX_URL  https://download.pytorch.org/whl/cu128    PyTorch wheel index; use the one that matches your CUDA
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOCAL=${CBIO_LOCAL:-$ROOT/local}
VENV=${VENV:-$ROOT/.venv}
PYTHON=${PYTHON:-python3}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}
RAW=$ROOT/data/raw
PTBXL=ptb-xl-a-large-publicly-available-electrocardiography-dataset
PLUS=ptb-xl-a-comprehensive-electrocardiographic-feature-dataset-1.0.1

need() {
  if [ ! -f "$1" ]; then
    echo "Missing $1" >&2
    echo "Download the PhysioNet archives first: bash scripts/download_data.sh" >&2
    exit 1
  fi
}

# 1. Python environment
if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating the Python environment in $VENV"
  "$PYTHON" -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch --index-url "$TORCH_INDEX_URL"
  "$VENV/bin/pip" install -q -r "$ROOT/requirements.txt"
fi

# 2. PTB-XL metadata (v1.0.1 for training, v1.0.3 for the label check) and the PTB-XL+ features
for version in 1.0.1 1.0.3; do
  out=$ROOT/data/ptbxl_v$version
  if [ ! -f "$out/ptbxl_database.csv" ] || [ ! -f "$out/scp_statements.csv" ]; then
    need "$RAW/ptb-xl-$version.zip"
    mkdir -p "$out"
    unzip -q -j -n "$RAW/ptb-xl-$version.zip" \
      "$PTBXL-$version/ptbxl_database.csv" "$PTBXL-$version/scp_statements.csv" -d "$out"
    echo "Extracted PTB-XL v$version metadata to $out"
  fi
done
features=$ROOT/data/ptbxl_plus_v1.0.1/features
if [ ! -f "$features/unig_features.csv" ] || [ ! -f "$features/12sl_features.csv" ] || [ ! -f "$features/ecgdeli_features.csv" ]; then
  need "$RAW/ptb-xl-plus-1.0.1.zip"
  mkdir -p "$features"
  unzip -q -j -n "$RAW/ptb-xl-plus-1.0.1.zip" "$PLUS/features/*_features.csv" "$PLUS/features/feature_description.csv" -d "$features"
  echo "Extracted the PTB-XL+ features to $features"
fi

# 3. One float32 array per sampling rate (100 Hz: 1.0 GB, 500 Hz: 5.2 GB). The unpacked records are removed afterwards.
mkdir -p "$LOCAL/processed"
for hz in 100 500; do
  array=$LOCAL/processed/ptbxl_v1.0.1_${hz}hz.npy
  if [ ! -f "$array" ]; then
    need "$RAW/ptb-xl-1.0.1.zip"
    unpacked=$LOCAL/unpacked_$hz
    rm -rf "$unpacked"
    unzip -q "$RAW/ptb-xl-1.0.1.zip" "$PTBXL-1.0.1/records$hz/*" "$PTBXL-1.0.1/ptbxl_database.csv" -d "$unpacked"
    "$VENV/bin/python" "$ROOT/scripts/prepare_data.py" "$unpacked/$PTBXL-1.0.1" "$array" "$hz"
    rm -rf "$unpacked"
  fi
done

# 4. The official benchmark code, with the authors' shipped run (used by scripts/verify_official.py)
if [ ! -d "$LOCAL/reference/official" ]; then
  mkdir -p "$LOCAL/reference"
  git clone --depth 1 https://github.com/helme/ecg_ptbxl_benchmarking.git "$LOCAL/reference/official"
fi

if [ ! -d "$LOCAL/reference/ptbxl_feature_benchmark/code/feature_utils" ]; then
  echo "Optional, only for the released Random Forest benchmark (scripts/run_rf_*.sh): unpack ptbxl_feature_benchmark"
  echo "v1.0.0 from Zenodo (doi:10.5281/zenodo.7817567) so that $LOCAL/reference/ptbxl_feature_benchmark/code/feature_utils exists."
fi
echo "ready"
