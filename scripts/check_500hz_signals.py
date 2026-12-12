"""Check the 500 Hz signal array before training on it.

1. Every value is finite.
2. The standardisation fitted on the all-statements training records matches the scaler shipped in the
   official output/exp0, which came from a 500 Hz run (it has seen 17,441 x 5,000 x 12 samples).
3. Each 500 Hz record matches the 100 Hz record in the same row: reduced to 100 Hz, it should correlate
   with that record near 1, and with the record in the next row near 0.

Usage: check_500hz_signals.py OFFICIAL_REPO_DIR OUTPUT_JSON
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from data import load_metadata, load_task  # noqa: E402
from verify_official import load_pickle  # noqa: E402

DATA_DIR = ROOT / "data/ptbxl_v1.0.1"
PROCESSED = Path(os.environ.get("CBIO_LOCAL", ROOT / "local")) / "processed"


def correlation(a, b):
    """Pearson correlation of each pair of rows, over all leads and samples."""
    a = a.reshape(len(a), -1).astype(np.float64)
    b = b.reshape(len(b), -1).astype(np.float64)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def summary(values):
    values = values[np.isfinite(values)]
    return {"n": len(values), "min": round(float(values.min()), 4),
            "p01": round(float(np.quantile(values, 0.01)), 4), "median": round(float(np.median(values)), 4),
            "p99": round(float(np.quantile(values, 0.99)), 4)}


def main():
    repo, output = Path(sys.argv[1]), Path(sys.argv[2])
    hz500 = np.load(PROCESSED / "ptbxl_v1.0.1_500hz.npy", mmap_mode="r")
    hz100 = np.load(PROCESSED / "ptbxl_v1.0.1_100hz.npy", mmap_mode="r")
    report = {"shape": list(hz500.shape), "dtype": str(hz500.dtype)}

    finite, block, fifth, shifted = True, [], [], []
    for start in range(0, len(hz500), 1000):
        a = np.asarray(hz500[start:start + 1000])
        b = np.asarray(hz100[start:start + 1000])
        finite &= bool(np.isfinite(a).all())
        reduced = a.reshape(len(a), 1000, 5, 12).mean(axis=2)
        block.append(correlation(reduced, b))
        fifth.append(correlation(a[:, ::5], b))
        shifted.append(correlation(reduced[1:], b[:-1]))
    report["finite"] = finite
    report["same_row_block_mean"] = summary(np.concatenate(block))
    report["same_row_every_fifth"] = summary(np.concatenate(fifth))
    report["next_row"] = summary(np.concatenate(shifted))
    # Records where the two releases disagree; narrow pacing spikes survive only at 500 Hz.
    low = np.concatenate(fifth) < 0.9
    pacemaker = load_metadata(DATA_DIR)[0]["pacemaker"].notna().to_numpy()
    report["every_fifth_below_0.9"] = {"records": int(low.sum()),
                                       "pacemaker_share": round(float(pacemaker[low].mean()), 3),
                                       "pacemaker_share_overall": round(float(pacemaker.mean()), 3)}

    data = load_task(DATA_DIR, PROCESSED / "ptbxl_v1.0.1_500hz.npy", "all")
    scaler = load_pickle(repo / "output/exp0/data/standard_scaler.pkl")
    report["standardisation"] = {
        "official_mean": float(np.ravel(scaler.mean_)[0]), "ours_mean": data.mean,
        "official_std": float(np.ravel(scaler.scale_)[0]), "ours_std": data.std,
        "official_samples_seen": int(np.ravel(scaler.n_samples_seen_)[0]),
        "ours_samples": int(np.prod(data.X_train.shape)),
    }
    output.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
