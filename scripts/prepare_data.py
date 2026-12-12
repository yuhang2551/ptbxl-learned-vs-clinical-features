"""Read the 100 Hz or 500 Hz PTB-XL records into one float32 array, in the order of ptbxl_database.csv.

Input is an unpacked PTB-XL folder on a local disk. The 43,000 small
record files stay there; only the single array and the metadata are kept.

Usage: prepare_data.py UNPACKED_DIR OUTPUT_NPY [HZ]    (HZ: 100, the default, or 500)
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FILENAMES = {100: "filename_lr", 500: "filename_hr"}


def read_record(path, samples):
    signal, meta = wfdb.rdsamp(str(path))
    if [name.upper() for name in meta["sig_name"]] != LEADS or signal.shape != (samples, 12):
        raise ValueError(f"unexpected record layout in {path}: {meta['sig_name']} {signal.shape}")
    return signal.astype(np.float32)


def main():
    root, output = Path(sys.argv[1]), Path(sys.argv[2])
    hz = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    records = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    paths = [root / name for name in records[FILENAMES[hz]]]
    with ThreadPoolExecutor(8) as pool:
        signals = list(pool.map(partial(read_record, samples=10 * hz), paths))
    array = np.stack(signals)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp.npy")
    np.save(tmp, array)
    tmp.rename(output)
    print(f"{output}: {array.shape}, {array.dtype}, {array.nbytes / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
