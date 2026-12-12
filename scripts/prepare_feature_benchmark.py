"""Build the label files that the released PTB-XL+ benchmark code reads.

The release expects data/ptb_xl_fs100/{df.pkl,lbl_itos.pkl} from its preprocessing notebook,
which also resamples every ECG. Only the labels and folds matter here, so this script
recreates those two files with the notebook's rules: PTB-XL v1.0.1 and min_cnt=0.

Usage: prepare_feature_benchmark.py PTBXL_METADATA_DIR WORK_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_metadata  # noqa: E402

CATEGORIES = ["label_all", "label_diag", "label_form", "label_rhythm", "label_diag_subclass", "label_diag_superclass"]


def main():
    metadata_dir, work = Path(sys.argv[1]), Path(sys.argv[2])
    df, statements = load_metadata(metadata_dir)
    diag = statements[statements["diagnostic"] > 0]
    form = statements[statements["form"] > 0]
    rhythm = statements[statements["rhythm"] > 0]
    to_class = diag["diagnostic_class"].dropna().to_dict()
    to_subclass = diag["diagnostic_subclass"].dropna().to_dict()

    df["label_all"] = df["scp_codes"].apply(lambda c: list(c))
    df["label_diag"] = df["scp_codes"].apply(lambda c: [y for y in c if y in diag.index])
    df["label_form"] = df["scp_codes"].apply(lambda c: [y for y in c if y in form.index])
    df["label_rhythm"] = df["scp_codes"].apply(lambda c: [y for y in c if y in rhythm.index])
    df["label_diag_subclass"] = df["label_diag"].apply(lambda c: [to_subclass[y] for y in c if y in to_subclass])
    df["label_diag_superclass"] = df["label_diag"].apply(lambda c: [to_class[y] for y in c if y in to_class])

    lbl_itos = {}
    for category in CATEGORIES:
        classes = sorted({y for labels in df[category] for y in labels})
        stoi = {c: i for i, c in enumerate(classes)}
        lbl_itos[category] = np.array(classes)
        df[category + "_filtered_numeric"] = df[category].apply(lambda c: [stoi[y] for y in c])

    target = work / "data/ptb_xl_fs100"
    target.mkdir(parents=True, exist_ok=True)
    keep = ["strat_fold"] + [c + "_filtered_numeric" for c in CATEGORIES]
    df[keep].to_pickle(target / "df.pkl")
    pd.to_pickle(lbl_itos, target / "lbl_itos.pkl")
    print({k: len(v) for k, v in lbl_itos.items()})


if __name__ == "__main__":
    main()
