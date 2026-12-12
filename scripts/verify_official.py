"""Check this code against the artefacts in the official repository (all-statements task only).

The repository ships the authors' xresnet1d101 weights and predictions under
output/exp0. If our data pipeline, model and test-time windowing match theirs,
then their weights in our code must give back their predictions.

Those files are pickles from a downloaded repository, so they are read with an
allow-list unpickler (scikit-learn objects become plain attribute holders) and
torch.load(weights_only=True).

Usage: verify_official.py OFFICIAL_REPO_DIR OUTPUT_JSON
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
from data import load_task  # noqa: E402
from metrics import bootstrap_indices, bootstrap_macro_auc, interval, macro_auc  # noqa: E402
from models import build_model  # noqa: E402
from train import predict  # noqa: E402

DATA_DIR = str(SRC.parent / "data/ptbxl_v1.0.1")
SIGNALS = str(Path(os.environ.get("CBIO_LOCAL", SRC.parent / "local")) / "processed/ptbxl_v1.0.1_100hz.npy")


class Stub:
    """Stands in for any scikit-learn class; keeps only the pickled attributes."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        import _codecs
        import copyreg
        real = {
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): _codecs.encode,
            ("copyreg", "_reconstructor"): copyreg._reconstructor,
            ("builtins", "object"): object,
        }
        if (module, name) in real:
            return real[(module, name)]
        if module.startswith("sklearn."):
            return Stub
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_pickle(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f, encoding="latin1").load()


def main():
    repo, output = Path(sys.argv[1]), Path(sys.argv[2])
    exp = repo / "output/exp0"
    run = exp / "models/fastai_xresnet1d101"
    report = {}

    data = load_task(DATA_DIR, SIGNALS, "all")
    y_train = load_pickle(exp / "data/y_train.npy")
    y_val = load_pickle(exp / "data/y_val.npy")
    y_test = load_pickle(exp / "data/y_test.npy")
    mlb = load_pickle(exp / "data/mlb.pkl")
    scaler = load_pickle(exp / "data/standard_scaler.pkl")

    report["labels"] = {
        "same_class_order": [str(c) for c in mlb.classes_] == data.classes,
        "n_labels": len(data.classes),
        "y_train_equal": bool(np.array_equal(y_train, data.y_train)),
        "y_val_equal": bool(np.array_equal(y_val, data.y_val)),
        "y_test_equal": bool(np.array_equal(y_test, data.y_test)),
        "shapes": [y_train.shape, y_val.shape, y_test.shape],
    }
    report["standardisation"] = {
        "official_mean": float(np.ravel(scaler.mean_)[0]), "ours_mean": data.mean,
        "official_std": float(np.ravel(scaler.scale_)[0]), "ours_std": data.std,
    }

    official_pred = load_pickle(run / "y_test_pred.npy")
    official_ids = np.array([np.asarray(i, dtype=np.int64) for i in load_pickle(exp / "test_bootstrap_ids.npy")])
    values = bootstrap_macro_auc(y_test, official_pred, official_ids)
    report["evaluation"] = {
        "shipped_te_results": (run / "results/te_results.csv").read_text(),
        "n_shipped_resamples": len(official_ids),
        "our_point": macro_auc(y_test, official_pred),
        "our_mean_on_shipped_resamples": float(values.mean()),
        "our_q05_on_shipped_resamples": float(np.quantile(values, 0.05)),
        "our_q95_on_shipped_resamples": float(np.quantile(values, 0.95)),
    }
    fresh = bootstrap_macro_auc(y_test, official_pred, bootstrap_indices(y_test, 1000, seed=0))
    report["evaluation"]["fresh_1000_interval_90"] = interval(fresh, 0.90)
    report["evaluation"]["fresh_1000_interval_95"] = interval(fresh, 0.95)

    # The checkpoint also holds fastai's optimizer state, which needs these numpy types.
    safe = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), (np.dtype, "numpy.dtype"),
            np.dtypes.Float64DType]
    with torch.serialization.safe_globals(safe):
        checkpoint = torch.load(run / "models/fastai_xresnet1d101.pth", map_location="cpu", weights_only=True)
    state = {k: v for k, v in checkpoint["model"].items() if ".convpath." not in k}
    model = build_model("xresnet1d101", len(data.classes))
    missing, unexpected = model.load_state_dict(state, strict=False)
    device = torch.device("cuda")
    pred = predict(model.to(device), data.X_test, device)
    report["model"] = {
        "missing_keys": list(missing), "unexpected_keys": list(unexpected),
        "n_params": sum(p.numel() for p in model.parameters()),
        "macro_auc_of_official_weights_in_our_code": macro_auc(y_test, pred),
        "max_abs_diff_to_official_predictions": float(np.abs(pred - official_pred).max()),
        "mean_abs_diff_to_official_predictions": float(np.abs(pred - official_pred).mean()),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
