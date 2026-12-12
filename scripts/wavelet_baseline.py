"""The paper's Wavelet + shallow NN baseline, re-created in PyTorch for all six tasks.

Features: a level-5 wavelet decomposition of each standardised lead, with 12 statistics per
coefficient band, so 864 features per ECG. The official code uses db6 although the paper says
db4; this script follows the code by default and takes the wavelet as an option.

Classifier as in the official Keras model: 128 ReLU units, dropout 0.25, sigmoid outputs,
Adamax (the Keras 2.4 default rate 0.001), batch size 128, 30 epochs, keeping the epoch with
the lowest fold 9 loss.

Usage: wavelet_baseline.py [--wavelet db6] [--seeds 0 1 2] [--jobs 6]
"""
import argparse
import copy
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pywt
import scipy.stats
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data import TASKS, load_task  # noqa: E402
from metrics import macro_auc  # noqa: E402

DATA_DIR = ROOT / "data/ptbxl_v1.0.1"
SIGNALS = str(Path(os.environ.get("CBIO_LOCAL", ROOT / "local")) / "processed/ptbxl_v1.0.1_100hz.npy")


def band_features(c):
    _, counts = np.unique(c, return_counts=True)
    entropy = scipy.stats.entropy(counts / len(c))
    zero_crossings = np.count_nonzero(np.diff(c > 0))
    mean_crossings = np.count_nonzero(np.diff(c > c.mean()))
    q5, q25, q75, q95, median = np.percentile(c, [5, 25, 75, 95, 50])
    # The official "rms" is the mean of sqrt(c^2), which is the mean absolute value.
    return [entropy, zero_crossings, mean_crossings, q5, q25, q75, q95, median,
            c.mean(), c.std(), c.var(), np.abs(c).mean()]


def ecg_features(args):
    signal, wavelet = args  # (leads, samples)
    features = []
    for lead in signal:
        for band in pywt.wavedec(lead, wavelet=wavelet, level=5):
            features += band_features(band)
    return features


def extract(X, wavelet, pool):
    return np.array(pool.map(ecg_features, [(x, wavelet) for x in X], chunksize=64), dtype=np.float32)


def fit_classifier(XF_train, y_train, XF_val, y_val, seed, device):
    torch.manual_seed(seed)
    mean, std = XF_train.mean(0), XF_train.std(0)
    std[std == 0] = 1.0
    to_tensor = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    x_tr, x_va = to_tensor((XF_train - mean) / std), to_tensor((XF_val - mean) / std)
    y_tr, y_va = to_tensor(y_train), to_tensor(y_val)

    model = nn.Sequential(nn.Linear(x_tr.shape[1], 128), nn.ReLU(), nn.Dropout(0.25),
                          nn.Linear(128, y_tr.shape[1])).to(device)
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adamax(model.parameters(), lr=1e-3, eps=1e-7)
    loss_fn = nn.functional.binary_cross_entropy_with_logits

    best_loss, best_state = float("inf"), None
    for _ in range(30):
        model.train()
        order = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va), y_va))
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()

    def predict(XF):
        with torch.no_grad():
            return torch.sigmoid(model(to_tensor((XF - mean) / std))).cpu().numpy()
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wavelet", default="db6")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda")
    out_root = ROOT / "runs/wavelet" / args.wavelet
    with Pool(args.jobs) as pool:
        for task in TASKS:
            if all((out_root / task / f"seed{s}" / "metrics.json").exists() for s in args.seeds):
                continue
            data = load_task(DATA_DIR, SIGNALS, task)
            XF_train = extract(data.X_train, args.wavelet, pool)
            XF_val = extract(data.X_val, args.wavelet, pool)
            XF_test = extract(data.X_test, args.wavelet, pool)
            for seed in args.seeds:
                out = out_root / task / f"seed{seed}"
                if (out / "metrics.json").exists():
                    continue
                predict = fit_classifier(XF_train, data.y_train, XF_val, data.y_val, seed, device)
                pred_test = predict(XF_test)
                out.mkdir(parents=True, exist_ok=True)
                np.save(out / "pred_test.npy", pred_test)
                metrics = {"task": task, "seed": seed, "wavelet": args.wavelet,
                           "macro_auc_val": macro_auc(data.y_val, predict(XF_val)),
                           "macro_auc_test": macro_auc(data.y_test, pred_test)}
                (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
                print(metrics, flush=True)


if __name__ == "__main__":
    main()
