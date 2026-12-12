"""Train one network on one PTB-XL task with the official CNN recipe and save its predictions.

Recipe: binary cross-entropy, AdamW (wd 0.01, betas 0.9/0.99), one-cycle schedule
(peak lr 0.01, 30% warm-up, momentum cycled 0.95 to 0.85), 50 epochs, batch size
128, random 2.5-s crops, no early stopping. Test time: 2.5-s windows with 50%
overlap, combined by the element-wise maximum. With --hz 500 the model reads the
500 Hz records and the windows stay 2.5 s long (1,250 samples), as in the official
code, which sets its window lengths from the sampling rate. --window sets another
window length; a 10-s window is the whole record.

Besides the two CNNs, --model takes the fusion model (fusion.py) and the
Transformer (transformer.py), which use the same recipe and windows.

A finished run is a directory holding metrics.json. Each run is written to a
temporary directory and renamed at the end, so an interrupted run leaves nothing
behind and rerunning the same command skips finished work.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import LEAD_SETS, TASKS, load_task
from fusion import Fusion, with_features
from metrics import macro_auc
from models import build_model
from transformer import PatchTransformer

ROOT = Path(__file__).resolve().parent.parent
# Fast disk for the signal arrays; see setup.sh.
LOCAL = Path(os.environ.get("CBIO_LOCAL", ROOT / "local"))
CROP = 250  # 2.5 s at 100 Hz, the default window; --hz and --window change it
STRIDE = 125


def random_crops(x, length):
    """One random window per record. The start is uniform on 0..T-length-1, as in the official code;
    a window as long as the record starts at 0."""
    n, leads, samples = x.shape
    starts = torch.randint(0, max(samples - length, 1), (n,), device=x.device)
    index = starts[:, None] + torch.arange(length, device=x.device)[None, :]
    return x.gather(2, index[:, None, :].expand(-1, leads, -1))


@torch.no_grad()
def predict(model, x, device, batch_size=512, crop=CROP, stride=STRIDE, features=None):
    """Sigmoid outputs, maximised over the overlapping test windows of each record."""
    model.eval()
    starts = range(0, x.shape[-1] - crop + 1, stride)
    best = None
    for start in starts:
        window = x[:, :, start:start + crop]
        probs = []
        for i in range(0, len(window), batch_size):
            batch = torch.from_numpy(window[i:i + batch_size]).to(device)
            extra = () if features is None else (torch.from_numpy(features[i:i + batch_size]).to(device),)
            probs.append(torch.sigmoid(model(batch, *extra)).cpu())
        probs = torch.cat(probs)
        best = probs if best is None else torch.maximum(best, probs)
    return best.numpy()


def train(model, X, y, args, device, crop=CROP, features=None):
    steps_per_epoch = len(X) // args.batch_size  # the last partial batch is dropped
    total_steps = args.steps or steps_per_epoch * args.epochs
    print_every = max(10, total_steps // (10 * steps_per_epoch))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr / 25, betas=(0.95, 0.99), weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.3, anneal_strategy="cos",
        cycle_momentum=True, base_momentum=0.85, max_momentum=0.95, div_factor=25.0, final_div_factor=1e4,
    )
    x_all = torch.from_numpy(X).to(device)
    y_all = torch.from_numpy(y).to(device)
    f_all = None if features is None else torch.from_numpy(features).to(device)
    history = []
    done = 0
    while done < total_steps:
        model.train()
        order = torch.randperm(len(x_all), device=device)
        losses = []
        for step in range(min(steps_per_epoch, total_steps - done)):
            idx = order[step * args.batch_size:(step + 1) * args.batch_size]
            extra = () if f_all is None else (f_all[idx],)
            logits = model(random_crops(x_all[idx], crop), *extra)
            loss = F.binary_cross_entropy_with_logits(logits, y_all[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        done += len(losses)
        history.append(float(torch.stack(losses).mean()))
        if len(history) == 1 or len(history) % print_every == 0:
            print(f"epoch {len(history)}, step {done}/{total_steps}, train loss {history[-1]:.4f}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", choices=("xresnet1d101", "inception1d", "fusion", "transformer"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-dir", default=str(ROOT / "data/ptbxl_v1.0.1"))
    parser.add_argument("--hz", type=int, choices=(100, 500), default=100, help="sampling rate of the input")
    parser.add_argument("--signals", help="signal array; defaults to the processed array for --hz")
    parser.add_argument("--window", type=float, default=2.5, help="seconds per training crop and test window")
    parser.add_argument("--kernel-scale", type=int, default=1, help="multiply the CNN kernel sizes (odd)")
    parser.add_argument("--out", required=True, help="run directory; skipped if it already holds metrics.json")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--steps", type=int, help="total updates; replaces --epochs")
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the training patients")
    parser.add_argument("--repeat", type=int, default=0, help="which nested patient order to use")
    parser.add_argument("--leads", choices=LEAD_SETS, default="12")
    args = parser.parse_args()
    if args.kernel_scale != 1 and args.model not in ("xresnet1d101", "inception1d"):
        parser.error("--kernel-scale applies to xresnet1d101 and inception1d only")
    args.signals = args.signals or str(LOCAL / f"processed/ptbxl_v1.0.1_{args.hz}hz.npy")
    crop = round(args.window * args.hz)
    stride = crop // 2

    out = Path(args.out)
    if (out / "metrics.json").exists():
        print(f"skip finished run {out}")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    data = load_task(args.data_dir, args.signals, args.task, args.fraction, args.repeat, args.leads)
    features = (None, None, None)
    if args.model == "fusion":
        data, features = with_features(data)
        model = Fusion(len(data.classes), features[0].shape[1])
    elif args.model == "transformer":
        model = PatchTransformer(len(data.classes), data.X_train.shape[1], patch=args.hz // 4,
                                 tokens=round(args.window * 4))
    else:
        model = build_model(args.model, len(data.classes), input_channels=data.X_train.shape[1],
                            kernel_scale=args.kernel_scale)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.task}/{args.model}/seed{args.seed} at {args.hz} Hz, {args.window:g}-s windows: "
          f"{len(data.X_train)} train records, {len(data.classes)} labels, {n_params} parameters", flush=True)

    started = time.time()
    history = train(model, data.X_train, data.y_train, args, device, crop, features[0])
    train_seconds = time.time() - started

    pred_val = predict(model, data.X_val, device, crop=crop, stride=stride, features=features[1])
    pred_test = predict(model, data.X_test, device, crop=crop, stride=stride, features=features[2])

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(model.state_dict(), tmp / "model.pt")
    np.save(tmp / "pred_val.npy", pred_val)
    np.save(tmp / "pred_test.npy", pred_test)
    np.save(tmp / "ids_test.npy", data.ids_test)
    np.save(tmp / "ids_val.npy", data.ids_val)
    present = data.y_train.sum(axis=0) > 0
    metrics = {
        "task": args.task, "model": args.model, "seed": args.seed,
        "epochs": args.epochs, "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "wd": args.wd,
        "fraction": args.fraction, "repeat": args.repeat, "leads": args.leads, "hz": args.hz, "window": args.window,
        "kernel_scale": args.kernel_scale,
        "n_train": len(data.X_train), "n_val": len(data.X_val), "n_test": len(data.X_test),
        "n_labels": len(data.classes), "n_params": n_params,
        "n_features": None if features[0] is None else int(features[0].shape[1]),
        "mean": data.mean, "std": data.std, "classes": data.classes,
        "macro_auc_val": macro_auc(data.y_val, pred_val),
        "macro_auc_test": macro_auc(data.y_test, pred_test),
        "labels_in_train": int(present.sum()),
        "macro_auc_val_labels_in_train": macro_auc(data.y_val[:, present], pred_val[:, present]),
        "train_seconds": round(train_seconds, 1),
        "train_loss": [round(v, 5) for v in history],
        "torch": torch.__version__,
    }
    with open(tmp / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"done: val {metrics['macro_auc_val']:.4f} test {metrics['macro_auc_test']:.4f} "
          f"in {train_seconds / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
