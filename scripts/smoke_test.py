"""Checks that need no ECG data: metrics against scikit-learn, crops, model shapes and GPU speed."""
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import bootstrap_indices, bootstrap_macro_auc  # noqa: E402
from models import build_model  # noqa: E402
from train import random_crops  # noqa: E402


def check_metrics():
    rng = np.random.default_rng(0)
    y = rng.random((500, 4)) < 0.1
    score = np.round(rng.random((500, 4)), 2)  # rounded so that ties occur
    idx = bootstrap_indices(y, 50, seed=1)
    fast = bootstrap_macro_auc(y, score, idx)
    slow = np.array([roc_auc_score(y[i], score[i], average="macro") for i in idx])
    assert np.allclose(fast, slow), np.abs(fast - slow).max()
    print("bootstrap macro-AUC matches scikit-learn, max diff", np.abs(fast - slow).max())


def check_crops():
    x = torch.arange(1000.0).repeat(64, 12, 1).cuda()
    crops = random_crops(x, 250)
    assert crops.shape == (64, 12, 250)
    assert torch.all(crops[:, :, 1:] - crops[:, :, :-1] == 1)
    assert crops[:, 0, 0].max() <= 749
    print("crops are contiguous, starts in range")


def check_models():
    for name in ("xresnet1d101", "inception1d"):
        model = build_model(name, 71).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        x, y = torch.randn(128, 12, 250).cuda(), torch.rand(128, 71).round().cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for step in range(40):
            if step == 10:
                torch.cuda.synchronize()
                start = time.time()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        per_second = 30 / (time.time() - start)
        print(f"{name}: {n_params} params, {per_second:.1f} steps/s, "
              f"about {136 * 50 / per_second / 60:.1f} min for 50 epochs of the all-statements task")
        del model, optimizer


if __name__ == "__main__":
    print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
          "| numpy", np.__version__, "| sklearn", sklearn.__version__)
    torch.backends.cudnn.benchmark = True
    check_metrics()
    check_crops()
    check_models()
