"""Fusion model: xresnet1d101 whose head also receives the record's PTB-XL+ features.

The features of all three sets are appended to the pooled CNN output, before the head's first batch norm.
They are prepared as for logistic regression: clipped, gaps filled with training medians and flagged, and
standardised, all fitted on the training records. Only records with features are used.
"""
import dataclasses
from pathlib import Path

import numpy as np
import torch
from torch import nn

from features import UNION, load_tables, lr_design
from models import ConcatPool1d, XResNet1d, init_weights

FEATURE_DIR = Path(__file__).resolve().parent.parent / "data/ptbxl_plus_v1.0.1/features"


class Fusion(nn.Module):
    def __init__(self, num_classes, n_features, hidden=128, dropout=0.5):
        super().__init__()
        cnn = XResNet1d(num_classes=num_classes)
        self.body = nn.Sequential(*list(cnn)[:-1], ConcatPool1d(), nn.Flatten())
        width = 2 * 256 + n_features
        self.head = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Dropout(dropout / 2),
            nn.Linear(width, hidden),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.apply(init_weights)

    def forward(self, x, features):
        return self.head(torch.cat([self.body(x), features], dim=1))


def with_features(data):
    """The task data restricted to records with features, and the prepared features of each split."""
    table = load_tables(FEATURE_DIR)[UNION]
    keep = {split: np.isin(getattr(data, f"ids_{split}"), table.index) for split in ("train", "val", "test")}
    data = dataclasses.replace(data, **{f"{name}_{split}": getattr(data, f"{name}_{split}")[keep[split]]
                                        for split in keep for name in ("X", "y", "ids")})
    raw = [table.reindex(getattr(data, f"ids_{split}")).to_numpy(dtype=np.float32) for split in keep]
    return data, lr_design(*raw)
