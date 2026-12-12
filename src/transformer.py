"""A small 1D Transformer for the same 2.5-s windows as the CNNs.

Each 0.25-s patch of all 12 leads becomes one token (10 tokens per window), with a learned position
embedding. A pre-norm encoder follows, and the CNNs' head (concat pooling over tokens, two linear layers)
reads its output. Width and depth are set so the parameter count is close to xresnet1d101's 1.88 million.
"""
import torch
from torch import nn

from models import init_weights, make_head


class PatchTransformer(nn.Module):
    def __init__(self, num_classes, input_channels=12, patch=25, tokens=10, width=128, depth=9, heads=8,
                 dropout=0.1):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, width, patch, stride=patch)
        self.position = nn.Parameter(torch.randn(1, tokens, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.head = make_head(width, num_classes)
        self.head.apply(init_weights)

    def forward(self, x):
        tokens = self.embed(x).transpose(1, 2) + self.position
        return self.head(self.encoder(tokens).transpose(1, 2))
