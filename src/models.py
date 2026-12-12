"""xresnet1d101 and inception1d in plain PyTorch.

The block definitions follow the official PTB-XL benchmark code
(helme/ecg_ptbxl_benchmarking, GPL-3.0) without its fastai v1 dependency.
Layer order and module names match the official modules, so the released
weights load directly (see scripts/verify_official.py).
"""
import torch
from torch import nn


class ConcatPool1d(nn.Module):
    """Global max and average pooling, concatenated, max first as in the official code."""

    def __init__(self):
        super().__init__()
        self.mp = nn.AdaptiveMaxPool1d(1)
        self.ap = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        return torch.cat([self.mp(x), self.ap(x)], dim=1)


def make_head(in_channels, num_classes, hidden=128, dropout=0.5):
    """Concat pooling, then BN-dropout-linear twice; the first dropout is half the second."""
    return nn.Sequential(
        ConcatPool1d(),
        nn.Flatten(),
        nn.BatchNorm1d(2 * in_channels),
        nn.Dropout(dropout / 2),
        nn.Linear(2 * in_channels, hidden),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(hidden),
        nn.Dropout(dropout),
        nn.Linear(hidden, num_classes),
    )


def conv_layer(ni, nf, ks, stride=1, act=True):
    """Conv1d, BatchNorm, then ReLU if `act`."""
    layers = [
        nn.Conv1d(ni, nf, ks, stride=stride, padding=(ks - 1) // 2, bias=False),
        nn.BatchNorm1d(nf),
    ]
    if act:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    """Bottleneck residual block with an average-pooled shortcut when downsampling."""

    def __init__(self, ni, nf, stride, ks, expansion=4):
        super().__init__()
        n_in, n_out = ni * expansion, nf * expansion
        self.convs = nn.Sequential(
            conv_layer(n_in, nf, 1),
            conv_layer(nf, nf, ks, stride=stride),
            conv_layer(nf, n_out, 1, act=False),
        )
        idpath = []
        if stride != 1:
            idpath.append(nn.AvgPool1d(2, ceil_mode=True))
        if n_in != n_out:
            idpath.append(conv_layer(n_in, n_out, 1, act=False))
        self.idpath = nn.Sequential(*idpath)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idpath(x))


class XResNet1d(nn.Sequential):
    """1D xresnet: a three-layer stem, four residual stages, the shared head."""

    def __init__(self, layers=(3, 4, 23, 3), input_channels=12, num_classes=71, ks=5, ks_stem=5,
                 hidden=128, dropout=0.5):
        stem = [
            conv_layer(input_channels, 32, ks_stem, stride=2),
            conv_layer(32, 32, ks_stem),
            conv_layer(32, 64, ks_stem),
        ]
        stages = []
        for i, n_blocks in enumerate(layers):
            first_in = 16 if i == 0 else 64
            first_stride = 1 if i == 0 else 2
            stages.append(nn.Sequential(*[
                ResBlock(first_in if j == 0 else 64, 64, first_stride if j == 0 else 1, ks)
                for j in range(n_blocks)
            ]))
        super().__init__(
            *stem,
            nn.MaxPool1d(3, stride=2, padding=1),
            *stages,
            make_head(256, num_classes, hidden, dropout),
        )


def conv1d(ni, nf, ks):
    return nn.Conv1d(ni, nf, ks, padding=(ks - 1) // 2, bias=False)


class InceptionBlock1d(nn.Module):
    def __init__(self, ni, nb_filters, kss, bottleneck_size):
        super().__init__()
        self.bottleneck = conv1d(ni, bottleneck_size, 1)
        self.convs = nn.ModuleList([conv1d(bottleneck_size, nb_filters, ks) for ks in kss])
        self.conv_bottle = nn.Sequential(nn.MaxPool1d(3, 1, padding=1), conv1d(ni, nb_filters, 1))
        self.bn_relu = nn.Sequential(nn.BatchNorm1d((len(kss) + 1) * nb_filters), nn.ReLU())

    def forward(self, x):
        bottled = self.bottleneck(x)
        return self.bn_relu(torch.cat([c(bottled) for c in self.convs] + [self.conv_bottle(x)], dim=1))


class Shortcut1d(nn.Module):
    def __init__(self, ni, nf):
        super().__init__()
        self.act_fn = nn.ReLU(True)
        self.conv = conv1d(ni, nf, 1)
        self.bn = nn.BatchNorm1d(nf)

    def forward(self, inp, out):
        return self.act_fn(out + self.bn(self.conv(inp)))


class InceptionBackbone(nn.Module):
    def __init__(self, input_channels, kss, depth, bottleneck_size, nb_filters):
        super().__init__()
        self.depth = depth
        n_out = (len(kss) + 1) * nb_filters
        self.im = nn.ModuleList([
            InceptionBlock1d(input_channels if d == 0 else n_out, nb_filters, kss, bottleneck_size)
            for d in range(depth)
        ])
        self.sk = nn.ModuleList([
            Shortcut1d(input_channels if d == 0 else n_out, n_out) for d in range(depth // 3)
        ])

    def forward(self, x):
        res = x
        for d in range(self.depth):
            x = self.im[d](x)
            if d % 3 == 2:
                x = self.sk[d // 3](res, x)
                res = x.clone()
        return x


class Inception1d(nn.Module):
    """InceptionTime with kernels 39, 19, 9 and a shortcut every three blocks."""

    def __init__(self, input_channels=12, num_classes=71, kss=(39, 19, 9), depth=6, bottleneck_size=32,
                 nb_filters=32, hidden=128, dropout=0.5):
        super().__init__()
        n_out = (len(kss) + 1) * nb_filters
        self.layers = nn.Sequential(
            InceptionBackbone(input_channels, kss, depth, bottleneck_size, nb_filters),
            make_head(n_out, num_classes, hidden, dropout),
        )

    def forward(self, x):
        return self.layers(x)


def init_weights(m):
    """The official `weight_init`. It also resets the zero-initialised BN of each residual block."""
    if isinstance(m, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def build_model(name, num_classes, input_channels=12, kernel_scale=1):
    """`kernel_scale` multiplies the kernel sizes the official code exposes; 1x1 convolutions and pooling stay."""
    if kernel_scale % 2 == 0:
        raise ValueError("kernel_scale must be odd, so that padding keeps the sequence length")
    if name == "xresnet1d101":
        model = XResNet1d(input_channels=input_channels, num_classes=num_classes, ks=5 * kernel_scale,
                          ks_stem=5 * kernel_scale)
    elif name == "inception1d":
        model = Inception1d(input_channels=input_channels, num_classes=num_classes,
                            kss=tuple(k * kernel_scale for k in (39, 19, 9)))
    else:
        raise ValueError(f"unknown model {name}")
    model.apply(init_weights)
    return model
