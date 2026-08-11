"""U-Net and Attention U-Net, written out rather than imported.

WHAT THE SKIP CONNECTIONS DO (the standard interview question)
--------------------------------------------------------------
The encoder downsamples 4x, so by the bottleneck a 96x96 image is 6x6. That
bottleneck knows *what* is in the image but has lost *where* to within ~16
pixels. Segmentation needs both. The skip connections concatenate the encoder's
high-resolution feature maps — which still have precise spatial detail but weak
semantics — onto the decoder's upsampled feature maps, which have strong
semantics and no detail. The decoder then has both at every scale.

Remove them and you get a blurry, roughly-correct blob: the classic ablation,
and it is included in `train.py --ablate-skips` because saying it is different
from showing it.

Secondary effect: they shorten the gradient path from loss to early encoder
layers, which is why U-Nets train stably from scratch on a few hundred images.

ATTENTION U-NET
---------------
The plain skip connection pastes the *whole* encoder feature map across,
including everything irrelevant — chest wall, lung, noise. The attention gate
computes a spatial map alpha in [0,1] from the encoder features (x) and the
decoder's coarser but semantically richer features (g), and passes x * alpha
instead. In effect the decoder tells the skip connection which regions to keep.

The published benefit is largest on small foreground structures against a large
irrelevant background, which is exactly this problem. Whether it materialises
here is measured, not assumed — see the README.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """(conv -> BN -> ReLU) x 2, with optional dropout for MC-Dropout.

    BatchNorm rather than GroupNorm because batch size here is 16; below ~8,
    BN's batch statistics get noisy and GroupNorm is the better choice. Worth
    knowing which knob to turn when the image size forces a batch size of 2.
    """

    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            # Dropout2d drops whole channels, not individual pixels. Pixel
            # dropout in a conv net is nearly a no-op because neighbouring
            # pixels are so correlated that the signal survives.
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    """alpha = sigma( psi( relu( W_g g + W_x x ) ) );  returns x * alpha."""

    def __init__(self, c_g: int, c_x: int, c_int: int):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(c_g, c_int, 1, bias=True),
                                nn.BatchNorm2d(c_int))
        self.wx = nn.Sequential(nn.Conv2d(c_x, c_int, 1, bias=True),
                                nn.BatchNorm2d(c_int))
        self.psi = nn.Sequential(nn.Conv2d(c_int, 1, 1, bias=True),
                                 nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear",
                              align_corners=False)
        a = self.psi(F.relu(self.wg(g) + self.wx(x)))
        return x * a, a


class UNet(nn.Module):
    def __init__(self, in_ch: int = 1, n_classes: int = 4, base: int = 16,
                 depth: int = 4, dropout: float = 0.0, attention: bool = False,
                 use_skips: bool = True):
        super().__init__()
        self.attention = attention
        self.use_skips = use_skips
        chans = [base * 2 ** i for i in range(depth)]

        self.encoders = nn.ModuleList()
        c = in_ch
        for ch in chans:
            self.encoders.append(ConvBlock(c, ch, dropout))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(chans[-1], chans[-1] * 2, dropout)

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.gates = nn.ModuleList()
        c = chans[-1] * 2
        for ch in reversed(chans):
            # Transposed convolution rather than nearest-upsample+conv. It has
            # learnable upsampling weights; the cost is checkerboard artefacts
            # when kernel size is not divisible by stride, which is why this is
            # 2x2 stride 2 and not 3x3 stride 2.
            self.ups.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            # c_g is the channel count of the gating signal, which is the
            # decoder feature BEFORE upsampling — i.e. `c`, not `ch`. Getting
            # this wrong is a silent shape bug that only fires at the first
            # decoder level, where c = 2*ch: "expected 128 channels, got 256".
            self.gates.append(AttentionGate(c, ch, max(ch // 2, 1))
                              if attention else nn.Identity())
            self.decoders.append(ConvBlock(ch * 2 if use_skips else ch, ch, dropout))
            c = ch
        self.head = nn.Conv2d(chans[0], n_classes, 1)

    def forward(self, x, return_attention: bool = False):
        skips, maps = [], []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)

        for up, gate, dec, skip in zip(self.ups, self.gates, self.decoders,
                                       reversed(skips)):
            g = x
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                  align_corners=False)
            if self.use_skips:
                s = skip
                if self.attention:
                    s, a = gate(g, skip)
                    maps.append(a)
                x = torch.cat([x, s], dim=1)
            x = dec(x)

        logits = self.head(x)
        return (logits, maps) if return_attention else logits


def build(name: str, dropout: float = 0.0, base: int = 16) -> UNet:
    if name == "unet":
        return UNet(base=base, dropout=dropout)
    if name == "attention_unet":
        return UNet(base=base, dropout=dropout, attention=True)
    if name == "unet_no_skips":
        return UNet(base=base, dropout=dropout, use_skips=False)
    raise ValueError(name)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
