"""Small residual encoders with a skip-connected metric depth decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock

from murkjepa.eval.extractors import IMAGENET_MEAN, IMAGENET_STD
from murkjepa.models.encoders import SmallCNN, build_encoder


class DepthNet(nn.Module):
    def __init__(self, encoder: SmallCNN, decoder_ch=64, init_depth=2.0):
        super().__init__()
        self.features = encoder.features
        # The stem ends before the first residual block. Subsequent stages
        # start with a strided block carrying a projection shortcut.
        starts = [i for i, layer in enumerate(self.features)
                  if isinstance(layer, BasicBlock) and layer.downsample is not None]
        first = next(i for i, layer in enumerate(self.features) if isinstance(layer, BasicBlock))
        self.ends = tuple(i - 1 for i in [first, *starts, len(self.features)])
        channels = [self.features[0].out_channels,
                    *(self.features[i].conv2.out_channels for i in self.ends[1:])]
        self.bridge = nn.Sequential(
            nn.Conv2d(channels[-1], 6 * decoder_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(6 * decoder_ch), nn.ReLU(inplace=True),
            nn.Conv2d(6 * decoder_ch, decoder_ch, 1))
        self.decoder = nn.ModuleList()
        for skip_ch in reversed(channels[:-1]):
            joined = skip_ch + decoder_ch
            self.decoder.append(nn.Sequential(
                nn.Conv2d(joined, joined, 3, padding=1, groups=joined, bias=False),
                nn.Conv2d(joined, decoder_ch, 1, bias=False),
                nn.BatchNorm2d(decoder_ch), nn.ReLU(inplace=True)))
        self.head = nn.Conv2d(decoder_ch, 1, 3, padding=1)
        nn.init.normal_(self.head.weight, std=1e-4)
        nn.init.constant_(self.head.bias, math.log(init_depth))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        x = (x - self.mean) / self.std
        skips = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.ends:
                skips.append(x)
        x = self.bridge(skips.pop())
        for block, skip in zip(self.decoder, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.head(F.interpolate(x, size=size, mode="bilinear", align_corners=False))

    def predict_depth(self, x):
        return self(x).exp()


def build_depth_net(size, decoder_ch=None):
    """Build a log-depth student using a standard SmallCNN width.

    fvcore, one RGB image at 336 x 448, one fused multiply-add per FLOP:

    Size    Parameters    GFLOPs
    1m       1,235,250     1.765
    3m       3,599,416     4.946
    5m       6,136,522     8.348
    15m     18,100,522    24.226
    """
    encoder = build_encoder(size)
    if decoder_ch is None:
        decoder_ch = {"1m": 32, "3m": 48, "5m": 64, "15m": 96}[size]
    return DepthNet(encoder, decoder_ch)
