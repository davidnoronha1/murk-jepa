"""Residual image encoders with generalized mean pooling."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torchvision.models.resnet import BasicBlock


class SmallCNN(nn.Module):
    def __init__(self, width: int = 32, depth_blocks: Sequence[int] = (1, 1, 2, 2),
                 emb_dim: int = 256):
        super().__init__()
        if not depth_blocks or any(count < 1 for count in depth_blocks):
            raise ValueError("Every stage needs at least one residual block")
        self.emb_dim = emb_dim
        layers = [nn.Conv2d(3, width, 3, stride=2, padding=1, bias=False),
                  nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
        channels = width
        for stage, count in enumerate(depth_blocks):
            out = width * 2**stage
            stride = 2 if stage else 1
            shortcut = None
            if stride != 1:
                shortcut = nn.Sequential(nn.Conv2d(channels, out, 1, stride, bias=False),
                                         nn.BatchNorm2d(out))
            layers.append(BasicBlock(channels, out, stride, shortcut))
            layers.extend(BasicBlock(out, out) for _ in range(count - 1))
            channels = out
        self.features = nn.Sequential(*layers)
        self.p = nn.Parameter(torch.tensor(3.0))
        self.fc = nn.Linear(channels, emb_dim)

    def feature_map(self, x: Tensor) -> Tensor:
        return self.features(x)

    def forward(self, x: Tensor) -> Tensor:
        features = self.feature_map(x).float().clamp_min(1e-6)
        p = self.p.clamp_min(0.1)
        pooled = features.pow(p).mean(dim=(-2, -1)).pow(p.reciprocal())
        return self.fc(pooled.to(self.fc.weight.dtype))


def build_encoder(size: str, emb_dim: int = 256) -> SmallCNN:
    widths = {"1m": 19, "3m": 33, "5m": 43, "15m": 75}
    if size not in widths:
        raise ValueError(f"Unknown encoder size {size!r}")
    return SmallCNN(width=widths[size], emb_dim=emb_dim)
