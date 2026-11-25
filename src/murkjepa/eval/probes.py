"""Diagnostics for embedding collapse."""

import torch
from torch import Tensor

from murkjepa.models.regularizers import effective_rank


@torch.no_grad()
def collapse_stats(z: Tensor) -> dict[str, float]:
    z = torch.as_tensor(z).float()
    std = z.std(dim=0, correction=0)
    return {"std_mean": std.mean().item(), "std_min": std.min().item(),
            "eff_rank": effective_rank(z)}
