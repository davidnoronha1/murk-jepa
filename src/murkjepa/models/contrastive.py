"""Contrastive baseline with a training-only projection head."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class InfoNCE(nn.Module):
    def __init__(self, encoder: nn.Module, proj_dim: int = 128, temperature: float = 0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.encoder = encoder
        dim = getattr(encoder, "emb_dim", None)
        first = nn.Linear(dim, proj_dim) if dim is not None else nn.LazyLinear(proj_dim)
        self.projector = nn.Sequential(first, nn.ReLU(), nn.Linear(proj_dim, proj_dim))
        self.temperature = temperature

    def embed(self, x: Tensor) -> Tensor:
        return F.normalize(self.encoder(x).float(), dim=-1)

    def loss(self, view1: Tensor, view2: Tensor) -> tuple[Tensor, dict[str, float]]:
        if view1.shape[0] != view2.shape[0]:
            raise ValueError("Both views need the same batch size")
        batch = view1.size(0)
        encoded = self.encoder(torch.cat((view1, view2)))
        projection = self.projector(encoded)
        with torch.autocast(projection.device.type, enabled=False):
            z = F.normalize(projection.float(), dim=-1)
            logits = (z @ z.T) / self.temperature
            logits.fill_diagonal_(-torch.inf)
            positives = (torch.arange(2 * batch, device=z.device) + batch) % (2 * batch)
            loss = F.cross_entropy(logits, positives)
        return loss, {"loss": loss.item()}
