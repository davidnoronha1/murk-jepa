"""Embedding regularizers and spectral diagnostics."""

import torch
from torch import Tensor
from torch.nn import functional as F


def vicreg(z: Tensor, var_w: float = 25, cov_w: float = 1) -> Tensor:
    """Penalize low per-coordinate variance and off-diagonal covariance."""
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        centered = z - z.mean(0)
        covariance = (centered.T @ centered) / max(1, len(z) - 1)
        variance_loss = F.relu(1 - (covariance.diagonal() + 1e-4).sqrt()).mean()
        off_diag = covariance.flatten()[:-1].view(z.size(1) - 1, z.size(1) + 1)[:, 1:]
        return var_w * variance_loss + cov_w * off_diag.square().sum() / z.size(1)


def sigreg(z: Tensor, num_proj: int = 256) -> Tensor:
    """Gaussian-weighted squared characteristic-function error on random lines."""
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        generator = (torch.cuda.default_generators[z.get_device()] if z.is_cuda
                     else torch.default_generator)
        directions = torch.randn(z.size(1), num_proj, generator=generator,
                                 device=z.device, dtype=z.dtype)
        projected = z @ F.normalize(directions, dim=0)
        # Both the integration weight and the N(0,1) characteristic function
        # are proportional to exp(-t²/2). Symmetry gives the negative half-line.
        t = torch.linspace(0, 4, 33, device=z.device)
        gaussian = (-0.5 * t.square()).exp()
        phase = projected.unsqueeze(-1) * t
        error = (phase.cos().mean(0) - gaussian).square() + phase.sin().mean(0).square()
        return torch.trapezoid(error.mean(0) * gaussian, t) * (2 / torch.pi)**0.5


@torch.no_grad()
def effective_rank(z: Tensor) -> float:
    """Exponentiated entropy of singular values, assigning rank one to all zeros."""
    singular = torch.linalg.svdvals(z.detach().float())
    total = singular.sum()
    if total == 0:
        return 1.0
    weights = singular / total
    return (-torch.special.xlogy(weights, weights).sum()).exp().item()
