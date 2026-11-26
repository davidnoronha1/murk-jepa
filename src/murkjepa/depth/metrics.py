"""Per-image metric depth evaluation."""

import math

import torch

from .teacher import align_inverse_depth, to_metric


_KEYS = ("absrel", "sqrel", "rmse", "log_rmse", "d1", "d2", "d3")


@torch.no_grad()
def depth_metrics(pred, gt, valid, align="none"):
    """Score a metric-depth image over valid finite observations."""
    p = torch.as_tensor(pred).double()
    g = torch.as_tensor(gt, device=p.device).double()
    mask = torch.as_tensor(valid, device=p.device).bool()
    if p.ndim != 2 or p.shape != g.shape or p.shape != mask.shape:
        raise ValueError("Expected matching HW depth images and mask")
    if align not in ("none", "median", "affine_inv"):
        raise ValueError(f"Unknown depth alignment {align!r}")
    mask = mask & torch.isfinite(p) & torch.isfinite(g) & (g > 0)
    if align == "affine_inv":
        mask &= p > 0
        disp = p.reciprocal()
        s, t = align_inverse_depth(disp, g, mask)
        p = to_metric(disp, s, t, min_depth=0.05, max_depth=50.)
        mask &= torch.isfinite(p)
    p, g = p[mask], g[mask]
    if not g.numel():
        return dict.fromkeys(_KEYS, math.nan) | {"n": 0}
    if align == "median":
        p = p * (g.quantile(0.5) / p.quantile(0.5).clamp_min(1e-12))
    p = p.clamp(0.05, 50.)
    err = p - g
    ratio = torch.maximum(p / g, g / p)
    values = ((err.abs() / g).mean(), (err.square() / g).mean(),
              err.square().mean().sqrt(), (p.log() - g.log()).square().mean().sqrt(),
              *((ratio < 1.25 ** k).double().mean() for k in (1, 2, 3)))
    return {key: v.item() for key, v in zip(_KEYS, values)} | {"n": g.numel()}


class MetricAccumulator:
    """Average scores across nonempty images with equal weight per image."""

    def __init__(self):
        self.count = 0
        self.sums = dict.fromkeys(_KEYS, 0.)

    def update(self, metrics):
        if metrics["n"]:
            self.count += 1
            for key in _KEYS:
                self.sums[key] += metrics[key]

    def compute(self):
        return {k: v / self.count if self.count else math.nan
                for k, v in self.sums.items()} | {"count": self.count}
