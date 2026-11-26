"""Per-image metric depth evaluation."""

import math

import torch

from .teacher import align_inverse_depth, to_metric


DEPTH_METRICS = ("absrel", "sqrel", "rmse", "log_rmse", "d1", "d2", "d3",
                 "relief_rmse", "relief_corr", "relief_gt_rms")


def _relief_metrics(pred, gt, mask):
    # Centering fits the intercept. The shared design has two independent
    # right-hand sides, and pinv also handles collinear or single-pixel masks.
    coords = mask.nonzero().double()
    coords -= coords.mean(dim=0)
    depths = torch.stack((pred, gt), dim=1)
    centered = depths - depths.mean(dim=0)
    residual = centered - coords @ (torch.linalg.pinv(coords) @ centered)
    p, g = residual.unbind(dim=1)
    rmse = (p - g).square().mean().sqrt()
    gt_rms = g.square().mean().sqrt()

    residual = residual - residual.mean(dim=0)
    rms = residual.square().mean(dim=0).sqrt()
    # A fitted plane has only roundoff left and no measurable correlation.
    tol = 32 * torch.finfo(depths.dtype).eps * depths.abs().amax(dim=0)
    denom = rms.prod().clamp_min(torch.finfo(rms.dtype).tiny)
    corr = (residual[:, 0] * residual[:, 1]).mean() / denom
    corr = torch.where((rms > tol).all(), corr.clamp(-1, 1), 0.)
    return rmse, corr, gt_rms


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
        return dict.fromkeys(DEPTH_METRICS, math.nan) | {"n": 0}
    if align == "median":
        p = p * (g.quantile(0.5) / p.quantile(0.5).clamp_min(1e-12))
    p = p.clamp(0.05, 50.)
    err = p - g
    ratio = torch.maximum(p / g, g / p)
    values = ((err.abs() / g).mean(), (err.square() / g).mean(),
              err.square().mean().sqrt(), (p.log() - g.log()).square().mean().sqrt(),
              *((ratio < 1.25 ** k).double().mean() for k in (1, 2, 3)),
              *_relief_metrics(p, g, mask))
    return {key: v.item() for key, v in zip(DEPTH_METRICS, values)} | {"n": g.numel()}


class MetricAccumulator:
    """Average scores across nonempty images with equal weight per image."""

    def __init__(self):
        self.count = 0
        self.sums = dict.fromkeys(DEPTH_METRICS, 0.)

    def update(self, metrics):
        if metrics["n"]:
            self.count += 1
            for key in DEPTH_METRICS:
                self.sums[key] += metrics[key]

    def compute(self):
        return {k: v / self.count if self.count else math.nan
                for k, v in self.sums.items()} | {"count": self.count}
