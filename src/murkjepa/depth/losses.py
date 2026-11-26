"""Masked metric depth objectives in log space."""

import torch


def _residual(pred_log, target, valid):
    target = target.float()
    mask = valid.bool() & torch.isfinite(target) & (target > 0)
    g = pred_log.float() - torch.where(mask, target, 1.).log()
    return torch.where(mask, g, 0.), mask


def _image_mean(values, counts):
    return values.sum() / (counts > 0).sum().clamp_min(1)


def _silog(g, mask, lam):
    dims = (1, 2, 3)
    count = mask.sum(dims)
    denom = count.clamp_min(1)
    mean = g.sum(dims) / denom
    centered = (g - mean[:, None, None, None]).masked_fill(~mask, 0.)
    # The centered form avoids subtracting nearly equal second moments.
    squared = centered.square().sum(dims) / denom + (1 - lam) * mean.square()
    positive = squared > 0
    root = torch.where(positive, torch.where(positive, squared, 1.).sqrt(), 0.)
    return _image_mean(root, count)


def silog(pred_log, target, valid, lam=0.85):
    return _silog(*_residual(pred_log, target, valid), lam)


def _gradient(g, mask, scales):
    total = g.new_zeros(g.shape[0])
    count = mask.flatten(1).sum(1)
    for level in range(scales):
        step = 2 ** level
        r, m = g[..., ::step, ::step], mask[..., ::step, ::step]
        dx = r.diff(dim=-1).abs() * (m[..., 1:] & m[..., :-1])
        dy = r.diff(dim=-2).abs() * (m[..., 1:, :] & m[..., :-1, :])
        total = total + (dx.flatten(1).sum(1) + dy.flatten(1).sum(1)) / m.flatten(1).sum(1).clamp_min(1)
    return _image_mean(total, count)


def gradient_matching(pred_log, target, valid, scales=4):
    return _gradient(*_residual(pred_log, target, valid), scales)


def depth_loss(pred_log, target, valid, w_grad=0.5):
    g, mask = _residual(pred_log, target, valid)
    si, grad = _silog(g, mask, 0.85), _gradient(g, mask, 4)
    loss = si + w_grad * grad
    return loss, dict(silog=si.item(), grad=grad.item(), loss=loss.item())
