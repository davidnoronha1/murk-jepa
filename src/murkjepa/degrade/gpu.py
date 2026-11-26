"""Batched torch implementation of the water, particle and lighting presets."""

import math

import torch
from torch.nn import functional as F


def _blur(images, sigma, radius):
    batch, channels, height, width = images.shape
    x = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    s = sigma.reshape(batch, 1)
    logits = -0.5 * (x / s.clamp_min(1e-6)).square()
    weights = logits.masked_fill(x.abs() > (3 * s).ceil(), -torch.inf).softmax(-1)
    weights = weights.repeat_interleave(channels, 0)[:, None, None, :]
    packed = images.reshape(1, batch * channels, height, width)
    packed = F.conv2d(F.pad(packed, (radius, radius, 0, 0), mode="replicate"),
                      weights, groups=batch * channels)
    packed = F.conv2d(F.pad(packed, (0, 0, radius, radius), mode="replicate"),
                      weights.transpose(2, 3), groups=batch * channels)
    return packed.reshape_as(images)


def _snow(images, density, size, generator):
    batch, _, h, w = images.shape
    counts = torch.poisson(density.flatten() * (h * w), generator=generator)
    # Fixed capacity avoids a CUDA-to-host count read on every view. Upper tail
    # beyond eight standard deviations of the densest preset is negligible.
    peak = 0.0017 * h * w
    capacity = math.ceil(peak + 8 * math.sqrt(peak) + 8)
    draws = torch.rand((7, batch, capacity, 1), device=images.device, generator=generator)
    x, y, width, stretch, streak, direction, brightness = draws.unbind()
    x, y = x * w, y * h
    minor = size.reshape(batch, 1, 1) * (0.6 + 0.6 * width)
    major = minor * torch.where(streak < 0.2, 2 + 2 * stretch, 1.)
    angle = direction * math.pi
    # Evaluate local footprints, never a particles x full-image tensor.
    axis = torch.arange(-10, 11, device=images.device)
    rows, cols = torch.meshgrid(axis, axis, indexing="ij")
    px = x.long() + cols.flatten()
    py = y.long() + rows.flatten()
    dx, dy = px - x, py - y
    u = dx * angle.cos() + dy * angle.sin()
    v = dy * angle.cos() - dx * angle.sin()
    blob = (0.12 + 0.26 * brightness) * (-0.5 * ((u / major).square() + (v / minor).square())).exp()
    active = torch.arange(capacity, device=images.device)[None, :] < counts[:, None]
    valid = active[:, :, None] & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    index = (py * w + px).clamp_(0, h * w - 1).flatten(1)
    opacity = images.new_zeros(batch, h * w)
    opacity.scatter_reduce_(1, index, blob.masked_fill(~valid, 0).to(images.dtype).flatten(1),
                            reduce="amax")
    return images + (1 - images) * opacity.reshape(batch, 1, h, w)


def degrade_batch(images, severities, depth, generator, held_out=False):
    """Apply independent preset draws to BCHW RGB, using BHW depth in metres."""
    if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
        raise ValueError("expected a floating BCHW RGB batch")
    batch, _, h, w = images.shape
    if severities.shape != (batch,) or severities.is_floating_point() or severities.dtype == torch.bool:
        raise ValueError("expected one integer severity per image")
    severity = severities.to(images.device).reshape(-1, 1, 1, 1)
    torch._assert_async(((severity >= 0) & (severity <= 8)).all(), "severity must be in [0, 8]")
    # Compute kernels and lighting in at least single precision.
    original = images
    if images.dtype in (torch.bfloat16, torch.float16):
        images = images.float()
    level = severity + torch.rand(severity.shape, device=images.device, generator=generator) * .24 - .12
    extra = level - 5
    heavy = severity > 5
    strength = level + 5 if held_out else torch.where(heavy, 5 + .25 * extra, level)
    beta = images.new_tensor([.155, .12, .103])[None, :, None, None] * strength
    scatter = images.new_tensor([.36, .42, .44])[None, :, None, None]
    scatter = scatter + images.new_tensor([.025, .018, .016])[None, :, None, None] * (extra * heavy)
    sigma = torch.where(heavy, .37 + .28 * extra, .074 * level).clamp_min(0)
    density = torch.where(heavy, .0006 + .00035 * extra, .00012 * level) * (severity != 0)
    size = .45 + .10 * level
    falloff = torch.where(heavy, .06 + .055 * extra, .012 * level)
    vignette = torch.where(heavy, .035 + .025 * extra, .007 * level)
    exposure = torch.where(heavy, .92 - .17 * extra, 1 - .016 * level)
    if depth is None:
        metres = 3.
        direct = _blur(images, sigma * metres, 12)
    else:
        if depth.shape != (batch, h, w):
            raise ValueError("expected BHW depth matching the images")
        metres = depth[:, None].to(images).clamp_min(0)
        local = (metres * sigma).clamp_max(8)
        largest = local.amax((-1, -2), keepdim=True)
        fraction = 2 * local / largest.clamp_min(1e-6)
        middle = _blur(images, largest / 2, 24)
        far = _blur(images, largest, 24)
        direct = torch.where(fraction <= 1, torch.lerp(images, middle, fraction),
                             torch.lerp(middle, far, fraction - 1))
    transmission = (-beta * metres).exp()
    water = _snow(direct * transmission + scatter * (1 - transmission), density, size, generator)
    x = (torch.arange(w, device=images.device) + .5) * (2 / w) - 1
    y = (torch.arange(h, device=images.device) + .5) * (2 / h) - 1
    r2 = (x.square() + y[:, None].square()) / 2
    gains = 1 + level * images.new_tensor([-.004, 0., .002])[None, :, None, None]
    lit = water * ((1 - vignette * r2) / (1 + falloff * r2)) * exposure * gains
    return torch.where(severity == 0, original, lit.clamp(0, 1).to(original.dtype))
