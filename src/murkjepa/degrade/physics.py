"""Underwater image formation with depth in metres and blur widths in pixels."""

from math import ceil

import torch
from torch import Tensor
from torch.nn import functional as F


def _blur(image: Tensor, sigma: float) -> Tensor:
    radius = ceil(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    weights = torch.softmax(-0.5 * (offsets / sigma).square(), dim=0)
    horizontal = weights.expand(3, 1, 1, -1)
    vertical = horizontal.transpose(2, 3)
    result = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="replicate"),
                      horizontal, groups=3)
    return F.conv2d(F.pad(result, (0, 0, radius, radius), mode="replicate"),
                    vertical, groups=3)


def water_column(image: Tensor, depth: Tensor, beta: Tensor, backscatter: Tensor,
                 sigma_per_m: float) -> Tensor:
    """Apply depth-dependent Gaussian forward scatter and direct-path attenuation."""
    sigma = depth * sigma_per_m
    # Bound the point-spread radius for very distant, effectively opaque water.
    sigma = sigma.clamp(max=8.0)
    largest = float(sigma.max())
    direct = image
    if largest > 0:
        if bool((sigma == largest).all()):
            direct = _blur(image, largest)
        else:
            # Interpolate Gaussian-filtered images locally for a varying depth map.
            fraction = sigma / largest * 2
            middle = _blur(image, largest / 2)
            far = _blur(image, largest)
            direct = torch.where(fraction <= 1, torch.lerp(image, middle, fraction),
                                 torch.lerp(middle, far, fraction - 1))
    transmission = torch.exp(-beta * depth)
    return direct * transmission + backscatter * (1 - transmission)
