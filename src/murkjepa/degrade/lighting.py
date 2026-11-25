"""Radial lamp illumination, lens shading and camera gains."""

import torch
from torch import Tensor


def apply_lighting(image: Tensor, falloff: float, vignette: float,
                   exposure: float, wb_gain: Tensor) -> Tensor:
    """Use inverse-square lamp falloff and quadratic edge shading."""
    height, width = image.shape[-2:]
    x = (torch.arange(width, device=image.device, dtype=image.dtype) + 0.5) * 2 / width - 1
    y = (torch.arange(height, device=image.device, dtype=image.dtype) + 0.5) * 2 / height - 1
    radius_sq = (y[:, None].square() + x.square()) / 2
    shading = (1 - vignette * radius_sq).clamp_min(0) / (1 + falloff * radius_sq)
    return image * shading * exposure * wb_gain
