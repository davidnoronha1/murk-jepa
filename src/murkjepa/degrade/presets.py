"""Sample reproducible water conditions and apply them to RGB tensors."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .lighting import apply_lighting
from .particles import marine_snow
from .physics import water_column

RGB = tuple[float, float, float]


@dataclass(frozen=True)
class DegradeParams:
    """Water and camera parameters. Forward scatter sigma is in pixels per metre."""

    beta: RGB = (0., 0., 0.)
    backscatter: RGB = (0., 0., 0.)
    particle_density: float = 0.
    particle_size: float = 0.
    forward_scatter_sigma: float = 0.
    light_falloff: float = 0.
    vignette: float = 0.
    exposure: float = 1.
    wb_gain: RGB = (1., 1., 1.)


def params_for_severity(severity: int, rng: np.random.Generator,
                        held_out: bool = False) -> DegradeParams:
    """Sample an ordered bucket. Held-out attenuation extends beyond all train buckets."""
    if severity not in range(9):
        raise ValueError("severity must be an integer from 0 to 8")
    if severity == 0:
        return DegradeParams()
    level = severity + rng.uniform(-0.12, 0.12)
    strength = level + (5 if held_out else 0)
    if severity > 5:
        extra = level - 5
        # Fit the new train buckets between legacy train (<=5.12) and held-out
        # (>=5.88). New held-out buckets continue above the legacy maximum.
        strength = (10 + extra if held_out else 5 + 0.25 * extra)
        return DegradeParams(
            beta=(0.155 * strength, 0.12 * strength, 0.103 * strength),
            backscatter=(0.36 + 0.025 * extra, 0.42 + 0.018 * extra, 0.44 + 0.016 * extra),
            particle_density=0.0006 + 0.00035 * extra, particle_size=0.95 + 0.10 * extra,
            forward_scatter_sigma=0.37 + 0.28 * extra,
            light_falloff=0.06 + 0.055 * extra, vignette=0.035 + 0.025 * extra,
            exposure=0.92 - 0.17 * extra, wb_gain=(1 - 0.004 * level, 1., 1 + 0.002 * level),
        )
    return DegradeParams(
        beta=(0.155 * strength, 0.12 * strength, 0.103 * strength),
        backscatter=(0.36, 0.42, 0.44),
        particle_density=0.00012 * level, particle_size=0.45 + 0.10 * level,
        forward_scatter_sigma=0.074 * level, light_falloff=0.012 * level,
        vignette=0.007 * level, exposure=1 - 0.016 * level,
        wb_gain=(1 - 0.004 * level, 1., 1 + 0.002 * level),
    )


def degrade(img: Tensor, params: DegradeParams, depth: Tensor | None, seed: int) -> Tensor:
    """Degrade CHW or BCHW RGB. Accept shared HW or per-image BHW depth."""
    if img.ndim not in (3, 4) or img.shape[-3] != 3:
        raise ValueError("expected CHW or BCHW RGB image")
    image = img.unsqueeze(0) if img.ndim == 3 else img
    if depth is None:
        depth = image.new_full((1, 1, 1, 1), 3.0)
    else:
        if depth.shape[-2:] != image.shape[-2:] or depth.ndim not in (2, 3):
            raise ValueError("depth must be HW or BHW with matching spatial dimensions")
        if depth.ndim == 3 and depth.shape[0] != image.shape[0]:
            raise ValueError("depth batch size must match image batch size")
        depth = depth.reshape(-1, 1, *depth.shape[-2:]).to(image).clamp_min(0)
    beta = image.new_tensor(params.beta).view(3, 1, 1)
    backscatter = image.new_tensor(params.backscatter).view(3, 1, 1)
    result = water_column(image, depth, beta, backscatter, params.forward_scatter_sigma)
    result = marine_snow(result, params.particle_density, params.particle_size, seed)
    result = apply_lighting(result, params.light_falloff, params.vignette, params.exposure,
                            image.new_tensor(params.wb_gain).view(3, 1, 1))
    result = result.clamp(0, 1)
    return result.squeeze(0) if img.ndim == 3 else result


class MurkAugment:
    """Dataset transform with inclusive severity bounds and optional per-call seed."""

    def __init__(self, severity_range: tuple[int, int] = (0, 5), held_out: bool = False):
        low, high = severity_range
        if not 0 <= low <= high <= 8:
            raise ValueError("severity_range must lie within [0, 8]")
        self.severity_range = severity_range
        self.held_out = held_out

    def __call__(self, img: Tensor, depth: Tensor | None = None,
                 seed: int | None = None) -> Tensor:
        if seed is None:
            seed = int(torch.empty((), dtype=torch.int64).random_())
        rng = np.random.default_rng(seed)
        low, high = self.severity_range
        severity = int(rng.integers(low, high + 1))
        params = params_for_severity(severity, rng, self.held_out)
        return degrade(img, params, depth, seed=int(rng.integers(2**63 - 1)))
