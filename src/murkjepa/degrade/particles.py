"""Seeded soft marine snow, including elongated motion-blurred particles."""

import numpy as np
from torch import Tensor


def marine_snow(image: Tensor, density: float, size: float, seed: int) -> Tensor:
    """Sample a Poisson count per image. Density is per pixel and size is in pixels."""
    if density <= 0 or size <= 0:
        return image
    batch, _, height, width = image.shape
    rng = np.random.default_rng(seed)
    opacity = np.zeros((batch, 1, height, width), dtype=np.float32)
    for plane in opacity[:, 0]:
        for _ in range(rng.poisson(height * width * density)):
            x, y = rng.uniform(0, width), rng.uniform(0, height)
            minor = size * rng.uniform(0.6, 1.2)
            major = minor * (rng.uniform(2, 4) if rng.random() < 0.2 else 1)
            angle = rng.uniform(0, np.pi)
            radius = int(np.ceil(3 * major))
            left, right = max(0, int(x) - radius), min(width, int(x) + radius + 1)
            top, bottom = max(0, int(y) - radius), min(height, int(y) + radius + 1)
            dy, dx = np.ogrid[top:bottom, left:right]
            dx, dy = dx - x, dy - y
            u = dx * np.cos(angle) + dy * np.sin(angle)
            v = dy * np.cos(angle) - dx * np.sin(angle)
            blob = rng.uniform(0.12, 0.38) * np.exp(-0.5 * ((u / major)**2 + (v / minor)**2))
            patch = plane[top:bottom, left:right]
            np.maximum(patch, blob, out=patch)
    return image + (1 - image) * image.new_tensor(opacity)
