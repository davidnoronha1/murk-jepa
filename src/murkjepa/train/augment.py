"""Worker-independent geometry and water conditions for nadir views."""

import numpy as np
from torchvision.transforms.functional import resize

from murkjepa.degrade import MurkAugment


class ViewAugment:
    def __init__(self, size, severity_range=(0, 8), seed=0):
        self.size = size
        self.murk = MurkAugment(severity_range)
        self.seed = seed

    def _clean_crop(self, image, epoch, index, view):
        rng = np.random.default_rng([self.seed, epoch, index, view])
        h, w = image.shape[-2:]
        # Sample crop area uniformly, preserving the source aspect ratio.
        scale = np.sqrt(rng.uniform(0.5, 1.0))
        ch, cw = max(1, round(h * scale)), max(1, round(w * scale))
        y, x = rng.integers(h - ch + 1), rng.integers(w - cw + 1)
        crop = resize(image[:, y:y+ch, x:x+cw], [self.size, self.size], antialias=True)
        crop = crop.rot90(int(rng.integers(4)), (-2, -1))
        if rng.integers(2):
            crop = crop.flip([-1])
        return crop, rng

    def __call__(self, image, epoch, index, view):
        crop, rng = self._clean_crop(image, epoch, index, view)
        return self.murk(crop, seed=int(rng.integers(2**63 - 1)))

    def distill_pair(self, image, epoch, index, clean_prob):
        clean, rng = self._clean_crop(image, epoch, index, 0)
        student = clean if rng.random() < clean_prob else self.murk(
            clean, seed=int(rng.integers(2**63 - 1)))
        return student, clean
