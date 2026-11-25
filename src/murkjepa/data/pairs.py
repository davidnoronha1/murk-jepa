"""Training views and temporal windows with independently seeded augmentations."""

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .base import PlaceDataset


def _view(ds: PlaceDataset, i: int, augment: Callable[..., Tensor] | None, seed: int) -> Tensor:
    image = ds.image(i)
    if augment is None:
        return image
    return augment(image.clone(), depth=ds.depth(i), seed=seed)


def _seed() -> int:
    # DataLoader seeds this generator separately in each worker.
    return int(torch.randint(0, 2**62, (), generator=torch.default_generator))


class CrossConditionPairs(Dataset[tuple[Tensor, Tensor]]):
    """Render two independent conditions from the same source frame."""

    def __init__(self, ds: PlaceDataset, idx: Sequence[int] | np.ndarray,
                 augment: Callable[..., Tensor] | None):
        self.ds = ds
        self.idx = list(map(int, idx))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        i = self.idx[index]
        seed = _seed()
        return _view(self.ds, i, self.augment, seed), _view(self.ds, i, self.augment, seed + 1)


class TemporalWindows(Dataset[tuple[Tensor, Tensor]]):
    """T consecutive frames and a target k survey frames after the context."""

    def __init__(self, ds: PlaceDataset, idx: Sequence[int] | np.ndarray, T: int = 4,
                 k: int = 1, augment: Callable[..., Tensor] | None = None):
        if T < 1 or k < 1:
            raise ValueError("T and k must be positive")
        self.ds = ds
        self.augment = augment
        selected = set(map(int, idx))
        surveys: dict[str, list[int]] = defaultdict(list)
        for i in range(len(ds)):
            surveys[ds.survey_id(i)].append(i)
        self.windows: list[tuple[list[int], int]] = []
        for frames in surveys.values():
            frames.sort(key=ds.timestamp)
            for start in range(len(frames) - T - k + 1):
                context = frames[start:start + T]
                target = frames[start + T + k - 1]
                if target in selected and selected.issuperset(context):
                    self.windows.append((context, target))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        context, target = self.windows[index]
        seed = _seed()
        views = [_view(self.ds, i, self.augment, seed + j) for j, i in enumerate(context)]
        return torch.stack(views), _view(self.ds, target, self.augment, seed + len(context))
