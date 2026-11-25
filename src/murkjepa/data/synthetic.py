"""Procedural seafloor surveys with repeatable geometry and appearance."""

import cv2
import numpy as np
import torch
from torch import Tensor


class SyntheticPlaceDataset:
    """Each survey follows a perturbed lawnmower path over its site's shared map."""

    def __init__(self, n_sites: int, n_surveys: int, frames_per_survey: int,
                 size: int = 128, seed: int = 0):
        if min(n_sites, n_surveys, frames_per_survey, size) < 1:
            raise ValueError("Site, survey, frame counts and size must be positive")
        self._sites = n_sites
        self._surveys = n_surveys
        self._frames = frames_per_survey
        self._seed = seed
        self._size = size
        self._side = max(128, size * 6)
        self._ppm = self._side / 24.0  # site spans 24 metres
        self._maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._cache: dict[int, tuple[Tensor, Tensor]] = {}
        self._poses = np.empty((len(self), 4, 4), dtype=np.float32)
        self._colors: list[tuple[np.ndarray, float, float]] = []

        path = np.array([(4, 5), (20, 5), (20, 12), (4, 12), (4, 19), (20, 19)])
        delta = np.diff(path, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        ends = np.cumsum(lengths)
        t = np.linspace(0, ends[-1], frames_per_survey)
        seg = np.searchsorted(ends[:-1], t, side="right")
        frac = (t - np.r_[0, ends[:-1]][seg]) / lengths[seg]
        centers = path[seg] + frac[:, None] * delta[seg]
        for survey in range(n_sites * n_surveys):
            rng = np.random.default_rng([seed, 1, survey])
            xy = centers + rng.normal(0, 0.18, centers.shape) + rng.normal(0, 0.22, 2)
            yaw = np.arctan2(delta[seg, 1], delta[seg, 0]) + rng.normal(0, 0.04, len(t))
            poses = self._poses[survey * len(t):(survey + 1) * len(t)]
            poses[:] = np.eye(4)
            poses[:, :2, 3] = xy
            poses[:, 2, 3] = rng.uniform(2.5, 3.5) + rng.normal(0, 0.08, len(t))
            poses[:, 0, 0] = poses[:, 1, 1] = np.cos(yaw)
            poses[:, 1, 0] = np.sin(yaw)
            poses[:, 0, 1] = -np.sin(yaw)
            self._colors.append((rng.uniform(0.92, 1.08, 3).astype(np.float32),
                                 rng.uniform(-0.03, 0.03), rng.uniform(0, 2 * np.pi)))

    def __len__(self) -> int:
        return self._sites * self._surveys * self._frames

    def _map(self, site: int) -> tuple[np.ndarray, np.ndarray]:
        if site not in self._maps:
            rng = np.random.default_rng([self._seed, 0, site])
            side = self._side
            relief = np.zeros((side, side), np.float32)
            for cells, amplitude in ((8, 0.12), (24, 0.07), (80, 0.04), (side, 0.02)):
                grid = rng.standard_normal((cells, cells), dtype=np.float32)
                relief += amplitude * cv2.resize(grid, (side, side), interpolation=cv2.INTER_CUBIC)
            for _ in range(250):
                center = tuple(map(int, rng.integers(side, size=2)))
                axes = tuple(map(int, rng.integers(1, max(3, side // 60), size=2)))
                cv2.ellipse(relief, center, axes, rng.uniform(0, 180), 0, 360,
                            rng.uniform(0.1, 0.35), -1)
            sand = np.array([0.46, 0.43, 0.32], np.float32) + rng.uniform(-0.05, 0.05, 3)
            color = sand + relief[..., None] * np.array([0.87, 0.69, 0.48])
            self._maps[site] = color.astype(np.float32), relief
        return self._maps[site]

    def _frame(self, i: int) -> tuple[Tensor, Tensor]:
        if i not in self._cache:
            pose = self.pose(i)
            survey = i // self._frames
            rgb, relief = self._map(survey // self._surveys)
            altitude = pose[2, 3]
            linear = pose[:2, :2] * (altitude * self._ppm * 1.3 / self._size)
            center = pose[:2, 3] * self._ppm
            offset = center - linear.sum(axis=1) * ((self._size - 1) / 2)
            transform = np.column_stack((linear, offset))
            dims = (self._size, self._size)
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            crop = cv2.warpAffine(rgb, transform, dims, flags=flags)
            height = cv2.warpAffine(relief, transform, dims, flags=flags)
            gain, bias, phase = self._colors[survey]
            # Change the appearance of relief features coherently across a revisit.
            crop = crop * gain + bias + 0.025 * np.sin(12 * height[..., None] + phase)
            image = np.clip(crop, 0, 1).transpose(2, 0, 1).copy()
            self._cache[i] = torch.from_numpy(image), torch.from_numpy(altitude - height)
        return self._cache[i]

    def image(self, i: int) -> Tensor:
        return self._frame(i)[0]

    def depth(self, i: int) -> Tensor:
        return self._frame(i)[1]

    def pose(self, i: int) -> np.ndarray:
        return self._poses[i].copy()

    def site_id(self, i: int) -> str:
        return f"site-{i // (self._frames * self._surveys)}"

    def survey_id(self, i: int) -> str:
        return f"{self.site_id(i)}-year-{i // self._frames % self._surveys}"

    def timestamp(self, i: int) -> float:
        return float((i // self._frames % self._surveys) * 365 * 86400 + i % self._frames)
