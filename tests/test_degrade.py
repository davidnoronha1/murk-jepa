"""Check underwater image formation, sampling and dataset augmentation."""

import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from murkjepa.degrade import DegradeParams, MurkAugment, degrade, params_for_severity


def random_batch() -> torch.Tensor:
    return torch.rand(4, 3, 45, 52, generator=torch.Generator().manual_seed(7))


@pytest.mark.parametrize("held_out", [False, True])
def test_identity(held_out: bool) -> None:
    image = random_batch()[0]
    params = params_for_severity(0, np.random.default_rng(1), held_out)
    assert torch.equal(degrade(image, params, None, 3), image)


def test_seed_and_cpu_batch() -> None:
    images = random_batch()
    augment = MurkAugment((4, 4))
    first = augment(images, seed=8)
    assert first.shape == images.shape
    assert first.dtype == images.dtype and first.device == images.device
    assert first.min() >= 0 and first.max() <= 1
    assert torch.equal(first, augment(images, seed=8))
    params = DegradeParams(particle_density=0.02, particle_size=1.2)
    snow = degrade(images, params, None, 4)
    assert (snow >= images).all()
    assert torch.equal(snow, degrade(images, params, None, 4))
    assert not torch.equal(snow, degrade(images, params, None, 5))


def test_contrast_decreases_on_average() -> None:
    images = random_batch()
    rng = np.random.default_rng(27)
    contrasts = []
    for severity in range(9):
        values = []
        for seed in range(3):
            result = degrade(images, params_for_severity(severity, rng), None, seed)
            values.append(result.flatten(1).std(dim=1).mean().item())
        contrasts.append(np.mean(values))
    assert np.all(np.diff(contrasts) < 0), contrasts


def test_held_out_attenuation_extrapolates() -> None:
    rng = np.random.default_rng(32)
    def samples(held_out: bool) -> np.ndarray:
        return np.array([[params_for_severity(s, rng, held_out).beta for _ in range(50)]
                         for s in range(1, 9)])
    train, held = samples(False), samples(True)
    assert (train[:-1].max(1) < train[1:].min(1)).all()
    assert (train.max((0, 1)) < held.min((0, 1))).all()


def test_depth_and_backscatter() -> None:
    images = random_batch()
    params = DegradeParams(beta=(0.8, 0.4, 0.2), backscatter=(0.2, 0.4, 0.5))
    depth = torch.arange(4.)[:, None, None].expand(-1, *images.shape[-2:])
    transmission = torch.exp(-torch.tensor(params.beta)[:, None, None] * depth[:, None])
    expected = images * transmission + torch.tensor(params.backscatter)[:, None, None] * (1 - transmission)
    torch.testing.assert_close(degrade(images, params, depth, 11), expected)
    torch.testing.assert_close(degrade(images[-1], params, None, 11), expected[-1])


def test_forward_scatter_follows_local_depth() -> None:
    image = torch.zeros(3, 21, 31)
    image[:, 10, [5, 24]] = 1
    depth = torch.zeros_like(image[0])
    depth[:, 15:] = 3
    result = degrade(image, DegradeParams(forward_scatter_sigma=0.5), depth, 0)
    torch.testing.assert_close(result[:, :, :15], image[:, :, :15])
    assert 0 < result[0, 10, 25] < result[0, 10, 24] < 1


def test_radial_light_and_channel_gains() -> None:
    image = torch.ones(3, 5, 7)
    params = DegradeParams(light_falloff=1, vignette=0.5, exposure=0.6,
                           wb_gain=(1, 0.5, 0.25))
    result = degrade(image, params, None, 0)
    torch.testing.assert_close(result[:, 2, 3], torch.tensor([0.6, 0.3, 0.15]))
    assert (result[:, 0, 0] < result[:, 2, 3]).all()


@pytest.mark.parametrize("metres", [2., 3.])
def test_extreme_turbidity_texture_and_structure(metres: float) -> None:
    x = torch.arange(96)
    fine = (x % 2).float().expand(3, 48, -1)
    coarse = (x >= 48).float().expand_as(fine)
    depth = torch.full((48, 96), metres)
    params = params_for_severity(8, np.random.default_rng(4))
    # Pair each target with its inverse to cancel common lighting and snow.
    def residual(target: torch.Tensor) -> float:
        a = degrade(target, params, depth, 7)
        b = degrade(1 - target, params, depth, 7)
        return (a - b)[:, :, 16:-16].abs().mean().item()

    assert residual(fine) < 0.001
    assert 0.01 < residual(coarse) < 0.12


def test_legacy_output_hashes() -> None:
    image = (torch.arange(3 * 45 * 52).reshape(3, 45, 52) % 251).float() / 250
    expected = [
        "225d5a7afbf864525f78eb3e76f16da883e151188d78d8e465fbaff2b04d7eb5",
        "d88c7b26a33bb51cddc0c520d9e7ee6e2f7638afe726659fee47171edf826efe",
        "da9ccfa1b90feaf94cb2ca4d5d633fb4268f39d0e961adb1a3f67ef0765e0626",
        "64b6b119fc1283c71523c7ae6c5bf64c685881f27469b7c362c42c7372f2fffd",
        "752709cf9c4b3e1957ac0438efe7f8cad47eba872f9c4dc3eb9ff67a10390a22",
        "c22fdf6a818c37e83c7643502ef529cd031c0c151f4ff11e244d0765fe148800",
    ]
    with torch.backends.mkldnn.flags(enabled=False):
        for severity, digest in enumerate(expected):
            h = hashlib.sha256()
            for held_out in (False, True):
                params = params_for_severity(severity, np.random.default_rng(27), held_out)
                h.update(degrade(image, params, None, 3).numpy().tobytes())
            assert h.hexdigest() == digest


@pytest.mark.parametrize("pattern", [False, True], ids=["directory", "glob"])
def test_murk_stats_cli(tmp_path: Path, pattern: bool) -> None:
    images = tmp_path / "images"
    images.mkdir()
    # Red/black vertical stripes and a solid green frame of a different size.
    stripes = np.zeros((30, 320, 3), np.uint8)
    stripes[:, ::2, 2] = 255
    assert cv2.imwrite(str(images / "a.png"), stripes)
    green = np.full((16, 32, 3), (0, 255, 0), np.uint8)
    assert cv2.imwrite(str(images / "b.png"), green)
    csv_path, preview = tmp_path / "stats.csv", tmp_path / "grid.jpg"
    proc = subprocess.run(
        [sys.executable, "scripts/murk_stats.py", str(images / "*.png" if pattern else images),
         "-n", "2", "--csv", str(csv_path), "--preview", str(preview)],
        capture_output=True, text=True, check=True, env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["severity"] for row in rows] == ["raw", *map(str, range(9))]
    assert all(row["samples"] == "2" for row in rows)
    assert proc.stdout.splitlines()[0].split() == list(rows[0])
    metrics = list(rows[0])[2:]
    raw = [float(rows[0][m]) for m in metrics]
    np.testing.assert_allclose(raw, [0.299 / 4, (0.65 + 0.3) * np.hypot(1, 0.5) / 2,
                                     0.25, 0.5, 0, 2 * 0.299**2], rtol=1e-5)
    assert raw == [float(rows[1][m]) for m in metrics]
    grid = cv2.imread(str(preview))
    assert grid.shape[:2] in {(3 * (24 + 20), 3 * 256), (3 * (16 + 20), 3 * 32)}
