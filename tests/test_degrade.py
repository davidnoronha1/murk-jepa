"""Check underwater image formation, sampling and dataset augmentation."""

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
    for severity in range(6):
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
                         for s in range(1, 6)])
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
