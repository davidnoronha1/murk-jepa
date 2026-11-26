import csv
import pickle

import numpy as np
import pytest
import timm
import torch

from murkjepa.degrade import degrade, params_for_severity
from murkjepa.degrade.gpu import degrade_batch
from murkjepa.train.datasets import TrainExamples, collate_raw, source
from murkjepa.train.gpu_augment import gpu_augment, step_generator
from murkjepa.train.train import load_config, loader, train


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def rng(step=0):
    return step_generator("cpu", 37, step)


@pytest.mark.parametrize("held_out", [False, True])
def test_degrade_reference(held_out):
    images = torch.rand(12, 3, 45, 52, generator=rng())
    clean = images.flatten(1).std(1).mean()
    previous = clean
    for level in range(9):
        levels = torch.full((len(images),), level)
        out = degrade_batch(images, levels, None, rng(), held_out)
        assert out.shape == images.shape and out.amin() >= 0 and out.amax() <= 1
        assert torch.equal(out, degrade_batch(images, levels, None, rng(), held_out))
        if level == 0:
            assert torch.equal(images, out)
            continue
        reference = torch.stack([
            degrade(x, params_for_severity(level, np.random.default_rng(i), held_out), None, i)
            for i, x in enumerate(images)
        ]).flatten(1).std(1).mean()
        contrast = out.flatten(1).std(1).mean()
        torch.testing.assert_close(clean - contrast, clean - reference, rtol=.15, atol=0)
        # Also compare the residual contrast after heavy degradation.
        torch.testing.assert_close(contrast, reference, rtol=.15, atol=0)
        if not held_out:
            assert contrast < previous
        previous = contrast


def test_mixed_depth():
    images = torch.rand(3, 3, 28, 42, generator=rng())
    levels = torch.tensor([0, 4, 8])
    depth = torch.linspace(0, 6, 42).expand(3, 28, 42)
    actual = degrade_batch(images, levels, depth, rng())
    assert torch.equal(actual[0], images[0])
    assert torch.equal(actual, degrade_batch(images, levels, depth, rng()))
    assert not torch.equal(actual, degrade_batch(images, levels, None, rng()))


def test_views():
    images = torch.randint(256, (4, 3, 32, 45), dtype=torch.uint8, generator=rng())
    kwargs = dict(size=22, severity_range=(8, 8))
    student, clean = gpu_augment(images, generator=rng(), clean_prob=0., **kwargs)
    assert student.shape == clean.shape == (4, 3, 22, 22)
    assert not torch.equal(clean, student)
    repeat, teacher = gpu_augment(images, generator=rng(), clean_prob=1., **kwargs)
    assert torch.equal(clean, repeat) and torch.equal(clean, teacher)
    assert torch.equal(student, gpu_augment(images, generator=rng(), clean_prob=0., **kwargs)[0])
    assert not torch.equal(clean, gpu_augment(images, generator=rng(1), clean_prob=1., **kwargs)[1])


def test_mixed_frame_sizes():
    samples = [((np.full((3, h, w), value, np.uint8),), (i,))
               for i, (h, w, value) in enumerate([(19, 34, 100), (42, 20, 200)])]
    frames, sizes, _ = collate_raw(samples)
    clean = gpu_augment(frames[:, 0], 30, (0, 0), rng(), sizes=sizes[:, 0])
    expected = torch.tensor([100, 200]).reshape(2, 1, 1, 1) / 255
    torch.testing.assert_close(clean, expected.expand_as(clean))


def test_raw_cache(tmp_path):
    c = load_config("configs/train_jepa.yaml")
    c.update(source="synthetic", augment_device="torch", synthetic_frames=3,
             size=16, cache_dir=tmp_path, num_workers=0)
    ds = TrainExamples(source(c), c)
    assert not ds.frames.maps
    sample = ds[0, 1]
    frames, sizes, indices = collate_raw([sample])
    assert frames.dtype == torch.uint8 and sizes.tolist() == [[[16, 16]]]
    assert indices.tolist() == [[1]]
    assert next(iter(ds.frames.maps.values())).mode == "r"
    assert not pickle.loads(pickle.dumps(ds)).frames.maps
    # Decode once in the main process, then pass only paths to the forkserver worker.
    batches = loader(ds, [[(0, 1)]], dict(c, num_workers=1, device="cpu"), collate_fn=collate_raw)
    for actual, expected in zip(next(iter(batches)), (frames, sizes, indices)):
        assert torch.equal(actual, expected)
    validation = loader(ds, [], dict(c, num_workers=8), validation=True)
    assert validation.num_workers == 2 and not validation.persistent_workers


@pytest.mark.parametrize("method", ["jepa", "contrastive", "temporal", "triplet",
                                    "distill_jepa", "distill_contrastive"])
def test_three_steps(tmp_path, monkeypatch, method):
    c = load_config(f"configs/train_{method}.yaml")
    c.update(source="synthetic", device="cpu", augment_device="torch", steps=3, batch=4,
             size=16, T=2, train_sites=["training"], synthetic_frames=5, encoder_size="tiny",
             num_workers=0, log_every=1, eval_every=3, out=tmp_path / "run", cache_dir=tmp_path / "cache")
    if method.startswith("distill"):
        create = timm.create_model
        monkeypatch.setattr(timm, "create_model", lambda name, **kw:
                            create(name, depth=1, embed_dim=48, num_heads=3, **kw))
        c.update(teacher="vit_small_patch14_dinov2", teacher_pretrained=False, teacher_size=28)
    checkpoint = train(c)
    assert torch.load(checkpoint, weights_only=True)["step"] == 3
    with checkpoint.with_name("metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in rows] == [1, 2, 3]
    assert all(np.isfinite(float(row["loss"])) for row in rows)
    assert 0 <= float(rows[-1]["val_murk_r1"]) <= 1
