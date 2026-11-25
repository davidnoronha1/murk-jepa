import csv

import numpy as np
import pytest
import timm
import torch
from torch.nn import functional as F

from murkjepa.eval.extractors import IMAGENET_MEAN, IMAGENET_STD, get_extractor
from murkjepa.train import train as training
from murkjepa.train.augment import ViewAugment


def test_paired_crop(monkeypatch):
    aug = ViewAugment(28, severity_range=(8, 8), seed=71)
    image = torch.rand(3, 40, 52)
    clean, target = aug.distill_pair(image, 0, 1, 1.)
    torch.testing.assert_close(clean, target)
    murked, target_again = aug.distill_pair(image, 0, 1, 0.)
    torch.testing.assert_close(target_again, target)
    assert not torch.allclose(murked, target)
    # Replace only the water transform to identify exactly which pixels enter it.
    monkeypatch.setattr(aug, "murk", lambda x, seed: x + 1)
    marked, target = aug.distill_pair(image, 0, 1, 0.)
    torch.testing.assert_close(marked, target + 1)


@pytest.mark.parametrize("method", ["distill_jepa", "distill_contrastive"])
def test_distillation(tmp_path, monkeypatch, method):
    create = timm.create_model
    teachers = []
    initial = []
    inputs = []

    def tiny_teacher(name, *, pretrained, **kwargs):
        assert name == "vit_small_patch14_dinov2" and pretrained is False
        teacher = create(name, pretrained=False, depth=1, embed_dim=48, num_heads=3, **kwargs)
        teachers.append(teacher)
        initial.extend(p.detach().clone() for p in teacher.parameters())

        def observe(model, args):
            assert not model.training and not torch.is_grad_enabled()
            assert torch.is_autocast_enabled("cpu")
            inputs.append(args[0].clone())

        teacher.register_forward_pre_hook(observe)
        return teacher

    monkeypatch.setattr(timm, "create_model", tiny_teacher)
    clean = []
    augment = ViewAugment.distill_pair

    def observe_pair(self, *args):
        student, target = augment(self, *args)
        assert not torch.allclose(student, target)
        clean.append(target)
        return student, target

    monkeypatch.setattr(ViewAugment, "distill_pair", observe_pair)
    c = training.load_config(f"configs/train_{method}.yaml",
                             ["teacher=vit_small_patch14_dinov2", "teacher_pretrained=false",
                              "teacher_size=28", "student_clean_prob=0", "severity_range=[8,8]"])
    c.update(device="cpu", source="synthetic", encoder_size="tiny", size=16, batch=4,
             synthetic_frames=5, train_sites=["training"], num_workers=0, steps=3,
             log_every=1, eval_every=2, out=tmp_path / "out", cache_dir=tmp_path / "cache")
    if method == "distill_jepa":
        c.update(reg_weight=0.01, predictor_hidden=32)
    else:
        c.update(learnable_temperature=True)

    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        last = training.train(c)
        state = torch.load(last, weights_only=True)
        assert state["step"] == 3 and state["samples_seen"] == 12
        assert last.with_name("best.pt").is_file()
        with last.with_name("metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["step"]) for r in rows] == [1, 2, 3]
        assert all(np.isfinite(float(r["loss"])) for r in rows)
        assert int(rows[-1]["teacher_params"]) == sum(p.numel() for p in initial)
        assert float(rows[-1]["teacher_gpu_seconds"]) == state["teacher_gpu_seconds"] == 0.
        if method == "distill_jepa":
            assert float(rows[-1]["reg_loss"]) > 0
            for kind in ("clean", "murk"):
                assert 0 <= float(rows[-1][f"val_pred_{kind}_r1"]) <= 1
        else:
            assert state["model"]["log_scale"].item() != pytest.approx(-np.log(.07), abs=1e-7)

        assert len(teachers) == 1 and len(inputs) == 3
        for before, after in zip(initial, teachers[0].parameters(), strict=True):
            assert not after.requires_grad and after.grad is None
            assert torch.equal(before, after)
        resized = F.interpolate(torch.stack(clean), size=(28, 28), mode="bilinear",
                                align_corners=False, antialias=True)
        mean, std = [torch.tensor(x).view(1, 3, 1, 1) for x in (IMAGENET_MEAN, IMAGENET_STD)]
        torch.testing.assert_close(torch.cat(inputs), (resized - mean) / std)
        keys = []
        for prefix, dim in (("ckpt", 256), ("ckpt_pred", 48)):
            extractor = get_extractor(f"{prefix}:{last}", "cpu")
            desc = extractor(torch.stack(clean[:3]))
            assert desc.shape == (3, dim)
            np.testing.assert_allclose(np.linalg.norm(desc, axis=1), 1, atol=1e-5)
            keys.append(extractor.state_key())
        assert keys[0] != keys[1]
    finally:
        torch.set_num_threads(old_threads)
