import math
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

from murkjepa.depth.losses import depth_loss, gradient_matching, silog
from murkjepa.depth.metrics import MetricAccumulator, depth_metrics
from murkjepa.depth.teacher import DepthAnythingTeacher, align_inverse_depth, to_metric
from murkjepa.models.depth_net import build_depth_net


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("size,low,high", [("1m", 1e6, 1.8e6), ("3m", 3e6, 4.5e6)])
def test_student(size, low, high):
    model = build_depth_net(size).eval()
    assert low < sum(p.numel() for p in model.parameters()) < high
    with torch.inference_mode():
        for h, w in ((101, 151), (336, 448)):
            depth = model.predict_depth(torch.rand(1, 3, h, w))
            assert depth.shape == (1, 1, h, w)
            torch.testing.assert_close(depth, torch.full_like(depth, 2), atol=.01, rtol=0)


def test_losses():
    target = torch.arange(1., 61.).view(3, 1, 4, 5)
    pred = target.log()
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[2] = False
    target[2] = torch.nan
    assert silog(pred + 1, target, valid, lam=1).item() == pytest.approx(0, abs=1e-6)
    assert silog(pred + 1, target, valid).item() == pytest.approx(math.sqrt(.15))
    assert gradient_matching(pred, target, valid) == 0
    pred.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, logs = depth_loss(pred, target, valid)
    assert loss.dtype == torch.float32 and logs == dict(silog=0., grad=0., loss=0.)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert depth_loss(pred, target, valid & False)[0] == 0


@pytest.mark.parametrize("tensor", [True, False])
def test_alignment(tensor):
    x = np.linspace(.1, 1., 100).reshape(10, 10)
    x = np.stack([x, x[::-1]])
    s = np.array([.7, 1.1])
    t = np.array([.3, .2])
    ref = 1 / (s[:, None, None] * x + t[:, None, None])
    corrupted = ref.copy()
    corrupted[:, ::5] = 0.01
    if tensor:
        x, corrupted = map(torch.from_numpy, (x, corrupted))
    fit = align_inverse_depth(x, corrupted, corrupted > 0)
    for actual, expected in zip(fit, (s, t)):
        assert isinstance(actual, torch.Tensor if tensor else np.ndarray)
        np.testing.assert_allclose(actual, expected, atol=1e-9)
    np.testing.assert_allclose(to_metric(x, *fit), ref)
    assert np.isnan(align_inverse_depth(x[0, :2, :2], corrupted[0, :2, :2],
                                        corrupted[0, :2, :2] > 0)).all()
    result = depth_metrics(1 / x[0], ref[0], ref[0] > 0, align="affine_inv")
    assert result["absrel"] < 1e-9
    assert result["relief_rmse"] < 1e-9
    assert result["relief_corr"] == pytest.approx(1)


def test_metrics_and_accumulation():
    g = np.array([[1., 2., 0.]])
    p = np.array([[2., 2., 100.]])
    first = depth_metrics(p, g, g > 0)
    assert first == pytest.approx(dict(absrel=.5, sqrel=.5, rmse=math.sqrt(.5),
                                       log_rmse=math.log(2) / math.sqrt(2),
                                       d1=.5, d2=.5, d3=.5, relief_rmse=0., relief_corr=0., relief_gt_rms=0., n=2))
    acc = MetricAccumulator()
    acc.update(first)
    acc.update(depth_metrics(2 * g, g, g == 1, align="median"))
    acc.update(depth_metrics(p, g, g < 0))
    assert acc.compute()["count"] == 2 and acc.compute()["absrel"] == .25


def test_relief_on_masked_pixels():
    y, x = np.indices((9, 13))
    valid = (x + 2 * y) % 3 != 0
    gt = 2 + .07 * np.cos(x * y)
    plane = 1 + .02 * x - .03 * y
    pred = gt + plane
    pred[~valid] = 40
    same = depth_metrics(pred, gt, valid)
    assert same["relief_rmse"] == pytest.approx(0, abs=1e-12)
    assert same["relief_corr"] == pytest.approx(1)
    flat = depth_metrics(plane, gt, valid)
    assert flat["relief_rmse"] == pytest.approx(flat["relief_gt_rms"])
    assert flat["relief_gt_rms"] > 0
    assert flat["relief_corr"] == 0
    scaled = depth_metrics(2 * gt, gt, valid, align="median")
    assert scaled["relief_rmse"] == pytest.approx(0, abs=1e-12)
    acc = MetricAccumulator()
    acc.update(same)
    acc.update(flat)
    for key in ("relief_rmse", "relief_corr", "relief_gt_rms"):
        assert acc.compute()[key] == pytest.approx((same[key] + flat[key]) / 2)


@pytest.mark.parametrize("pretrained", [False, True])
def test_teacher(monkeypatch, pretrained):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model_id = "murkjepa/offline-tiny-teacher"
    if pretrained:
        from huggingface_hub import snapshot_download

        try:
            model_id = snapshot_download("depth-anything/Depth-Anything-V2-Small-hf",
                                         local_files_only=True)
        except OSError as exc:
            pytest.skip(f"Pretrained teacher unavailable offline: {exc}")
    try:
        teacher = DepthAnythingTeacher(model_id, 56, "cpu", pretrained=pretrained)
    except OSError as exc:
        if pretrained:
            pytest.skip(f"Pretrained teacher unavailable offline: {exc}")
        raise
    result = teacher(torch.rand(2, 3, 100, 150))
    assert result.shape == (2, 100, 150) and result.dtype == torch.float32
    assert torch.isfinite(result).all() and not result.requires_grad


def test_teacher_cache_visit(tmp_path):
    class Teacher:
        device = "cpu"

        def __call__(self, images):
            return images[:, 0]

    build = run_path(str(Path(__file__).resolve().parents[1] / "scripts/build_teacher_cache.py"))
    images = np.arange(5 * 3 * 6 * 8, dtype=np.uint8).reshape(5, 3, 6, 8)
    ref = (1 / (.6 * images[:, 0] / 255 + .25)).astype("float16")
    ref[0] = 0
    ref[2, 0] = 0
    np.save(tmp_path / "images.npy", images)
    np.save(tmp_path / "stereo.npy", ref)
    build["build_visit"](tmp_path, Teacher(), 2, .05)
    fits = np.load(tmp_path / "teacher_align.npy")
    metric = np.load(tmp_path / "teacher_depth.npy")
    np.testing.assert_allclose(fits[0], np.median(fits[1:], axis=0))
    np.testing.assert_allclose(metric, 1 / (.6 * images[:, 0] / 255 + .25), rtol=.002)
    np.testing.assert_array_equal(np.load(tmp_path / "fused.npy"), np.where(ref > 0, ref, metric))
