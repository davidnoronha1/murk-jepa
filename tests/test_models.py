"""Tests for the self-supervised models and their diagnostics."""

import math

import pytest
import torch
from torch.nn import functional as F

from murkjepa.eval.compute import profile
from murkjepa.eval.probes import collapse_stats
from murkjepa.models import (
    ActionMLPPredictor, GRUPredictor, InfoNCE, JEPA, MLPPredictor, SmallCNN, build_encoder,
)
from murkjepa.models.regularizers import effective_rank, sigreg, vicreg


@pytest.fixture(autouse=True)
def reproducible_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("millions", [1, 3, 5, 15])
def test_encoder_budget(millions):
    model = build_encoder(f"{millions}m")
    count = sum(p.numel() for p in model.parameters())
    assert count == pytest.approx(millions * 1e6, rel=0.30)
    x = torch.rand(2, 3, 32, 48)
    with torch.no_grad():
        assert model(x).shape == (2, 256)
        assert model.feature_map(x).shape[2:] == (2, 3)


def tiny_encoder():
    return SmallCNN(width=4, depth_blocks=(1, 1), emb_dim=8)


@pytest.mark.parametrize("reg", ["vicreg", "sigreg", "none"])
def test_jepa(reg):
    model = JEPA(tiny_encoder(), MLPPredictor(8, 16), reg=reg, ema=0.8, reg_weight=0.4)
    model.train()
    x, y = torch.rand(2, 4, 3, 16, 16)
    loss, logs = model.loss(x, y)
    assert logs["loss"] == pytest.approx(logs["pred_loss"] + logs["reg_loss"])
    assert logs["pred_loss"] == pytest.approx(25 * logs["pred_loss_raw"])
    assert logs["reg_loss"] == pytest.approx(0.4 * logs["reg_loss_raw"])
    assert logs["eff_rank"] >= 1 and logs["std_mean"] > 0
    loss.backward()
    assert model.context_encoder.p.grad.abs() > 0
    assert all(p.grad is not None for p in model.predictor.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.target_encoder.parameters())
    target = model.target_encoder.fc.weight
    before = target.clone()
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    torch.testing.assert_close(target, before)
    model.update_target()
    assert not torch.equal(target, before)
    torch.testing.assert_close(target, before.lerp(model.context_encoder.fc.weight, 0.2))
    torch.testing.assert_close(model.embed(x).norm(dim=-1), torch.ones(4))


@pytest.mark.parametrize(("sign", "expected"), [(1, 0), (-1, 4)])
def test_cosine_endpoints(sign, expected):
    model = JEPA(torch.nn.Identity(), torch.nn.Identity(), reg="none")
    x = torch.randn(4, 8)
    _, logs = model.loss(x, sign * x)
    assert logs["pred_loss_raw"] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("kind", ["mse", "smooth_l1_legacy"])
def test_prediction_reduction_and_stop_gradient(kind):
    model = JEPA(torch.nn.Identity(), torch.nn.Identity(), reg="none", pred_loss=kind)
    x, y = (torch.randn(4, 8, requires_grad=True) for _ in range(2))
    loss, _ = model.loss(x, y)
    expected = ((x - y).square().sum(dim=-1).mean() if kind == "mse" else
                F.smooth_l1_loss(F.normalize(x), F.normalize(y)))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert x.grad is not None and y.grad is None


@pytest.mark.parametrize("reg", ["vicreg", "sigreg"])
def test_initial_loss_balance(reg):
    model = JEPA(torch.nn.Linear(8, 8), MLPPredictor(8, 16), reg=reg)
    x, y = torch.randn(2, 64, 8)
    _, logs = model.loss(x, y)
    assert 0.1 < logs["pred_reg_ratio"] < 10
    if reg == "vicreg":
        assert logs["reg_loss"] == pytest.approx(vicreg(model.context_encoder(x)).item())


def test_temporal_and_action_predictors():
    model = JEPA(tiny_encoder(), GRUPredictor(8, 12))
    seq = torch.rand(3, 4, 3, 16, 16, requires_grad=True)
    loss, _ = model.loss_temporal(seq, torch.rand_like(seq[:, 0]))
    loss.backward()
    assert torch.all(seq.grad.abs().sum(dim=(0, 2, 3, 4)) > 0)
    assert all(p.grad is not None for p in model.predictor.parameters())
    z, a = torch.randn(3, 8), torch.randn(3, 2)
    pred = ActionMLPPredictor(8, 2)
    assert pred(z, a).shape == z.shape
    pred(z, a).sum().backward()
    assert all(p.grad is not None for p in pred.parameters())


def test_nt_xent():
    model = InfoNCE(tiny_encoder(), proj_dim=5).eval()
    a, b = torch.rand(2, 3, 3, 16, 16)
    loss, logs = model.loss(a, b)
    z = F.normalize(model.projector(model.encoder(torch.cat((a, b)))))
    scores = z @ z.T / model.temperature
    expected = torch.stack([
        scores[i, torch.arange(6) != i].logsumexp(0) - scores[i, (i + 3) % 6]
        for i in range(6)
    ]).mean()
    torch.testing.assert_close(loss, expected)
    assert logs["loss"] == pytest.approx(loss.item())
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    assert model.embed(a).shape == (3, 8)
    torch.testing.assert_close(model.embed(a).norm(dim=1), torch.ones(3))


def test_embedding_statistics():
    constant = torch.ones(20, 8)
    stats = collapse_stats(constant)
    assert stats == pytest.approx({"std_mean": 0, "std_min": 0, "eff_rank": 1}, abs=1e-4)
    assert effective_rank(torch.zeros_like(constant)) == 1
    assert effective_rank(torch.eye(8)) == pytest.approx(8)
    assert vicreg(constant) > 24
    gaussian = torch.randn(1024, 8)
    assert vicreg(gaussian) < 2
    assert sigreg(gaussian, 32) < 0.01
    assert sigreg(constant, 32) > 0.1


def test_profile():
    model = tiny_encoder()
    report = profile(model, input_shape=(1, 3, 16, 16))
    assert set(report) == {"params", "gflops", "peak_vram_mb", "latency_ms_bs1", "latency_ms_bs32"}
    assert report["params"] == sum(p.numel() for p in model.parameters())
    assert all(math.isfinite(v) and v > 0 for k, v in report.items() if k != "peak_vram_mb")
    assert (report["peak_vram_mb"] > 0) == torch.cuda.is_available()
    assert model.training
