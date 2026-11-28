from pathlib import Path

import numpy as np
import pytest
import torch


def test_target_loss_balances_instances_and_ignores_background(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_depth_sauvc import target_depth_loss

    log_prediction = torch.tensor([[[[1., 1., 1., 2., 9., 9.]]]], requires_grad=True)
    reference = torch.ones_like(log_prediction)
    valid = torch.tensor([[[[True, True, True, True, True, False]]]])
    instance = torch.tensor([[[[1, 1, 1, 2, 0, 2]]]])
    loss = target_depth_loss(log_prediction, reference, valid, instance, max_id=2)
    assert loss.item() == pytest.approx((.9 + 1.9) / 2)
    loss.backward()
    np.testing.assert_allclose(log_prediction.grad.flatten(), [1/6, 1/6, 1/6, .5, 0, 0])


def test_gate_pose_recovers_known_axial_depth(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_sauvc_targets import gate_pose

    camera = dict(fx=900, fy=900, cx=960, cy=600)
    posts = [(960 - 900 * .75 / 3, 600 - 900 * .52 / 3, 900 * 1.04 / 3),
             (960 + 900 * .75 / 3, 600 - 900 * .52 / 3, 900 * 1.04 / 3)]
    _, position, residual = gate_pose(posts, camera)
    np.testing.assert_allclose(position, [0, 0, 3], atol=1e-6)
    assert residual < 1e-6
