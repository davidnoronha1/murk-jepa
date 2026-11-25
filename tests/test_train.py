import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from murkjepa.eval.extractors import get_extractor
from murkjepa.train.augment import ViewAugment
from murkjepa.train.train import load_config, train


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("train")
    configs = {}
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for method in ("jepa", "contrastive", "temporal", "triplet"):
            c = load_config(Path(__file__).resolve().parents[1] / f"configs/train_{method}.yaml")
            c.update(source="synthetic", device="cpu", steps=3, batch=4, num_workers=0,
                     train_sites=["training"], synthetic_frames=5, T=2, size=16,
                     encoder_size="tiny", log_every=1, eval_every=2, warmup_steps=1,
                     out=str(directory / method), cache_dir=str(directory / "cache"))
            train(c)
            configs[method] = c
        yield configs
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("method", ["jepa", "contrastive", "temporal", "triplet"])
def test_three_steps(runs, method):
    out = Path(runs[method]["out"])
    with (out / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == [1, 2, 3]
    for r in rows:
        assert np.isfinite([float(r[k]) for k in ("loss", "std_mean", "eff_rank")]).all()
        assert 0 < float(r["data_wait_seconds_per_step"]) <= float(r["wall_seconds_per_step"])
        if method in ("jepa", "temporal"):
            pred, reg = float(r["pred_loss"]), float(r["reg_loss"])
            assert pred == pytest.approx(25 * float(r["pred_loss_raw"]))
            assert reg == pytest.approx(float(r["reg_loss_raw"]))
            assert pred + reg == pytest.approx(float(r["loss"]))
            assert pred / reg == pytest.approx(float(r["pred_reg_ratio"]))
    assert float(rows[-1]["gpu_seconds"]) == 0
    assert all(0 <= float(rows[-1][f"val_{kind}_r{k}"]) <= 1
               for kind in ("clean", "murk") for k in (1, 5))
    assert (out / "best.pt").is_file()
    assert EventAccumulator(str(out)).Reload().Scalars("loss")[-1].step == 3
    last = out / "last.pt"
    extractor = get_extractor(f"ckpt:{last}", "cpu")
    assert extractor.state_key() == hashlib.sha256(last.read_bytes()).hexdigest()
    z = extractor(torch.rand(3, 3, 16, 16))
    assert z.shape == (3, 256)
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)


def test_step_matching_and_resume(runs, tmp_path):
    for c in runs.values():
        state = torch.load(Path(c["out"]) / "last.pt", weights_only=True)
        assert (state["step"], state["samples_seen"]) == (3, 12)
    out = tmp_path / "resume"
    shutil.copytree(runs["jepa"]["out"], out)
    c = dict(runs["jepa"], out=out, steps=4, resume=True)
    last = train(c)
    with last.with_name("metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4]
    assert int(rows[-1]["samples_seen"]) == 16
    assert torch.load(last, weights_only=True)["step"] == 4


def test_seeded_views():
    aug = ViewAugment(16, seed=41)
    image = torch.rand(3, 28, 32)
    first = aug(image, 3, 1, 0)
    assert torch.equal(first, aug(image, 3, 1, 0))
    for key in [(4, 1, 0), (3, 2, 0), (3, 1, 1)]:
        assert not torch.equal(first, aug(image, *key))


def test_interrupted_resume_matches_uninterrupted(runs, tmp_path, monkeypatch):
    from murkjepa.train import train as module

    # SIGReg also exercises restoration of the model's random projections.
    c = dict(runs["jepa"], reg="sigreg", out=str(tmp_path / "reference"))
    expected = torch.load(train(c), weights_only=True)
    c["out"] = str(tmp_path / "interrupted")
    save = module.save

    def interrupt(path, state):
        save(path, state)
        if path.name == "last.pt":
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(module, "save", interrupt)
        with pytest.raises(InterruptedError):
            train(c)
    actual = torch.load(train(dict(c, resume=True)), weights_only=True)
    for key, tensor in expected["model"].items():
        torch.testing.assert_close(actual["model"][key], tensor, atol=0, rtol=0)
