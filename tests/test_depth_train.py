import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from murkjepa.depth.cache import DepthFrames
from murkjepa.depth.dataset import DepthTrainExamples, murk_view
from murkjepa.models.depth_net import build_depth_net
from murkjepa.train.depth_train import load_depth_config, load_depth_student, train_depth


CONFIG = Path(__file__).resolve().parents[1] / "configs/depth_base.yaml"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_visit(path, site):
    path.mkdir()
    y, x = np.indices((48, 64))
    pixels = np.stack((x, y, x+y)).astype(np.uint8)
    images = np.stack([pixels + i for i in range(12)])
    fused = (1 + images[:, 2].astype(np.float32) / 32).astype(np.float16)
    stereo = fused.copy()
    stereo[:, ::3, ::2] = 0
    stereo[0, 2:] = 0
    stereo[1, 8:] = 0
    for key, array in dict(images=images, stereo=stereo, fused=fused, teacher_depth=fused+1).items():
        np.save(path / f"{key}.npy", array)
    with (path / "frames.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("index", "visit", "site", "valid_frac"))
        for i, depth in enumerate(stereo):
            writer.writerow((i, path.stem, site, (depth > 0).mean()))
    (path / "intrinsics.json").write_text(json.dumps(dict(H=48, W=64)))
    (path / "done").touch()


@pytest.fixture
def setup(tmp_path):
    train_dir = tmp_path / "anonymous_s48"
    make_visit(train_dir, "train")
    make_visit(tmp_path / "val_a_s48", "")
    # Held-out caches must never be opened, even to inspect their manifest.
    held_out = tmp_path / "heldout_a_s48"
    held_out.mkdir()
    (held_out / "done").touch()
    config = load_depth_config(CONFIG, ["size=48", "crop=32", "model_size=1m", "train_sites=[train]",
                                       "val_site=val", "test_site=heldout", "device=cpu", "num_workers=0",
                                       "steps=6", "eval_every=3", "log_every=2", "val_stride=3",
                                       "warmup_steps=2", "batch=4"])
    return dict(config, cache_root=tmp_path, out=tmp_path/"run"), train_dir


@pytest.mark.parametrize("kind,length", [("fused", 11), ("stereo", 10), ("teacher", 11)])
def test_examples(setup, kind, length):
    config, path = setup
    examples = DepthTrainExamples(DepthFrames([path]), dict(config, target=kind, severity_range=[7, 7],
                                                           student_clean_prob=0.))
    assert len(examples) == length
    student, clean, target, valid = example = examples[2, 3]
    assert student.shape == clean.shape == (3, 32, 32)
    assert target.shape == valid.shape == (1, 32, 32)
    assert student.dtype == clean.dtype == target.dtype == torch.float32 and valid.dtype == torch.bool
    assert student.min() >= 0 and student.max() <= 1 and not torch.equal(student, clean)
    expected = 1 + clean[2:3].mul(255).round() / 32 + int(kind == "teacher")
    torch.testing.assert_close(target[valid], expected[valid])
    assert torch.equal(valid, target > 0)
    assert bool(valid.all()) == (kind != "stereo")
    assert all(torch.equal(a, b) for a, b in zip(example, examples[2, 3]))
    assert not torch.equal(clean, examples[3, 3][1])


def test_clean_and_murk(setup):
    config, path = setup
    frames = DepthFrames([path])
    for options in (dict(severity_range=[0, 0], student_clean_prob=0.),
                    dict(severity_range=[8, 8], student_clean_prob=1.)):
        student, clean, target, _ = DepthTrainExamples(frames, dict(config, **options))[1, 2]
        assert torch.equal(clean, student)
    depth = target[0]
    assert torch.equal(murk_view(clean, depth, 0, 21), clean)
    assert torch.equal(murk_view(clean, depth, 8, 21), murk_view(clean, depth, 8, 21))
    assert not torch.equal(murk_view(clean, depth, 8, 21), murk_view(clean, depth, 8, 22))
    (path / "fused.npy").unlink()
    for kind in ("fused", "teacher"):
        with pytest.raises(FileNotFoundError, match="fused.npy"):
            DepthTrainExamples(frames, dict(config, target=kind))
    stereo_only = DepthTrainExamples(frames, dict(config, target="stereo", severity_range=[5, 5],
                                                 student_clean_prob=0.))
    assert torch.isfinite(stereo_only[0, 0][0]).all()


def test_train_resume(setup):
    c, _ = setup
    last = train_depth(c)
    assert last == c["out"] / "last.pt"
    with pytest.raises(FileExistsError):
        train_depth(c)
    with pytest.raises(ValueError, match="Resume config"):
        train_depth(dict(c, resume=True, silog_lambda=.5))
    assert train_depth(dict(c, resume=True, steps=8)) == last
    with (c["out"] / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["step"]) for row in rows] == [2, 3, 4, 6, 8]
    assert [bool(row["params"]) for row in rows] == [True, False, False, False, False]
    assert int(rows[-1]["samples_seen"]) == 32
    evaluated = [row for row in rows if row["val_score"]]
    assert [int(row["step"]) for row in evaluated] == [3, 6, 8]
    for row in evaluated:
        for s in c["val_severities"]:
            assert 0 <= float(row[f"val_d1_s{s}"]) <= 1
            assert float(row[f"val_absrel_median_s{s}"]) >= 0
            assert float(row[f"val_relief_s{s}"]) >= 0
        expected = [(float(row[f"val_absrel_s{s}"]) + float(row[f"val_relief_s{s}"]) / .1) / 2
                    for s in c["val_severities"]]
        assert float(row["val_score"]) == pytest.approx(np.mean(expected))
    best = min(evaluated, key=lambda row: float(row["val_score"]))
    best_ck = torch.load(c["out"] / "best.pt", weights_only=True)
    assert best_ck["step"] == int(best["step"]) and best_ck["best"] == float(best["val_score"])
    model = load_depth_student(last)
    ck = torch.load(last, weights_only=True)
    assert ck["step"] == 8 and ck["best"] == best_ck["best"] and ck["gpu_seconds"] == 0
    assert not model.training
    with torch.inference_mode():
        pred = model.predict_depth(torch.zeros(2, 3, 48, 64))
    assert pred.shape == (2, 1, 48, 64) and torch.all(pred > 0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, ck["model"][key])


def test_mixed_fine_tuning(setup, tmp_path):
    c, _ = setup
    root = tmp_path / "flsea"

    def make_manifest(scene, name):
        rows = []
        for i in range(4):
            image = Path(scene) / "imgs" / f"{i}.tiff"
            depth = Path(scene) / "depth" / f"{i}_SeaErra_abs_depth.tif"
            for path in (image, depth):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(root / image), np.full((24, 40, 3), i, dtype=np.uint8))
            target = np.full((24, 40), 2. + i, dtype=np.float32)
            target[:, -3:] = 0
            assert cv2.imwrite(str(root / depth), target)
            rows.append(f"{image} {depth}")
        manifest = root / name
        manifest.write_text("\n".join(rows))
        return manifest

    train = make_manifest("canyons/flatiron", "train.txt")
    val = make_manifest("red_sea/validation", "val.txt")
    initial = tmp_path / "initial.pt"
    torch.save({"model": build_depth_net("1m").state_dict()}, initial)
    c = dict(c, init_checkpoint=initial, flsea_train_manifest=train, flsea_val_manifest=val,
             steps=3, eval_every=3, val_severities=[0])
    with pytest.raises(ValueError, match="disjoint"):
        train_depth(dict(c, flsea_val_manifest=train))
    last = train_depth(c)
    train_depth(dict(c, resume=True, steps=4))
    state = torch.load(last, weights_only=True)
    assert state["step"] == 4
    assert len(state["flsea_manifest_sha256"]) == 2
    with (c["out"] / "metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))[-1]
    assert float(metrics["val_flsea_absrel"]) > 0.0
    assert float(metrics["val_mixed_score"]) == pytest.approx(
        (float(metrics["val_flsea_absrel"]) + float(metrics["val_absrel_s0"])) / 2
    )
