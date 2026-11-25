import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from murkjepa.data.image_cache import CachedImages, build_image_cache
from murkjepa.data.positives import footprint_positives
from scripts.feasibility import comparisons
from murkjepa.data.sealoc import SealocDataset


@pytest.fixture
def survey(tmp_path):
    shutil.copytree(Path(__file__).parent / "fixtures/sealoc", tmp_path / "meta")
    folder = tmp_path / "images" / "reef_2010_images_grayworld" / "arbitrary"
    folder.mkdir(parents=True)
    bgr = np.zeros((12, 20, 3), dtype=np.uint8)
    bgr[:, 4:16, 2] = 255
    for i in [1, 2, 3, 5, 6, 7, 8]:
        assert cv2.imwrite(str(folder / f"frame{i}.PNG"), bgr)
    return tmp_path, folder


def test_adapter(survey):
    root, folder = survey
    options = dict(cache_dir=root / "cache", size=6)
    ds = SealocDataset(root, **options)
    assert len(ds) == 5
    assert ds.site_id(0) == "reef" and ds.survey_id(0) == "reef_2010"
    assert ds.site_id(3) == "bank" and ds.survey_id(4) == "bank_2013"
    assert ds.timestamp(0) == 1262304001
    assert ds.depth(0) is None
    assert ds.altitude(0) == 2.5 and ds.backscatter(0) == .031
    pose = ds.pose(0)
    np.testing.assert_allclose(pose[:3, :3], [[0,-1,0],[1,0,0],[0,0,1]], atol=1e-8)
    np.testing.assert_allclose(ds.pose(1)[:3, 3] - pose[:3, 3], [9.62977,0,2], atol=.001)
    np.testing.assert_allclose(ds.footprint(0)[0], pose[:2, 3])
    np.testing.assert_allclose(ds.pose(3)[:3, 3], 0)
    rgb = ds.image(0)
    assert rgb.shape == (3, 6, 6) and rgb.dtype == torch.float32
    assert (rgb[0] == 1).all() and (rgb[1:] == 0).all()
    view = SealocDataset(root, sites=["reef"], visits=["reef_2012"], require_images=False, **options)
    assert len(view) == 2
    np.testing.assert_array_equal(view.pose(0), ds.pose(2))
    with pytest.raises(FileNotFoundError, match="frame4"):
        view.image(1)
    shutil.copy(folder / "frame3.PNG", folder / "frame4.PNG")
    assert len(SealocDataset(root, **options)) == 6


def test_full_frame_cache(survey, monkeypatch):
    root, folder = survey
    pixels = np.zeros((1024, 1360, 3), dtype=np.uint8)
    pixels[:, :50, 2] = pixels[:, -50:, 0] = 255
    assert cv2.imwrite(str(folder / "frame1.PNG"), pixels)
    options = dict(size=448, cache_dir=root / "cache")
    full = SealocDataset(root, frame="full", **options)
    crop = SealocDataset(root, **options)
    frames = build_image_cache(full, [0], 448, root / "pixels", 0)
    assert frames.shape == (1, 3, 448, 588)
    image = CachedImages(frames)[0]
    torch.testing.assert_close(image, full.image(0), atol=0, rtol=0)
    assert image[0, :, 0].min() == image[2, :, -1].min() == 1
    assert crop.image(0).max() == 0
    assert build_image_cache(crop, [0], 448, root / "pixels", 0).filename != frames.filename
    monkeypatch.setattr(full, "image", lambda i: pytest.fail("decoded on cache hit"))
    assert build_image_cache(full, [0], 448, root / "pixels", 0).filename == frames.filename


def test_sweep_valid_queries(survey):
    root, _ = survey
    ds = SealocDataset(root, cache_dir=root / "cache")
    history = [([0, 1], np.eye(2))]
    _, _, labels = next(comparisons(ds, [2], history, "pairwise", [.1, .32, .34], [0, 5, 20]))
    assert [sum(map(bool, labels[f"footprint_iou_{t}"])) for t in (.1, .32, .34)] == [1, 1, 0]
    assert labels["pose_0m"][0] <= labels["pose_5m"][0] <= labels["pose_20m"][0]


def test_footprints(survey):
    root, _ = survey
    ds = SealocDataset(root, cache_dir=root / "cache")
    # Half-width shift gives IoU = 1/3. DB positions differ from dataset indices.
    assert footprint_positives(ds, [2, 4], [3, 1, 0], .32) == [{2}, {0}]
    assert footprint_positives(ds, [2], [0], .34) == [set()]
    assert footprint_positives(ds, [4], [3], 1.) == [{0}]
    assert footprint_positives(ds, [2], []) == [set()]


def test_feasibility_cpu(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    config = tmp_path / "tiny.yaml"
    config.write_text("synthetic_sites: 2\nsynthetic_visits: 3\nsynthetic_frames: 4\n")
    cmd = [sys.executable, str(repo / "scripts/feasibility.py"), "--synthetic", "--config",
           str(config), "--device", "cpu", "--protocol", "pooled", "--num-workers", "1",
           "--backbone", "resnet18", "--no-pretrained",
           "--size", "32", "--batch", "2", "--max-per-visit", "2", "--out", str(tmp_path)]
    env = dict(os.environ, PYTHONPATH=str(repo / "src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MPLCONFIGDIR=str(tmp_path / "mpl"))
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True, timeout=120)
    assert "recall@10" in result.stdout
    report = pd.read_csv(tmp_path / "recall.csv")
    assert len(json.loads((tmp_path / "recall.json").read_text())) == len(report) == 36
    assert set(report.severity) == set(range(6))
    assert set(report.criterion) == {"pose_5m", "footprint_iou_0.1"}
    assert (report[report.site == "overall"].n_queries == 8).all()
    assert (report.n_valid == report.n_queries).all()
    assert (report["recall@1"] <= report["recall@5"]).all()
    assert (report["recall@10"] == 1).all()
    assert (tmp_path / "recall_at_1.png").read_bytes().startswith(b"\x89PNG")
    caches = list((tmp_path / "features").glob("*.npy"))
    assert len(caches) == 2 * (3 + 2 * 5)
    for path in caches:
        arr = np.load(path)
        assert arr.shape == (2, 512)
        np.testing.assert_allclose(np.linalg.norm(arr, axis=1), 1, atol=1e-5)
