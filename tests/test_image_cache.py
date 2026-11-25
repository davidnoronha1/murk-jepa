import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from murkjepa.data.image_cache import CachedImages, build_image_cache
from murkjepa.data.sealoc import SealocDataset
from murkjepa.data.synthetic import SyntheticPlaceDataset
from murkjepa.degrade import degrade, params_for_severity
from scripts.feasibility import VisitBatches, features, frame_info


@pytest.fixture
def survey(tmp_path):
    shutil.copytree(Path(__file__).parent / "fixtures/sealoc", tmp_path / "meta")
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(42)
    for i in range(1, 9):
        pixels = rng.integers(256, size=(39, 51, 3), dtype=np.uint8)
        assert cv2.imwrite(str(images / f"frame{i}.PNG"), pixels)
    return SealocDataset(tmp_path, size=32, cache_dir=tmp_path / "index")


def test_round_trip_and_reuse(survey, tmp_path, monkeypatch):
    directory = tmp_path / "pixels"
    indices = [2, 1, 0, 2]
    frames = build_image_cache(survey, indices, 32, directory, 2)
    assert isinstance(frames, np.memmap)
    assert frames.dtype == np.uint8 and frames.shape == (4, 3, 32, 32)
    cached = CachedImages(frames)
    assert len(cached) == len(indices)
    for pos, i in enumerate(indices):
        torch.testing.assert_close(cached[pos], survey.image(i), atol=0, rtol=0)
    monkeypatch.setattr(survey, "image", lambda i: pytest.fail("decoded on cache hit"))
    reused = build_image_cache(survey, indices, 32, directory, 0)
    assert reused.filename == frames.filename
    assert np.array_equal(frames, reused)


def test_validation_and_fingerprint(tmp_path):
    ds = SyntheticPlaceDataset(1, 2, 3, 16, seed=5)
    frames = build_image_cache(ds, [0, 1], 16, tmp_path, 0)
    torch.testing.assert_close(CachedImages(frames)[0], ds.image(0), atol=0.5/255, rtol=0)
    path = Path(frames.filename)
    sidecar = path.with_suffix(".json")
    manifest = json.loads(sidecar.read_text())
    wrong = dict(manifest, labels=manifest["labels"][::-1])
    sidecar.write_text(json.dumps(wrong))
    np.load(path, mmap_mode="r+")[0] = 0
    rebuilt = build_image_cache(ds, [0, 1], 16, tmp_path, 0)
    assert json.loads(sidecar.read_text()) == manifest
    torch.testing.assert_close(CachedImages(rebuilt)[0], ds.image(0), atol=0.5/255, rtol=0)
    reordered = build_image_cache(ds, [1, 0], 16, tmp_path, 0)
    other = SyntheticPlaceDataset(1, 2, 3, 16, seed=6)
    reseeded = build_image_cache(other, [0, 1], 16, tmp_path, 0)
    assert len({m.filename for m in (frames, reordered, reseeded)}) == 3


def test_worker_degradation_matches_serial_seed(survey, tmp_path):
    indices = [3, 0, 2, 1]
    keys = frame_info(survey, indices)
    args = dict(size=32, out=tmp_path, cache_dir=tmp_path / "images-cache", batch=2, seed=13)
    serial, parallel = [VisitBatches(survey, indices, keys, SimpleNamespace(**args, num_workers=n))
                        for n in (0, 2)]
    for severity in (0, 4, 2):
        actual = torch.cat(list(parallel.batches(severity)))
        torch.testing.assert_close(actual, torch.cat(list(serial.batches(severity))), atol=0, rtol=0)
        for pos, i in enumerate(indices):
            image = survey.image(i)
            if severity:
                seed = int.from_bytes(hashlib.sha256(json.dumps(
                    [args["seed"], keys[pos][0], severity]).encode()).digest()[:8], "big")
                params = params_for_severity(severity, np.random.default_rng(seed))
                altitude = survey.altitude(i)
                depth = image.new_full(image.shape[-2:], altitude) if altitude is not None else None
                image = degrade(image, params, depth, seed)
            torch.testing.assert_close(actual[pos], image, atol=0, rtol=0)


def test_existing_features_skip_pixel_cache(survey, tmp_path):
    import timm

    indices = [2, 0]
    identities = frame_info(survey, indices)
    args = SimpleNamespace(out=tmp_path, backbone="resnet18", pretrained=False, seed=3,
                           size=32, synthetic=False, synthetic_frames=4, synthetic_visits=2)
    signature = (1, "resnet18", timm.__version__, False, 3, 32, "cpu", False, 4, 2, 5, identities)
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    directory = tmp_path / "features"
    directory.mkdir()
    expected = np.eye(2, dtype=np.float32)
    np.save(directory / f"{key}.npy", expected)
    visit = VisitBatches(survey, indices, identities, args)
    actual = features(visit, 5, None, args, torch.device("cpu"))
    np.testing.assert_array_equal(actual, expected)
    assert not (tmp_path / "cache").exists()
