import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from murkjepa.data.sealoc import SealocDataset
from murkjepa.depth.cache import DepthFrames, build_visit_cache
from murkjepa.depth.stereo import SGBMParams, StereoCalib, calib_for, load_stereo_index, stereo_depth


@pytest.mark.parametrize("slope", [0., .8])
def test_textured_plane(slope):
    w, h = 640, 480
    K = np.array([[800., 0, 315], [0, 800., 242], [0, 0, 1.]])
    R = cv2.Rodrigues(np.array([.01, -.02, .006]))[0]
    C = np.array([[.07], [.002], [.003]])
    d = np.array([.10, -.025, .001, -.002, 0.])
    calib = StereoCalib(K, d, K, d, R, -R @ C, (w, h), np.linalg.norm(C))
    y, x = np.mgrid[:h, :w]
    pixels = np.stack([x, y], axis=-1).astype(float).reshape(-1, 1, 2)
    xy = cv2.undistortPoints(pixels, K, d).reshape(h, w, 2)
    rays = np.dstack((xy, np.ones((h, w))))
    normal = np.array([-slope, .2*slope, 1.])
    texture = np.random.default_rng(23).integers(0, 256, (1024, 1024), dtype=np.uint8)

    def render(origin, directions):
        # Intersect both cameras' rays with n.X = 2.2 in the left camera frame.
        distance = (2.2 - normal @ origin) / (directions @ normal)
        world = origin + distance[..., None] * directions
        uv = (world[..., :2]*350 + 512).astype(np.float32)
        gray = cv2.remap(texture, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), world[..., 2]

    left, truth = render(np.zeros(3), rays)
    right, _ = render(C.ravel(), rays @ R)
    out = (h//3, w//3)
    depth, stats = stereo_depth(left, right, calib, out, SGBMParams(num_disp=64))
    truth = cv2.resize(truth, out[::-1], interpolation=cv2.INTER_AREA)
    valid = depth > 0
    assert stats["valid_frac"] == valid.mean() > .5
    assert depth.dtype == np.float32
    assert np.median(np.abs(depth[valid] / truth[valid] - 1)) < .02


@pytest.fixture
def calibration(tmp_path):
    meta = tmp_path / "meta"
    shutil.copytree(Path(__file__).parent / "fixtures/sealoc", meta)
    R = cv2.Rodrigues(np.array([.02, .05, .1]))[0]
    C = np.array([.07, .001, .002])
    pd.DataFrame([
        dict(sensor_id=i, sensor_width=200, sensor_height=100, sensor_calibration_id=3-i,
             master_sensor_id=None if i == 1 else 1, sensor_rotation=str(R.tolist()),
             sensor_location=str(C.tolist())) for i in (1, 2)
    ]).to_csv(meta / "camera_sensors.csv", index=False)
    pd.DataFrame([
        dict(calibration_id=i, fx=100*i, fy=120, cx=99, cy=48, k1=.2, k2=.1,
             k3=.03, p1=.01, p2=.02) for i in (1, 2)
    ]).to_csv(meta / "camera_calibrations.csv", index=False)
    return R, C


def test_calibration_convention(tmp_path, calibration):
    R, C = calibration
    cal = calib_for(tmp_path, 1, 2)
    np.testing.assert_allclose(cal.T, -R @ C[:, None])
    np.testing.assert_allclose(cal.R, R)
    np.testing.assert_allclose(cal.d1, [.2, .1, .01, .02, .03])
    assert cal.K1[0, 0] == 200 and cal.K2[0, 0] == 100


def test_missing_right_cache(tmp_path, calibration, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(5)
    for label in ["frame1", "frame2"]:
        bgr = rng.integers(0, 256, (100, 200, 3), dtype=np.uint8)
        assert cv2.imwrite(str(images / f"{label}.png"), bgr)
    directory = build_visit_cache(tmp_path, "reef_2010", 28, tmp_path / "cache", num_workers=0)
    ds = SealocDataset(tmp_path, visits=["reef_2010"], frame="full", size=28)
    cache = DepthFrames([directory])
    assert cache.frames.image_label.tolist() == ["frame1", "frame2"]
    for i in range(len(ds)):
        np.testing.assert_array_equal(cache.image(i), ds.image(i).mul(255).round().byte().numpy())
        assert not cache.stereo(i).any()
    assert (cache.frames.valid_frac == 0).all() and (directory / "done").exists()
    c = cache.intrinsics
    assert cache.hw == (28, 56)
    assert c["cx"] == pytest.approx((99 + .5)*.28 - .5)
    assert c["cy"] == pytest.approx((48 + .5)*.28 - .5)
    assert c["fx"] == pytest.approx(200*.28) and c["fy"] == pytest.approx(120*.28)


def test_depth_frames(tmp_path):
    dirs = []
    for visit, n in enumerate([2, 3]):
        path = tmp_path / str(visit)
        path.mkdir()
        dirs.append(path)
        pd.DataFrame(dict(index=range(n), visit=visit)).to_csv(path / "frames.csv", index=False)
        (path / "intrinsics.json").write_text(json.dumps(dict(H=3, W=4)))
        z = np.broadcast_to((visit*2 + np.arange(n))[:, None, None], (n, 3, 4))
        np.save(path / "images.npy", np.repeat(z[:, None], 3, axis=1).astype(np.uint8))
        np.save(path / "stereo.npy", z.astype(np.float16))
        if visit:
            for name in ["fused", "teacher_depth"]:
                np.save(path / f"{name}.npy", (z + .5).astype(np.float16))
    frames = DepthFrames(dirs)
    assert len(frames) == 5 and frames.hw == (3, 4)
    assert not frames.image(1).flags.writeable
    reopened = pickle.loads(pickle.dumps(frames))
    assert not reopened._maps
    for i in range(5):
        assert (reopened.image(i) == i).all()
        assert (reopened.stereo(i) == i).all() and reopened.stereo(i).dtype == np.float32
        for read in [reopened.fused, reopened.teacher_depth]:
            if i < 2:
                assert read(i) is None
            else:
                assert (read(i) == i + .5).all() and read(i).dtype == np.float32
    assert Path(reopened.frames.iloc[2].visit_dir) == dirs[1]


DATA = Path(__file__).resolve().parents[2] / "data/raw/sealoc"


@pytest.mark.skipif(not DATA.exists(), reason="SEALOC is not installed")
def test_real_pair():
    frames = load_stereo_index(DATA).dropna(subset=["left_path", "right_path", "altitude"])
    row = frames.iloc[min(300, len(frames)-1)]
    calib = calib_for(DATA, row.left_sensor_id, row.right_sensor_id)
    _, stats = stereo_depth(cv2.imread(row.left_path), cv2.imread(row.right_path), calib, (336, 448))
    assert abs(stats["median_depth"] / row.altitude - 1) < .25
