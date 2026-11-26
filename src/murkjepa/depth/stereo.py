"""Calibrated SEALOC stereo matching and aggregation in the original image frame."""

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True, eq=False)
class StereoCalib:
    K1: np.ndarray
    d1: np.ndarray
    K2: np.ndarray
    d2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    size: tuple[int, int]
    baseline: float


@dataclass(frozen=True)
class SGBMParams:
    block: int = 5
    num_disp: int = 160
    P1: int | None = None
    P2: int | None = None
    uniqueness: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    lr_tol: float = 1.
    clahe: float = 2.
    clahe_grid: tuple[int, int] = (8, 8)
    z_range: tuple[float, float] = (.3, 8.)
    min_count: int = 3

    def __post_init__(self):
        if self.min_count < 1:
            raise ValueError("min_count must be positive")
        if self.P1 is None:
            object.__setattr__(self, "P1", 8 * self.block**2)
        if self.P2 is None:
            object.__setattr__(self, "P2", 32 * self.block**2)


def load_stereo_index(data_root):
    from murkjepa.data.sealoc import _image_index

    root = Path(data_root).resolve()
    meta = root / "meta"
    cams = pd.read_csv(meta / "cameras.csv")
    groups = pd.read_csv(meta / "camera_groups.csv")
    groups["site"] = [ast.literal_eval(v)["reference_site"] for v in groups.meta]
    poses = pd.read_csv(meta / "camera_poses.csv", usecols=["camera_id", "timestamp"])
    left = cams[cams.master_camera_id.isna()].merge(
        groups[["camera_group_id", "camera_group_label", "site"]], on="camera_group_id"
    ).merge(poses, on="camera_id").rename(columns={"camera_group_label": "visit",
                                                   "camera_sensor_id": "left_sensor_id"})
    right = cams.loc[cams.master_camera_id.notna(),
                     ["master_camera_id", "image_label", "camera_sensor_id"]].rename(
                         columns={"image_label": "right_label", "camera_sensor_id": "right_sensor_id"})
    left = left.merge(right, left_on="camera_id", right_on="master_camera_id", how="left",
                      validate="one_to_one")
    missing = left.right_sensor_id.isna()
    if missing.any():
        sensors = pd.read_csv(meta / "camera_sensors.csv").dropna(subset=["master_sensor_id"])
        left.loc[missing, "right_sensor_id"] = left.loc[missing, "left_sensor_id"].map(
            sensors.set_index("master_sensor_id").sensor_id)
    files = _image_index(root / "images", Path(".cache/murkjepa"))
    paths = {label: str(root / "images" / path) for label, path in files.items()}
    left["left_path"] = left.image_label.map(paths.get)
    left["right_path"] = left.right_label.map(paths.get)
    metadata = left.meta.map(ast.literal_eval)
    for field in ("altitude", "backscatter"):
        left[field] = [v.get(field) for v in metadata]
    left["timestamp"] = [pd.Timestamp(t).timestamp() for t in left.timestamp]
    return left[["image_label", "right_label", "visit", "site", "left_path", "right_path",
                 "left_sensor_id", "right_sensor_id", "altitude", "backscatter", "timestamp"]]


@lru_cache(maxsize=64)
def calib_for(data_root, left_sensor_id, right_sensor_id):
    meta = Path(data_root) / "meta"
    sensors = pd.read_csv(meta / "camera_sensors.csv").set_index("sensor_id")
    cals = pd.read_csv(meta / "camera_calibrations.csv").set_index("calibration_id")
    left, right = sensors.loc[left_sensor_id], sensors.loc[right_sensor_id]
    if right.master_sensor_id != left_sensor_id:
        raise ValueError("right sensor does not belong to left sensor")

    def intrinsics(sensor):
        c = cals.loc[sensor.sensor_calibration_id]
        K = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1.]])
        return K, c[["k1", "k2", "p1", "p2", "k3"]].to_numpy(dtype=float)

    R = np.array(ast.literal_eval(right.sensor_rotation), dtype=float)
    C = np.array(ast.literal_eval(right.sensor_location), dtype=float).reshape(3, 1)
    size = (int(left.sensor_width), int(left.sensor_height))
    return StereoCalib(*intrinsics(left), *intrinsics(right), R, -R @ C, size, np.linalg.norm(C))


@lru_cache(maxsize=2)
def _geometry(c, out_hw):
    R1, R2, P1, P2, *_ = cv2.stereoRectify(c.K1, c.d1, c.K2, c.d2, c.size, c.R, c.T, alpha=0)
    maps = [cv2.initUndistortRectifyMap(K, d, R, P, c.size, cv2.CV_16SC2)
            for K, d, R, P in [(c.K1, c.d1, R1, P1), (c.K2, c.d2, R2, P2)]]
    w, h = c.size
    oh, ow = out_hw
    bins = np.full((h, w), -1, np.int32)
    z_factor = np.empty((h, w), np.float32)
    # Projection is homogeneous. Rotate unit-Z rays once, then multiply their
    # original-camera Z by the measured rectified depth at matching time.
    # Stripes bound the size of projectPoints' temporary Jacobian.
    for start in range(0, h, 16):
        yy, xx = np.mgrid[start:min(start + 16, h), :w]
        rays = np.stack(((xx - P1[0, 2]) / P1[0, 0], (yy - P1[1, 2]) / P1[1, 1],
                         np.ones_like(xx)), axis=-1) @ R1
        z_factor[start:start+16] = rays[..., 2]
        uv, _ = cv2.projectPoints(rays.reshape(-1, 3), np.zeros(3), np.zeros(3), c.K1, c.d1)
        xy = np.floor((uv.reshape(*xx.shape, 2) + .5) * [ow / w, oh / h]).astype(np.int32)
        x, y = xy[..., 0], xy[..., 1]
        keep = (x >= 0) & (x < ow) & (y >= 0) & (y < oh)
        bins[start:start+16][keep] = y[keep] * ow + x[keep]
    z_factor *= P1[0, 0] * c.baseline
    return maps, bins, z_factor


def stereo_depth(left_bgr, right_bgr, calib, out_hw, params=SGBMParams()):
    if any(img.shape[:2] != calib.size[::-1] for img in (left_bgr, right_bgr)):
        raise ValueError("image size differs from stereo calibration")
    maps, bins, numerator = _geometry(calib, tuple(out_hw))
    clahe = cv2.createCLAHE(params.clahe, params.clahe_grid)
    left, right = [clahe.apply(cv2.remap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), *m,
                                         cv2.INTER_LINEAR)) for img, m in zip((left_bgr, right_bgr), maps)]

    def match(a, b, minimum):
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=params.num_disp,
            blockSize=params.block, P1=params.P1, P2=params.P2, disp12MaxDiff=params.disp12_max_diff,
            uniquenessRatio=params.uniqueness, speckleWindowSize=params.speckle_window,
            speckleRange=params.speckle_range, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(a, b).astype(np.float32) / 16

    dl = match(left, right, 0)
    dr = -match(right, left, 1 - params.num_disp)
    w, _ = calib.size
    xr = np.rint(np.arange(w, dtype=np.float32) - dl).astype(np.int32)
    other = np.take_along_axis(dr, xr.clip(0, w - 1), axis=1)
    keep = ((bins >= 0) & (dl > 0) & (xr >= 0) & (xr < w) & (other < params.num_disp)
            & (np.abs(dl - other) <= params.lr_tol))
    ids = bins[keep]
    z = (numerator[keep] / dl[keep]).astype(np.float32)
    in_range = (z >= params.z_range[0]) & (z <= params.z_range[1])
    ids, z = ids[in_range], z[in_range]
    depth = np.zeros(out_hw, dtype=np.float32)
    counts = np.bincount(ids, minlength=depth.size)
    ends = counts.cumsum()
    use = counts >= params.min_count
    # A single integer sort groups by pixel, then by depth. Positive float32
    # depths have the same ordering as their unsigned IEEE-754 bit patterns.
    keys = (ids.astype(np.uint64) << 32) | z.view(np.uint32)
    keys.sort()
    z = keys.astype(np.uint32).view(np.float32)
    # For even counts the two middle samples differ, for odd counts they coincide.
    mid = ends[use] - 1 - (counts[use] - 1) // 2
    depth.ravel()[use] = (z[mid] + z[mid - (counts[use] % 2 == 0)]) * .5
    return depth, dict(valid_frac=float(use.mean()),
                       median_depth=float(np.median(depth.ravel()[use])) if use.any() else 0.)
