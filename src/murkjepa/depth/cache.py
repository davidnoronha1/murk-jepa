"""Visit-ordered, disk-backed stereo reference frames."""

import fcntl
import json
import os
import time
from bisect import bisect_right
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from murkjepa.data.image_cache import _init_worker
from murkjepa.data.sealoc import SealocDataset
from .stereo import calib_for, load_stereo_index, stereo_depth

DEFAULT_CACHE_ROOT = Path("../data/cache/depth")


class _Pairs:
    def __init__(self, ds, indices, right_paths, calib, hw):
        self.ds = ds
        self.indices = indices
        self.right_paths = right_paths
        self.calib = calib
        self.hw = hw

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        i = self.indices[pos]
        image = self.ds.image(i).mul_(255).round_().to(torch.uint8)
        right_path = self.right_paths[pos]
        if not right_path or not Path(right_path).is_file():
            return image, np.zeros(self.hw, np.float16), 0., 0.
        left = cv2.imread(str(self.ds.image_path(i)))
        right = cv2.imread(right_path)
        if left is None or right is None:
            raise OSError(f"Could not decode stereo pair for {self.ds.image_path(i)}")
        depth, stats = stereo_depth(left, right, self.calib, self.hw)
        return image, depth.astype(np.float16), stats["valid_frac"], stats["median_depth"]


def _intrinsics(calib, hw):
    h, w = hw
    orig_w, orig_h = calib.size
    sx, sy = w / orig_w, h / orig_h
    K = calib.K1
    return dict(fx=K[0, 0]*sx, fy=K[1, 1]*sy, cx=(K[0, 2]+.5)*sx-.5,
                cy=(K[1, 2]+.5)*sy-.5, dist=calib.d1.ravel().tolist(), H=h, W=w,
                orig_W=orig_w, orig_H=orig_h, baseline=calib.baseline)


def build_visit_cache(data_root, visit, size=336, cache_root=DEFAULT_CACHE_ROOT,
                      num_workers=8, stride=1):
    if stride < 1 or num_workers < 0 or size < 1:
        raise ValueError("size and stride must be positive and num_workers nonnegative")
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{visit}_s{size}"
    with (root / f".{dest.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / "done").is_file():
            return dest
        ds = SealocDataset(data_root, visits=[visit], frame="full", size=size)
        if not len(ds):
            raise ValueError(f"No registered left images for {visit}")
        indices = range(0, len(ds), stride)
        catalog = load_stereo_index(data_root)
        catalog = catalog[catalog.visit == visit].set_index("image_label")
        rows = catalog.loc[[ds.image_path(i).stem for i in indices]].reset_index()
        sensors = rows[["left_sensor_id", "right_sensor_id"]].drop_duplicates()
        if len(sensors) != 1:
            raise ValueError(f"Multiple stereo calibrations within {visit}")
        calib = calib_for(data_root, *sensors.iloc[0])
        hw = ds.image_shape(0)
        n = len(rows)
        pairs = _Pairs(ds, indices, rows.right_path.tolist(), calib, hw)
        workers = min(num_workers, n)
        loader = DataLoader(pairs, batch_size=None, num_workers=workers,
                            multiprocessing_context="forkserver" if workers else None,
                            prefetch_factor=1 if workers else None, worker_init_fn=_init_worker)
        with TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp) / dest.name
            staging.mkdir()
            images = np.lib.format.open_memmap(staging / "images.npy", "w+", np.uint8, (n, 3, *hw))
            depths = np.lib.format.open_memmap(staging / "stereo.npy", "w+", np.float16, (n, *hw))
            stats = np.empty((n, 2))
            start = time.monotonic()
            for pos, (image, depth, fraction, median) in enumerate(loader):
                images[pos], depths[pos] = image.numpy(), depth.numpy()
                stats[pos] = fraction, median
                if (pos + 1) % 500 == 0:
                    rate = (pos + 1) / (time.monotonic() - start)
                    print(f"{visit} {pos+1}/{n} frames ({rate:.2f} frames/s)", flush=True)
            images.flush()
            depths.flush()
            del images, depths
            frames = rows[["image_label", "visit", "site", "timestamp", "altitude", "backscatter"]].copy()
            frames["valid_frac"], frames["stereo_median"] = stats.T
            frames.to_csv(staging / "frames.csv", index_label="index")
            (staging / "intrinsics.json").write_text(json.dumps(_intrinsics(calib, hw), indent=2))
            (staging / "done").touch()
            os.replace(staging, dest)
    return dest


class DepthFrames:
    def __init__(self, visit_dirs):
        self.visit_dirs = [Path(p).resolve() for p in visit_dirs]
        if not self.visit_dirs:
            raise ValueError("at least one visit directory is required")
        tables = [pd.read_csv(p / "frames.csv").assign(visit_dir=str(p)) for p in self.visit_dirs]
        self.frames = pd.concat(tables, ignore_index=True)
        self._ends = np.cumsum([len(t) for t in tables])
        self.intrinsics = json.loads((self.visit_dirs[0] / "intrinsics.json").read_text())
        self.hw = self.intrinsics["H"], self.intrinsics["W"]
        self._maps = {}

    def __getstate__(self):
        return {**self.__dict__, "_maps": {}}

    def __len__(self):
        return len(self.frames)

    def _read(self, i, name, optional=False):
        i = index(i)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        visit = bisect_right(self._ends, i)
        path = self.visit_dirs[visit] / f"{name}.npy"
        if path not in self._maps:
            if optional and not path.exists():
                return None
            self._maps[path] = np.load(path, mmap_mode="r")
        row = i - (self._ends[visit-1] if visit else 0)
        frame = self._maps[path][row]
        return frame if name == "images" else frame.astype(np.float32)

    def image(self, i):
        return self._read(i, "images")

    def stereo(self, i):
        return self._read(i, "stereo")

    def fused(self, i):
        return self._read(i, "fused", optional=True)

    def teacher_depth(self, i):
        return self._read(i, "teacher_depth", optional=True)
