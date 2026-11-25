"""SEALOC registered stereo-master frames in site-local east/north/up metres."""

import ast
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.transform import Rotation


def _image_index(root, cache_dir):
    """Reuse a filename index until an indexed directory gains or loses entries."""
    if not root.is_dir():
        return {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.fsencode(root)).hexdigest()[:20]
    cache = cache_dir / f"sealoc-images-{key}.json"
    if cache.exists():
        data = json.loads(cache.read_text())
        try:
            if all((root / p).stat().st_mtime_ns == t for p, t in data["dirs"].items()):
                return data["files"]
        except FileNotFoundError:
            pass

    files, dirs = {}, {}
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    # Record mtime before listing so a concurrent extraction invalidates the cache.
    pending = [root]
    while pending:
        folder = pending.pop()
        dirs[str(folder.relative_to(root))] = folder.stat().st_mtime_ns
        for entry in folder.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                pending.append(entry)
            elif entry.suffix.lower() in extensions and entry.is_file():
                path = str(entry.relative_to(root))
                if entry.stem in files:
                    raise ValueError(f"Ambiguous image label {entry.stem}: {files[entry.stem]}, {path}")
                files[entry.stem] = path
    with NamedTemporaryFile(mode="w", dir=cache_dir, delete=False) as tmp:
        json.dump({"dirs": dirs, "files": files}, tmp)
    os.replace(tmp.name, cache)
    return files


class SealocDataset:
    def __init__(self, data_root, sites=None, visits=None, size=224, require_images=True,
                 cache_dir=None, frame="crop"):
        if size < 1:
            raise ValueError("size must be positive")
        if frame not in ("crop", "full"):
            raise ValueError("frame must be crop or full")
        self.frame = frame
        self.size = size
        root = Path(data_root).resolve()
        meta = root / "meta"
        self.images = root / "images"
        cache = Path(cache_dir) if cache_dir is not None else Path(".cache/murkjepa")
        index = _image_index(self.images, cache)
        groups = pd.read_csv(meta / "camera_groups.csv")
        groups["site"] = groups.meta.map(lambda v: ast.literal_eval(v)["reference_site"])
        cameras = pd.read_csv(meta / "cameras.csv")
        frames = cameras[cameras.master_camera_id.isna()].merge(groups.drop(columns="meta"),
                    on="camera_group_id", suffixes=("", "_group")).merge(
                    pd.read_csv(meta / "camera_poses.csv"), on="camera_id")
        if sites is not None:
            frames = frames[frames.site.isin([sites] if isinstance(sites, str) else sites)]
        coords = ["longitude", "latitude", "height"]
        # Use every registered frame in the site even for a single-visit/partial download.
        origin = frames.groupby("site")[coords].transform("mean").to_numpy()
        scale = 6371000 * np.pi / 180
        scales = np.column_stack((scale * np.cos(np.deg2rad(origin[:, 1])),
                                  np.full(len(frames), scale), np.ones(len(frames))))
        xyz = (frames[coords].to_numpy() - origin) * scales
        frames["path"] = frames.image_label.map(index)
        keep = np.ones(len(frames), dtype=bool)
        if visits is not None:
            keep &= frames.camera_group_label.isin([visits] if isinstance(visits, str) else visits)
        if require_images:
            keep &= frames.path.notna()
        frames = frames.loc[keep].copy()
        self._poses = np.tile(np.eye(4), (len(frames), 1, 1))
        if len(frames):
            self._poses[:, :3, :3] = Rotation.from_euler(
                "ZYX", frames[["yaw", "pitch", "roll"]].to_numpy(), degrees=True).as_matrix()
        self._poses[:, :3, 3] = xyz[keep]
        self._sites = frames.site.tolist()
        self._visits = frames.camera_group_label.tolist()
        self._times = [pd.Timestamp(v).timestamp() for v in frames.timestamp]
        self._labels = frames.image_label.tolist()
        self._paths = frames.path.fillna("").tolist()
        self._meta = [ast.literal_eval(v) for v in frames.meta]
        polygons = pd.read_csv(meta / "camera_footprints.csv").set_index("camera_id").coordinates
        self._footprints = []
        for raw, center, factor in zip(polygons.reindex(frames.camera_id), origin[keep], scales[keep]):
            polygon = np.empty((0, 2))
            if isinstance(raw, str):
                points = np.asarray(ast.literal_eval(raw), dtype=float)
                if points.size:
                    polygon = (points[:, :2] - center[:2]) * factor[:2]
            self._footprints.append(polygon)

    def __len__(self):
        return len(self._labels)

    def image_path(self, i):
        if not self._paths[i]:
            raise FileNotFoundError(f"No indexed image for {self._labels[i]}")
        return self.images / self._paths[i]

    def _full_shape(self, h, w):
        ratio = self.size / min(h, w)
        return tuple(14 * max(1, round(dim * ratio / 14)) for dim in (h, w))

    def image_shape(self, i):
        if self.frame == "crop":
            return self.size, self.size
        with Image.open(self.image_path(i)) as image:
            w, h = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                h, w = w, h
        return self._full_shape(h, w)

    def image(self, i):
        path = self.image_path(i)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Could not decode {path}")
        h, w = bgr.shape[:2]
        ratio = self.size / min(h, w)
        shape = (self._full_shape(h, w) if self.frame == "full"
                 else (round(h * ratio), round(w * ratio)))
        resized = cv2.resize(bgr, shape[::-1],
                             interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        if self.frame == "crop":
            y, x = ((v - self.size) // 2 for v in shape)
            resized = resized[y:y+self.size, x:x+self.size]
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)

    def pose(self, i):
        return self._poses[i].copy()

    def footprint(self, i):
        return self._footprints[i].copy()

    def survey_id(self, i):
        return self._visits[i]

    def site_id(self, i):
        return self._sites[i]

    def timestamp(self, i):
        return self._times[i]

    def depth(self, i):
        return None

    def altitude(self, i):
        return self._meta[i].get("altitude")

    def backscatter(self, i):
        return self._meta[i].get("backscatter")
