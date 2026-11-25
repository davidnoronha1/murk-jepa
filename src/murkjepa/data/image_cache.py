"""Disk-backed, visit-ordered RGB frames for repeated inference passes."""

import fcntl
import hashlib
import json
import os
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .synthetic import SyntheticPlaceDataset


def _manifest(ds, indices, size, hw):
    dataset = [type(ds).__module__, type(ds).__qualname__, len(ds)]
    if isinstance(ds, SyntheticPlaceDataset):
        dataset.extend([ds._seed, ds._sites, ds._surveys, ds._frames, ds._size])
    labels = []
    for i in indices:
        if hasattr(ds, "image_path"):
            path = ds.image_path(i)
            stat = path.stat()
            labels.append([str(path), stat.st_size, stat.st_mtime_ns])
        else:
            labels.append([ds.site_id(i), ds.survey_id(i), ds.timestamp(i)])
    return dict(version=2, dataset=dataset, indices=indices, labels=labels, size=size,
                frame=getattr(ds, "frame", "crop"), hw=list(hw))


class _Decode(Dataset):
    def __init__(self, ds, indices, hw):
        self.ds = ds
        self.indices = indices
        self.hw = hw

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        image = self.ds.image(self.indices[pos])
        if image.shape != (3, *self.hw):
            raise ValueError(f"unexpected decoded image shape {tuple(image.shape)}")
        return (image * 255).round().clamp_(0, 255).to(torch.uint8)


def _init_worker(worker_id):
    cv2.setNumThreads(1)


def build_image_cache(ds, indices, size, cache_dir, num_workers):
    """Decode frames at the adapter's configured size and reopen a validated NPY map."""
    if size < 1 or num_workers < 0:
        raise ValueError("size must be positive and num_workers nonnegative")
    indices = [index(i) for i in indices]
    hw = ds.image_shape(indices[0]) if indices and hasattr(ds, "image_shape") else (size, size)
    manifest = _manifest(ds, indices, size, hw)
    metadata = json.dumps(manifest, separators=(",", ":"))
    key = hashlib.sha256(metadata.encode()).hexdigest()
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.npy"
    sidecar = path.with_suffix(".json")
    shape = (len(indices), 3, *hw)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if json.loads(sidecar.read_text()) == manifest:
                frames = np.load(path, mmap_mode="r")
                if frames.shape == shape and frames.dtype == np.uint8:
                    return frames
        except (FileNotFoundError, ValueError, EOFError):
            pass
        with TemporaryDirectory(dir=directory) as tmp:
            staging = Path(tmp) / path.name
            frames = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8, shape=shape)
            workers = min(num_workers, len(indices))
            loader = DataLoader(_Decode(ds, indices, hw), batch_size=None,
                                num_workers=workers,
                                multiprocessing_context="forkserver" if workers else None,
                                worker_init_fn=_init_worker)
            for pos, frame in enumerate(loader):
                frames[pos] = frame.numpy()
            frames.flush()
            del frames
            staged_labels = Path(tmp) / sidecar.name
            staged_labels.write_text(metadata)
            os.replace(staging, path)
            os.replace(staged_labels, sidecar)
    return np.load(path, mmap_mode="r")


class CachedImages(Dataset):
    """Expose a read-only image cache as independent float32 CHW tensors."""

    def __init__(self, frames):
        self.frames = frames
        self.path = frames.filename

    def __getstate__(self):
        # Spawned loader workers should reopen the mapping instead of copying its bytes.
        return {**self.__dict__, "frames": None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.frames = np.load(self.path, mmap_mode="r")

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, pos):
        return torch.from_numpy(self.frames[pos].astype(np.float32)).div_(255)
