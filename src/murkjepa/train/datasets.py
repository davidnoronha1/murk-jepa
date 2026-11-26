"""Site-isolated training examples and chronological validation visits."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from murkjepa.data.image_cache import build_image_cache
from murkjepa.data.pairs import TemporalWindows
from murkjepa.data.positives import footprint_positives, pose_positives
from murkjepa.data.sealoc import SealocDataset
from murkjepa.data.synthetic import SyntheticPlaceDataset
from murkjepa.degrade import degrade, params_for_severity

from .augment import ViewAugment


class SyntheticSurvey(SyntheticPlaceDataset):
    def __init__(self, sites, visits, frames, size, seed):
        super().__init__(len(sites), visits, frames, size, seed)
        self.names = sites

    def site_id(self, i):
        return self.names[i // (self._frames * self._surveys)]

    def footprint(self, i):
        pose = self.pose(i)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return corners @ pose[:2, :2].T * (0.65 * pose[2, 3]) + pose[:2, 3]

    def altitude(self, i):
        return float(self.pose(i)[2, 3])


def source(c, validation=False):
    sites = c["train_sites"]
    if (not sites or len(set([*sites, c["val_site"], c["test_site"]])) != len(sites) + 2):
        raise ValueError("train, validation and test sites must be distinct")
    selected = [c["val_site"]] if validation else sites
    if c["source"] == "synthetic":
        return SyntheticSurvey(selected, c["synthetic_visits"],
                               c["synthetic_frames"], c["size"], c["seed"] + int(validation))
    if c["source"] != "sealoc":
        raise ValueError("source must be sealoc or synthetic")
    ds = SealocDataset(c["data_root"], sites=selected, size=c["size"], frame=c["frame"],
                       cache_dir=c["cache_dir"])
    missing = set(selected) - {ds.site_id(i) for i in range(len(ds))}
    if missing:
        raise ValueError(f"No indexed frames for sites {sorted(missing)}")
    return ds


class Frames:
    def __init__(self, ds, c):
        groups = defaultdict(list)
        for i in range(len(ds)):
            groups[ds.site_id(i), ds.survey_id(i)].append(i)
        self.visits = sorted((sorted(g, key=ds.timestamp) for g in groups.values()),
                             key=lambda g: ds.timestamp(g[0]))
        self.positions = {}
        self.paths = []
        self.maps = {}
        for v, indices in enumerate(self.visits):
            frames = build_image_cache(ds, indices, c["size"], Path(c["cache_dir"]), c["num_workers"])
            self.paths.append(frames.filename)
            self.positions.update((i, (v, j)) for j, i in enumerate(indices))

    def __getstate__(self):
        return {**self.__dict__, "maps": {}}

    def raw(self, i):
        v, j = self.positions[i]
        if v not in self.maps:
            self.maps[v] = np.load(self.paths[v], mmap_mode="r")
        return self.maps[v][j]

    def __getitem__(self, i):
        return torch.from_numpy(self.raw(i).astype(np.float32)).div_(255)


def collate_raw(examples):
    """Copy only selected uint8 slices, padding mixed visit shapes for transfer."""
    samples, indices = zip(*examples)
    sizes = torch.tensor([[frame.shape[-2:] for frame in sample] for sample in samples])
    h, w = sizes.amax(dim=(0, 1)).tolist()
    frames = torch.zeros(len(samples), len(samples[0]), 3, h, w, dtype=torch.uint8)
    array = frames.numpy()
    for row, sample in enumerate(samples):
        for slot, frame in enumerate(sample):
            array[row, slot, :, :frame.shape[1], :frame.shape[2]] = frame
    return frames, sizes, torch.tensor(indices)


class TrainExamples(Dataset):
    def __init__(self, ds, c):
        self.frames = Frames(ds, c)
        self.augment = ViewAugment(c["size"], c["severity_range"], c["seed"])
        self.raw = c.get("augment_device", "cpu") != "cpu"
        self.method = c["method"]
        if self.method in ("distill_jepa", "distill_contrastive"):
            self.clean_prob = c.get("student_clean_prob", 0.2)
            if not 0 <= self.clean_prob <= 1:
                raise ValueError("student_clean_prob must be in [0, 1]")
        self.indices = range(len(ds))
        if self.method == "temporal":
            self.windows = TemporalWindows(ds, self.indices, c["T"], c["k"]).windows
            self.indices = range(len(self.windows))
        elif self.method == "triplet":
            self._triplets(ds, c)

    def _triplets(self, ds, c):
        self.seed = c["seed"]
        self.candidates = c["negative_candidates"]
        self.far = c["negative_distance"]
        if self.far <= c["positive_distance"] or self.candidates < 1:
            raise ValueError("Require far distance > positive distance and at least one candidate")
        self.xy = np.stack([ds.pose(i)[:2, 3] for i in self.indices])
        self.sites = [ds.site_id(i) for i in self.indices]
        self.site_indices = {s: np.flatnonzero(np.asarray(self.sites) == s) for s in set(self.sites)}
        self.positives = defaultdict(list)
        for query in self.frames.visits:
            for db in self.frames.visits:
                if query is db or self.sites[query[0]] != self.sites[db[0]]:
                    continue
                labels = pose_positives(ds, query, db, c["positive_distance"], 180)
                for i, hits in zip(query, labels):
                    if hits:
                        self.positives[i].extend(db[j] for j in sorted(hits))
        self.indices = []
        for ids in self.site_indices.values():
            anchors = [i for i in ids if i in self.positives]
            tree = cKDTree(self.xy[ids])
            # Count poses strictly inside the exclusion radius without storing neighbour lists.
            near = tree.query_ball_point(self.xy[anchors], np.nextafter(self.far, 0), return_length=True)
            self.indices.extend(i for i, count in zip(anchors, near) if count < len(ids))
        self.indices.sort()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, key):
        epoch, index = key
        i = self.indices[index]

        def raw_frames(indices):
            return tuple(self.frames.raw(j) for j in indices), indices

        def view(frame, slot):
            return self.augment(self.frames[frame], epoch, index, slot)

        if self.method == "temporal":
            ctx, target = self.windows[i]
            if self.raw:
                return raw_frames((*ctx, target))
            return torch.stack([view(j, v) for v, j in enumerate(ctx)]), view(target, len(ctx))
        if self.method == "triplet":
            rng = np.random.default_rng([self.seed, epoch, index])
            pool = self.site_indices[self.sites[i]]
            # A small uniform sample normally suffices. Fall back for tightly clustered sites.
            sample = rng.choice(pool, self.candidates * 8)
            far = sample[np.linalg.norm(self.xy[sample] - self.xy[i], axis=1) >= self.far]
            if len(np.unique(far)) < self.candidates:
                far = pool[np.linalg.norm(self.xy[pool] - self.xy[i], axis=1) >= self.far]
            far = np.unique(far)
            negatives = rng.choice(far, self.candidates, replace=len(far) < self.candidates)
            positive = rng.choice(self.positives[i])
            if self.raw:
                return raw_frames((i, positive, *negatives))
            return (view(i, 0), view(positive, 1),
                    torch.stack([view(j, v+2) for v, j in enumerate(negatives)]))
        if self.raw:
            return raw_frames((i,))
        image = self.frames[i]
        if self.method in ("distill_jepa", "distill_contrastive"):
            return self.augment.distill_pair(image, epoch, index, self.clean_prob)
        return tuple(self.augment(image, epoch, index, v) for v in range(2))


class ValidationImages(Dataset):
    def __init__(self, ds, c):
        self.frames = Frames(ds, c)
        self.seed = c["seed"]
        self.raw = c.get("augment_device", "cpu") != "cpu"
        if not self.raw:
            self.keys = ([str(ds.image_path(i)) for i in range(len(ds))] if isinstance(ds, SealocDataset)
                         else [(ds.survey_id(i), ds.timestamp(i)) for i in range(len(ds))])
        self.altitudes = [ds.altitude(i) for i in range(len(ds))]
        self.pairs = []
        for v, query in enumerate(self.frames.visits):
            for u, db in enumerate(self.frames.visits[:v]):
                if ds.timestamp(db[0]) < ds.timestamp(query[0]):
                    labels = footprint_positives(ds, query, db, 0.1)
                    if any(labels):
                        self.pairs.append((v, u, labels))
        if not self.pairs:
            raise ValueError("Validation needs chronological visits with footprint IoU >= 0.1")

    def __getitem__(self, key):
        i, severity = key
        if self.raw:
            altitude = self.altitudes[i]
            metres = altitude if altitude is not None and np.isfinite(altitude) else 3.
            return torch.from_numpy(self.frames.raw(i).copy()), float(metres)
        image = self.frames[i]
        if severity:
            # Match feasibility.QueryImages so both protocols use the same water draw.
            key = json.dumps([self.seed, self.keys[i], severity]).encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
            params = params_for_severity(severity, np.random.default_rng(seed))
            altitude = self.altitudes[i]
            depth = (image.new_full(image.shape[-2:], altitude)
                     if altitude is not None and np.isfinite(altitude) else None)
            image = degrade(image, params, depth, seed)
        return image
