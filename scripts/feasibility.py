"""Chronological SEALOC retrieval with clean databases and degraded queries."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from functools import cached_property
from itertools import repeat
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HOME", "data/cache/hf")

from murkjepa.data.image_cache import CachedImages, build_image_cache
from murkjepa.data.positives import footprint_positives, pose_positives
from murkjepa.data.sealoc import SealocDataset
from murkjepa.data.synthetic import SyntheticPlaceDataset
from murkjepa.degrade import degrade, params_for_severity
from murkjepa.eval.retrieval import recall_at_k


class SyntheticSurvey(SyntheticPlaceDataset):
    def altitude(self, i):
        return float(self.pose(i)[2, 3])

    def footprint(self, i):
        # SyntheticPlaceDataset._frame renders a square of side 1.3 * altitude.
        pose = self.pose(i)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return corners @ pose[:2, :2].T * (0.65 * self.altitude(i)) + pose[:2, 3]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    config = parser.parse_known_args()[0].config
    defaults = yaml.safe_load((Path(__file__).resolve().parents[1] /
                               "configs/feasibility.yaml").read_text())
    if config:
        defaults.update(yaml.safe_load(config.read_text()) or {})
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="Resized image cache (default: OUT/cache)")
    parser.add_argument("--num-workers", type=int, default=8,
                        help="Image decoding and degradation workers (default: 8, 0 for serial)")
    parser.add_argument("--sites", nargs="+")
    for key in ("size", "batch", "max-per-visit", "synthetic-sites", "synthetic-visits",
                "synthetic-frames", "seed"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backbone")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    if min(args.size, args.batch) < 1 or (args.max_per_visit is not None and args.max_per_visit < 1):
        parser.error("size, batch and max-per-visit must be positive")
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    return args


def visit_frames(ds, args):
    groups = defaultdict(lambda: defaultdict(list))
    for i in range(len(ds)):
        site = ds.site_id(i)
        if args.sites is None or site in args.sites:
            groups[site][ds.survey_id(i)].append(i)
    result = {}
    for site, visits in sorted(groups.items()):
        ordered = []
        for indices in visits.values():
            indices.sort(key=ds.timestamp)
            if args.max_per_visit and len(indices) > args.max_per_visit:
                positions = np.linspace(0, len(indices)-1, args.max_per_visit, dtype=int)
                indices = [indices[j] for j in positions]
            ordered.append(indices)
        result[site] = sorted(ordered, key=lambda idx: ds.timestamp(idx[0]))
    return result


def frame_info(ds, indices):
    identities = []
    for i in indices:
        if isinstance(ds, SealocDataset):
            path = ds.image_path(i)
            stat = path.stat()
            identities.append((str(path), stat.st_size, stat.st_mtime_ns, ds.altitude(i)))
        else:
            identities.append((ds.survey_id(i), ds.timestamp(i)))
    return identities


class QueryImages(CachedImages):
    def __init__(self, frames, frame_keys, altitudes, seed):
        super().__init__(frames)
        self.frame_keys = frame_keys
        self.altitudes = altitudes
        self.seed = seed

    def __getitem__(self, item):
        pos, severity = item
        image = super().__getitem__(pos)
        if severity == 0:
            return image
        seed = int.from_bytes(hashlib.sha256(json.dumps(
            [self.seed, self.frame_keys[pos], severity]).encode()).digest()[:8], "big")
        params = params_for_severity(severity, np.random.default_rng(seed))
        altitude = self.altitudes[pos]
        depth = (image.new_full(image.shape[-2:], altitude)
                 if altitude is not None and np.isfinite(altitude) else None)
        return degrade(image, params, depth, seed)


class VisitSampler:
    """Send severity with each position so persistent workers see every change."""

    def __init__(self, length):
        self.length = length
        self.severity = 0

    def __iter__(self):
        return zip(range(self.length), repeat(self.severity))

    def __len__(self):
        return self.length


class VisitBatches:
    def __init__(self, ds, indices, identities, args):
        self.ds = ds
        self.indices = indices
        self.identities = identities
        self.args = args
        self.sampler = VisitSampler(len(indices))

    @cached_property
    def loader(self):
        # A visit with all features on disk never needs to open its pixel cache.
        args = self.args
        frames = build_image_cache(self.ds, self.indices, args.size,
                                   args.cache_dir or args.out / "cache", args.num_workers)
        keys = ([identity[0] for identity in self.identities]
                if isinstance(self.ds, SealocDataset) else self.identities)
        images = QueryImages(frames, keys, [self.ds.altitude(i) for i in self.indices], args.seed)
        workers = min(args.num_workers, (len(images) + args.batch - 1) // args.batch)
        return DataLoader(images, sampler=self.sampler, batch_size=args.batch, num_workers=workers,
                          multiprocessing_context="forkserver" if workers else None,
                          persistent_workers=workers > 0, pin_memory=True)

    def batches(self, severity):
        self.sampler.severity = severity
        return iter(self.loader)


@torch.inference_mode()
def features(visit, severity, model, args, device):
    import timm

    signature = (1, args.backbone, timm.__version__, args.pretrained, args.seed, args.size,
                 str(device), args.synthetic, args.synthetic_frames, args.synthetic_visits, severity,
                 visit.identities)
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    cache = args.out / "features" / f"{key}.npy"
    if cache.exists():
        return np.load(cache)
    cfg = model.pretrained_cfg
    mean, std = [torch.tensor(cfg[k], device=device).reshape(3, 1, 1) for k in ("mean", "std")]
    batches = []
    for images in visit.batches(severity):
        inputs = (images.to(device, non_blocking=True) - mean) / std
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            output = model(inputs)
        batches.append(torch.nn.functional.normalize(output.float(), dim=1).cpu().numpy())
    vectors = np.concatenate(batches)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
        np.save(tmp, vectors)
    os.replace(tmp.name, cache)
    return vectors


def evaluate(ds, groups, model, args, device):
    totals = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    ks = (1, 5, 10)
    for site, visits in groups.items():
        db_idx, clean = [], []
        for indices in visits:
            identities = frame_info(ds, indices)
            visit = VisitBatches(ds, indices, identities, args)
            vectors = features(visit, 0, model, args, device)
            if db_idx:
                database = np.concatenate(clean)
                labels = {"footprint_iou_0.1": footprint_positives(ds, indices, db_idx),
                          "pose_5m": pose_positives(ds, indices, db_idx, max_dist=5, max_yaw_deg=180)}
                for severity in range(6):
                    query = (features(visit, severity, model, args, device)
                             if severity else vectors)
                    for criterion, positives in labels.items():
                        scores = recall_at_k(query, database, positives, ks)
                        valid = scores["n_valid"]
                        counts = [len(query), valid, *(round(valid * scores[k]) for k in ks)]
                        for scope in (site, "overall"):
                            totals[scope, severity, criterion] += counts
            db_idx.extend(indices)
            clean.append(vectors)
    rows = []
    for (site, severity, criterion), (n, valid, *hits) in sorted(totals.items()):
        rows.append(dict(site=site, severity=severity, criterion=criterion, n_queries=n,
                         n_valid=valid, **{f"recall@{k}": h / valid if valid else None
                                          for k, h in zip(ks, hits)}))
    return pd.DataFrame(rows)


def main():
    import multiprocessing
    import matplotlib
    import timm

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Import CPU decoding dependencies once in the clean worker parent.
    multiprocessing.set_forkserver_preload(["murkjepa.data.sealoc"])
    args = arguments()
    args.out = Path(args.out)
    (args.out / "features").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    ds = (SyntheticSurvey(args.synthetic_sites, args.synthetic_visits, args.synthetic_frames,
                          args.size, args.seed) if args.synthetic else
          SealocDataset(args.data_root, args.sites, size=args.size, cache_dir=args.out / "cache"))
    groups = visit_frames(ds, args)
    if not any(len(visits) >= 2 for visits in groups.values()):
        raise SystemExit("Need indexed images from at least two visits at the same selected site.")
    device = torch.device(args.device)
    model = timm.create_model(args.backbone, pretrained=args.pretrained, num_classes=0)
    if hasattr(model, "set_input_size"):
        model.set_input_size(img_size=args.size)
    model.to(device).eval()
    report = evaluate(ds, groups, model, args, device)
    report.to_csv(args.out / "recall.csv", index=False)
    report.to_json(args.out / "recall.json", orient="records", indent=2, double_precision=15)
    fig, ax = plt.subplots()
    for criterion, rows in report[report.site == "overall"].groupby("criterion"):
        ax.plot(rows.severity, rows["recall@1"], marker="o", label=criterion)
    ax.set(xlabel="Query degradation severity", ylabel="Overall recall@1", ylim=(-0.02, 1.02),
           xticks=range(6))
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "recall_at_1.png")
    plt.close(fig)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
