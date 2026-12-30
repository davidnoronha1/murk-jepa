"""Chronological SEALOC retrieval with clean databases and degraded queries."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from functools import cached_property
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from murkjepa.data.image_cache import CachedImages, build_image_cache
from murkjepa.data.positives import footprint_sweep, pose_sweep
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
    parser.add_argument("--frame", choices=("crop", "full"))
    parser.add_argument("--iou-thresholds", type=float, nargs="+")
    parser.add_argument("--pose-dists", type=float, nargs="+")
    parser.add_argument("--sites", nargs="+")
    for key in ("size", "batch", "max-per-visit", "synthetic-sites", "synthetic-visits",
                "synthetic-frames", "seed"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--extractor", "--backbone", dest="extractor")
    parser.add_argument("--protocol", choices=("pairwise", "pooled"))
    parser.add_argument("--severities", type=int, nargs="+", choices=range(9))
    parser.add_argument("--vocab-sites", nargs="+")
    parser.add_argument("--fit-images", type=int)
    if "backbone" in defaults:
        defaults["extractor"] = defaults.pop("backbone")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    if min(args.size, args.batch) < 1 or (args.max_per_visit is not None and args.max_per_visit < 1):
        parser.error("size, batch and max-per-visit must be positive")
    if args.frame not in ("crop", "full"):
        parser.error("frame must be crop or full")
    if not args.iou_thresholds or any(not 0 <= t <= 1 for t in args.iou_thresholds):
        parser.error("iou-thresholds must be in [0, 1]")
    if not args.pose_dists or any(not np.isfinite(d) or d < 0 for d in args.pose_dists):
        parser.error("pose-dists must be finite and nonnegative")
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    if args.protocol not in ("pairwise", "pooled"):
        parser.error("protocol must be pairwise or pooled")
    if args.fit_images < 1:
        parser.error("fit-images must be positive")
    if not args.severities or any(type(s) is not int or s not in range(9) for s in args.severities):
        parser.error("severities must be integers from 0 to 8")
    args.severities = sorted(set(args.severities))
    return args


def visit_frames(ds, args):
    groups = defaultdict(lambda: defaultdict(list))
    for i in range(len(ds)):
        site = ds.site_id(i)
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


def digest(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def cache_context(args):
    context = (args.size, args.max_per_visit, args.seed, args.synthetic, args.synthetic_frames,
            args.synthetic_visits, str(args.device))
    return context if args.synthetic or args.frame == "crop" else (*context, args.frame)


def features(visit, severity, extractor, args, device=None, *, state=None):
    if extractor is None:
        # Read-only compatibility with feature-only callers using the original timm cache.
        import timm

        key = digest(1, args.backbone, timm.__version__, args.pretrained, args.seed,
                     args.size, str(device), args.synthetic, args.synthetic_frames,
                     args.synthetic_visits, severity, visit.identities)
        return np.load(args.out / "features" / f"{key}.npy", mmap_mode="r")
    if state is None:
        state = extractor.state_key()
    first = visit.indices[0]
    key = digest(state, cache_context(args), visit.ds.site_id(first), visit.ds.survey_id(first),
                 severity, visit.identities)
    cache = args.out / "features" / f"{key}.npy"
    if not cache.exists():
        # A full visit of VLAD vectors can be large. Write batches directly to disk.
        with TemporaryDirectory(dir=cache.parent) as temp:
            path = Path(temp) / cache.name
            offset = 0
            for images in visit.batches(severity):
                batch = extractor(images)
                if offset == 0:
                    shape = (len(visit.indices), batch.shape[1])
                    vectors = np.lib.format.open_memmap(path, "w+", batch.dtype, shape)
                vectors[offset:offset + len(batch)] = batch
                offset += len(batch)
            del vectors
            os.replace(path, cache)
    return np.load(cache, mmap_mode="r")


def fit_vocabulary(ds, groups, site, extractor, base_state, args):
    sources = args.vocab_sites if args.vocab_sites is not None else set(groups) - {site}

    def database_frames(sites):
        frames = []
        for source in sorted(set(sites).intersection(groups)):
            visits = groups[source]
            latest = ds.timestamp(visits[-1][0])
            for visit in visits:
                if ds.timestamp(visit[0]) < latest:
                    frames.extend(visit)
        return frames

    candidates = database_frames(sources)
    if not candidates:
        print(f"Warning: no vocabulary database images available from {sorted(sources)}. "
              f"Fitting on clean database images from evaluated site {site}.")
        candidates = database_frames([site])
    rng = np.random.default_rng(args.seed)
    indices = sorted(rng.choice(candidates, min(args.fit_images, len(candidates)),
                                replace=False).tolist())
    identities = frame_info(ds, indices)
    key = digest(base_state, cache_context(args), identities)
    cache = args.out / "vocab" / f"{key}.pt"
    if cache.exists():
        extractor.load_vocab(cache)
        return
    batches = VisitBatches(ds, indices, identities, args)
    extractor.fit(batches.batches(0))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as temp:
        path = Path(temp) / cache.name
        extractor.save_vocab(path)
        os.replace(path, cache)


KS = (1, 5, 10)
RECALL = [f"recall@{k}" for k in KS]


def comparisons(ds, query, history, protocol, iou_thresholds=(0.1,), pose_dists=(5.0,)):
    start = ds.timestamp(query[0])
    databases = [(ds.survey_id(idx[0]), idx, vec) for idx, vec in history
                 if ds.timestamp(idx[0]) < start]
    if protocol == "pooled" and len(databases) > 1:
        names, indices, vectors = zip(*databases)
        databases = [("+".join(names), [i for idx in indices for i in idx],
                      np.concatenate(vectors))]
    for name, indices, vectors in databases:
        ious = footprint_sweep(ds, query, indices, iou_thresholds)
        poses = pose_sweep(ds, query, indices, pose_dists, max_yaw_deg=180)
        labels = {f"footprint_iou_{np.format_float_positional(t, trim='-')}": p for t, p in ious.items()}
        labels.update({f"pose_{np.format_float_positional(d, trim='-')}m": p for d, p in poses.items()})
        yield name, vectors, labels


def evaluate(ds, groups, extractor, args):
    rows = []
    needs_fit, base_state = extractor.needs_fit, extractor.state_key()
    for site, visits in groups.items():
        if args.sites is not None and site not in args.sites:
            continue
        if ds.timestamp(visits[0][0]) == ds.timestamp(visits[-1][0]):
            continue
        if needs_fit:
            fit_vocabulary(ds, groups, site, extractor, base_state, args)
        state = extractor.state_key()
        history = []
        for indices in visits:
            visit = VisitBatches(ds, indices, frame_info(ds, indices), args)
            clean = features(visit, 0, extractor, args, state=state)
            targets = list(comparisons(ds, indices, history, args.protocol,
                                       args.iou_thresholds, args.pose_dists))
            history.append((indices, clean))
            if not targets:
                continue
            for severity in args.severities:
                query = features(visit, severity, extractor, args, state=state) if severity else clean
                for name, database, labels in targets:
                    for criterion, positives in labels.items():
                        scores = recall_at_k(query, database, positives, KS)
                        valid = scores["n_valid"]
                        rows.append(dict(site=site, query_visit=ds.survey_id(indices[0]),
                                         db_visit=name, severity=severity, criterion=criterion,
                                         n_queries=len(query), n_valid=valid,
                                         **{f"recall@{k}": scores[k] if valid else np.nan
                                            for k in KS}))
    if not rows:
        raise SystemExit("Need indexed images from at least two chronological visits at a selected site.")
    return pd.DataFrame(rows)


def summarize(pairs, protocol):
    data = pd.concat([pairs, pairs.assign(site="overall")], ignore_index=True)
    keys = ["site", "severity", "criterion"]
    groups = data.groupby(keys)
    counts = groups[["n_queries", "n_valid"]].sum()
    if protocol == "pairwise":
        means = groups[RECALL].mean()
    else:
        hits = data[RECALL].mul(data.n_valid, axis=0)
        means = data.assign(**hits).groupby(keys)[RECALL].sum().div(
            counts.n_valid.replace(0, np.nan), axis=0)
    return counts.join(means).reset_index()


def write_table(pairs, report, path):
    lines = ["# Retrieval on clean queries (severity 0)"]
    clean = pd.concat([pairs, report.assign(query_visit="Mean", db_visit="—")])
    clean = clean[clean.severity == 0]
    for criterion, group in clean.groupby("criterion"):
        lines.extend(["", f"## {criterion}", "",
                      "| Site | Query visit | Database visit | Valid | R@1 (%) | R@5 (%) | R@10 (%) |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for site in [*pairs.site.unique(), "overall"]:
            for row in group[group.site == site].to_dict("records"):
                values = [site, row["query_visit"], row["db_visit"], row["n_valid"]]
                values.extend(f"{row[k] * 100:.1f}" if pd.notna(row[k]) else "—" for k in RECALL)
                lines.append("| " + " | ".join(map(str, values)) + " |")
    if clean.empty:
        lines.extend(["", "Severity 0 was not evaluated."])
    path.write_text("\n".join(lines) + "\n")


def main():
    import multiprocessing
    import matplotlib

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
          SealocDataset(args.data_root, size=args.size, frame=args.frame, cache_dir=args.out / "cache"))
    groups = visit_frames(ds, args)
    if not args.synthetic and args.pretrained:
        os.environ.setdefault("HF_HOME", str(Path("../data/cache/hf").resolve()))
    from murkjepa.eval.extractors import get_extractor

    options = {"seed": args.seed} if args.extractor == "anyloc" else {}
    size = None if args.frame == "full" and not args.synthetic and args.extractor == "anyloc" else args.size
    extractor = get_extractor(args.extractor, args.device, pretrained=args.pretrained,
                              size=size, **options)
    pairs = evaluate(ds, groups, extractor, args)
    report = summarize(pairs, args.protocol)
    pairs.to_csv(args.out / "recall_pairs.csv", index=False)
    write_table(pairs, report, args.out / "recall_pairs_table.md")
    report.to_csv(args.out / "recall.csv", index=False)
    report.to_json(args.out / "recall.json", orient="records", indent=2, double_precision=15)
    fig, ax = plt.subplots()
    for criterion, rows in report[report.site == "overall"].groupby("criterion"):
        ax.plot(rows.severity, rows["recall@1"], marker="o", label=criterion)
    ax.set(xlabel="Query degradation severity", ylabel="Overall recall@1", ylim=(-0.02, 1.02),
           xticks=args.severities)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "recall_at_1.png")
    plt.close(fig)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
