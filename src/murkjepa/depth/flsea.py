"""Load aligned FLSea color and metric depth, with optional mixed training."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from murkjepa.train.train import StepBatches


def read_pairs(manifest):
    """Read RGB and depth paths from SPADE's whitespace-separated list format."""
    pairs = []
    for line in manifest.read_text().splitlines():
        tokens = line.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        if len(tokens) < 2:
            raise ValueError(f"Expected RGB and depth paths in {manifest}: {line}")
        rgb, depth = map(Path, tokens[:2])
        if depth.stem != f"{rgb.stem}_SeaErra_abs_depth":
            raise ValueError(f"RGB and depth timestamps differ: {rgb}, {depth}")
        pairs.append((rgb, depth))
    if not pairs or any(len(set(column)) != len(pairs) for column in zip(*pairs)):
        raise ValueError(f"{manifest} must contain one-to-one RGB/depth pairs")
    return pairs


def scenes_for(pairs, path_parts):
    if not path_parts:
        return ["all_frames"] * len(pairs)
    scenes = []
    for rgb, depth in pairs:
        path = rgb.parts[:path_parts]
        if len(rgb.parts) <= path_parts or path != depth.parts[:path_parts]:
            raise ValueError(f"RGB and depth must be under the same scene directory: {rgb}, {depth}")
        scenes.append("/".join(path))
    return scenes


def read_frame(root, paths):
    rgb = cv2.imread(str(root / paths[0]), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(root / paths[1]), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        raise ValueError(f"Could not decode {paths}")
    if (rgb.shape != (*depth.shape, 3) or depth.ndim != 2
            or rgb.dtype != np.uint8 or depth.dtype != np.float32):
        raise ValueError(f"Expected matched RGB uint8 and metric float32 depth grids for {paths}")
    if not (np.isfinite(depth) & (depth > 0)).any():
        raise ValueError(f"No valid reference depth for {paths}")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth


class FLSeaDepthExamples:
    """Resize complete scenes and keep missing reference pixels out of supervision."""

    def __init__(self, root, pairs, short_side, seed):
        self.root, self.pairs = root, pairs
        self.seed, self.short_side = seed, short_side
        self.scenes = scenes_for(pairs, 2)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, key):
        epoch, i = key
        rgb, target = read_frame(self.root, self.pairs[i])
        scale = self.short_side / min(target.shape)
        h, w = (round(side * scale) for side in target.shape)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if epoch >= 0:
            target = cv2.resize(target, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
            if np.random.default_rng((self.seed, epoch, i)).integers(2):
                rgb, target = rgb[:, ::-1], target[:, ::-1]
        rgb = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255)
        target = torch.from_numpy(np.ascontiguousarray(target))[None]
        valid = target.isfinite() & (target > 0)
        return rgb, rgb, target, valid


class MixedDepthExamples:
    def __init__(self, sealoc, flsea):
        self.sources = (sealoc, flsea)

    def __getitem__(self, key):
        source, sample = key
        return self.sources[source][sample]


def alternating_batches(sealoc, flsea, c, start):
    """Alternate homogeneous batches so both cameras retain their input geometry."""
    lengths = len(sealoc), len(flsea)
    streams = [
        iter(StepBatches(length, {**c, "steps": (c["steps"] + 1 - source) // 2},
                         (start + 1 - source) // 2))
        for source, length in enumerate(lengths)
    ]
    for step in range(start, c["steps"]):
        source = step % 2
        yield [(source, sample) for sample in next(streams[source])]


@torch.inference_mode()
def flsea_validation(model, examples, device, batch):
    training = model.training
    model.eval()
    errors = defaultdict(list)
    pairs = [(-1, i) for i in range(len(examples))]
    batches = [pairs[i:i + batch] for i in range(0, len(pairs), batch)]
    try:
        for ids, (images, _, target, valid) in zip(batches, DataLoader(examples, batch_sampler=batches)):
            pred = model.predict_depth(images.to(device)).float()
            pred = F.interpolate(pred, target.shape[-2:], mode="bilinear", align_corners=False)
            pred = pred.cpu().clamp(.05, 50)
            denom = torch.where(valid, target, 1.)
            values = torch.where(valid, (pred - target).abs() / denom, 0.)
            absrels = values.flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
            for (_, i), absrel, supported in zip(ids, absrels.tolist(), valid.flatten(1).any(1).tolist()):
                if supported:
                    errors[examples.scenes[i]].append(absrel)
    finally:
        model.train(training)
    if set(errors) != set(examples.scenes):
        raise ValueError("A FLSea validation scene has no supported depth pixels")
    return float(np.mean([np.mean(scene) for scene in errors.values()]))
