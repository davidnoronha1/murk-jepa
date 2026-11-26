"""Aligned image/depth crops and full-frame validation under reproducible water conditions."""

import numpy as np
import torch
from torch.utils.data import Dataset

from murkjepa.degrade.presets import degrade, params_for_severity
from murkjepa.train.train import loader
from .metrics import MetricAccumulator, depth_metrics


def murk_view(img, depth, severity, seed, held_out=False):
    if severity == 0:
        return img
    rng = np.random.default_rng(seed)
    params = params_for_severity(severity, rng, held_out)
    return degrade(img, params, depth, seed=int(rng.integers(2**63 - 1)))


def _fill_stereo(depth):
    valid = depth > 0
    # A crop may contain only holes even when the whole frame passes selection.
    median = depth[valid].quantile(0.5) if valid.any() else 3.
    return torch.where(valid, depth, median)


def _worker_init(worker_id):
    torch.set_num_threads(1)


def depth_loader(dataset, batches, c, *, validation=False):
    result = loader(dataset, batches, c, validation=validation)
    result.worker_init_fn = _worker_init
    return result


class DepthTrainExamples(Dataset):
    def __init__(self, frames, c):
        self.frames, self.c = frames, c
        target = c["target"]
        if target not in ("stereo", "fused", "teacher"):
            raise ValueError(f"Unknown depth target {target!r}")
        if target != "stereo":
            required = ["fused.npy"]
            if target == "teacher":
                required.append("teacher_depth.npy")
            for visit in frames.visit_dirs:
                for name in required:
                    if not (visit / name).is_file():
                        raise FileNotFoundError(f"Training with target={target} requires {visit / name}")
        frac = frames.frames.valid_frac
        keep = frac >= c["min_valid_frac"] if target == "stereo" else frac > 0.05
        self.indices = np.flatnonzero(keep)
        if not 0 < c["crop"] <= min(frames.hw):
            raise ValueError(f"crop must fit within cached frame dimensions {frames.hw}")
        low, high = c["severity_range"]
        if not 0 <= low <= high <= 8 or not 0 <= c["student_clean_prob"] <= 1:
            raise ValueError("Invalid severity_range or student_clean_prob")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, key):
        epoch, i = key
        c, frames = self.c, self.frames
        rng = np.random.default_rng((c["seed"], epoch, i))
        row = self.indices[i]
        h, w = frames.hw
        size = c["crop"]
        y, x = rng.integers([h - size + 1, w - size + 1])
        flip_y, flip_x = rng.integers(2, size=2)
        turns = rng.integers(4)

        def transform(array):
            crop = array[..., y:y+size, x:x+size]
            if flip_y:
                crop = crop[..., ::-1, :]
            if flip_x:
                crop = crop[..., ::-1]
            crop = np.rot90(crop, turns, axes=(-2, -1))
            return torch.from_numpy(crop.astype(np.float32, order="C"))

        clean = transform(frames.image(row)).div_(255)
        kind = c["target"]
        read = {"stereo": frames.stereo, "teacher": frames.teacher_depth, "fused": frames.fused}
        target = transform(read[kind](row))
        valid = target > 0 if kind == "stereo" else torch.ones_like(target, dtype=torch.bool)
        student = clean
        if rng.random() >= c["student_clean_prob"]:
            low, high = c["severity_range"]
            severity = int(rng.integers(low, high + 1))
            if severity:
                depth = target
                if kind != "fused":
                    fused = frames.fused(row)
                    depth = transform(fused) if fused is not None else _fill_stereo(target)
                student = murk_view(clean, depth, severity, int(rng.integers(2**63 - 1)))
        return student, clean, target[None], valid[None]


class _ValidationViews(Dataset):
    def __init__(self, frames, seed):
        self.frames, self.seed = frames, seed

    def __getitem__(self, key):
        i, severity = key
        image = torch.from_numpy(self.frames.image(i).astype(np.float32)).div_(255)
        stereo = torch.from_numpy(self.frames.stereo(i))
        if severity:
            fused = self.frames.fused(i)
            depth = torch.from_numpy(fused) if fused is not None else _fill_stereo(stereo)
            image = murk_view(image, depth, severity, (self.seed, i, severity))
        return image, stereo


class DepthValidation:
    def __init__(self, frames, c):
        self.severities = c["val_severities"]
        if not self.severities or c["val_stride"] < 1:
            raise ValueError("Validation requires severities and a positive stride")
        indices = []
        for _, visit in frames.frames.groupby("visit_dir", sort=False):
            sampled = visit.iloc[::c["val_stride"]]
            indices.extend(sampled.index[sampled.valid_frac >= 0.2])
        if not indices:
            raise ValueError("No sampled validation frames with valid_frac >= 0.2")
        self.layout, batches = [], []
        for sev in self.severities:
            for start in range(0, len(indices), c["batch"]):
                self.layout.append(sev)
                batches.append([(i, sev) for i in indices[start:start+c["batch"]]])
        self.loader = depth_loader(_ValidationViews(frames, c["seed"]), batches, c, validation=True)

    @torch.inference_mode()
    def score(self, model, device):
        device = torch.device(device)
        training = model.training
        model.eval()
        scores = {s: (MetricAccumulator(), MetricAccumulator()) for s in self.severities}
        try:
            for sev, (images, stereo) in zip(self.layout, self.loader):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    log_depth = model(images.to(device, non_blocking=True))
                for pred, gt in zip(log_depth[:, 0].float().exp().cpu(), stereo):
                    for align, accumulator in zip(("none", "median"), scores[sev]):
                        accumulator.update(depth_metrics(pred, gt, gt > 0, align))
        finally:
            model.train(training)
        metrics = {}
        for sev, (raw, median) in scores.items():
            raw = raw.compute()
            metrics[f"val_absrel_s{sev}"] = raw["absrel"]
            metrics[f"val_relief_s{sev}"] = raw["relief_rmse"]
            metrics[f"val_d1_s{sev}"] = raw["d1"]
            metrics[f"val_absrel_median_s{sev}"] = median.compute()["absrel"]
        metrics["val_score"] = float(np.mean([
            (metrics[f"val_absrel_s{s}"] + metrics[f"val_relief_s{s}"] / 0.1) / 2
            for s in scores
        ]))
        return metrics
