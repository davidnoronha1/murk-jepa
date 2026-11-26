"""Step-budgeted training and pairwise validation of context encoders."""

import csv
import logging
import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from murkjepa.degrade.gpu import degrade_batch
from murkjepa.eval.probes import collapse_stats
from murkjepa.eval.retrieval import recall_at_k
from murkjepa.models import GRUPredictor, InfoNCE, JEPA, MLPPredictor

from . import make_encoder
from .datasets import TrainExamples, ValidationImages, collate_raw, source
from .distill import DEFAULTS as DISTILL_DEFAULTS, Distillation
from .gpu_augment import step_generator, training_views


def load_config(path, overrides=()):
    base = Path(__file__).resolve().parents[3] / "configs/train_base.yaml"
    config = yaml.safe_load(base.read_text())
    values = yaml.safe_load(Path(path).read_text()) or {}
    for override in overrides:
        key, value = override.split("=", 1)
        values[key] = yaml.safe_load(value)
    if values.get("method", config["method"]) in ("distill_jepa", "distill_contrastive"):
        config.update(DISTILL_DEFAULTS, pred_weight=1., reg_weight=0.)
    unknown = values.keys() - config.keys()
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return {**config, **values}


class Triplet(nn.Module):
    """Pose-supervised upper bound with descriptor-hard far negatives."""

    def __init__(self, encoder, margin):
        super().__init__()
        self.encoder = encoder
        self.margin = margin

    def loss(self, anchor, positive, candidates):
        batch = len(anchor)
        z = F.normalize(self.encoder(torch.cat((anchor, positive, candidates.flatten(0, 1)))).float())
        a, p, negatives = z.split([batch, batch, len(z) - 2 * batch])
        negatives = negatives.reshape(batch, -1, z.shape[-1])
        nearest = (a[:, None] * negatives).sum(-1).argmax(1)
        n = negatives[torch.arange(batch, device=z.device), nearest]
        loss = F.triplet_margin_loss(a, p, n, margin=self.margin)
        return loss, {"loss": loss.item()}


def objective(c, encoder):
    method = c["method"]
    if method in ("distill_jepa", "distill_contrastive"):
        return Distillation(encoder, {**DISTILL_DEFAULTS, **c})
    if method == "contrastive":
        return InfoNCE(encoder)
    if method == "triplet":
        return Triplet(encoder, c["triplet_margin"])
    predictor = {"temporal": GRUPredictor, "jepa": MLPPredictor}[method](c["emb_dim"])
    return JEPA(encoder, predictor, ema=c["ema"], reg=c["reg"], reg_weight=c["reg_weight"],
                pred_loss=c.get("pred_loss", "cosine"), pred_weight=c.get("pred_weight"))


class StepBatches:
    """Encode epoch in worker requests and seek directly to a resumed minibatch."""

    def __init__(self, length, c, start):
        self.length, self.c, self.start = length, c, start
        self.per_epoch = length // c["batch"]
        if not self.per_epoch:
            raise ValueError(f"Only {length} training examples available for batch size {c['batch']}")

    def __iter__(self):
        c = self.c
        order = None
        for step in range(self.start, c["steps"]):
            epoch, offset = divmod(step, self.per_epoch)
            if order is None or offset == 0:
                rng = torch.Generator().manual_seed(c["seed"] + epoch)
                order = torch.randperm(self.length, generator=rng).tolist()
            start = offset * c["batch"]
            yield [(epoch, i) for i in order[start:start+c["batch"]]]


def loader(dataset, batches, c, *, validation=False, collate_fn=None):
    workers = min(2, c["num_workers"]) if validation else c["num_workers"]
    return DataLoader(dataset, batch_sampler=batches, num_workers=workers, collate_fn=collate_fn,
                      generator=torch.Generator().manual_seed(c["seed"]),
                      multiprocessing_context="forkserver" if workers else None,
                      persistent_workers=workers > 0 and not validation,
                      pin_memory=torch.device(c["device"]).type == "cuda")


class Validation:
    def __init__(self, ds, c):
        images = ValidationImages(ds, c)
        self.pairs = images.pairs
        self.layout = []
        batches = []
        for v, indices in enumerate(images.frames.visits):
            for severity in (0, 5):
                for start in range(0, len(indices), c["batch"]):
                    batches.append([(i, severity) for i in indices[start:start+c["batch"]]])
                    self.layout.append((v, severity))
        self.loader = loader(images, batches, c, validation=True)
        self.raw = images.raw
        self.seed = c["seed"]

    @torch.inference_mode()
    def score(self, encoder, device, predictor=None):
        encoder.eval()
        vectors = {}
        predicted = {}
        generator = step_generator(device, self.seed, 0) if self.raw else None
        for key, images in zip(self.layout, self.loader):
            if self.raw:
                frames, metres = images
                images = frames.to(device, non_blocking=True).float().div_(255)
                if key[1]:
                    depth = metres.to(images, non_blocking=True)[:, None, None].expand_as(images[:, 0])
                    severity = torch.full((len(images),), key[1], device=device)
                    images = degrade_batch(images, severity, depth, generator)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                z = encoder(images.to(device, non_blocking=True))
                if predictor is not None:
                    p = predictor(z)
                    predicted.setdefault(key, []).append(F.normalize(p.float()).cpu().numpy())
            vectors.setdefault(key, []).append(F.normalize(z.float()).cpu().numpy())
        metrics = self._metrics(vectors)
        if predicted:
            metrics.update(self._metrics(predicted, predicted_space=True))
        encoder.train()
        return metrics

    def _metrics(self, vectors, predicted_space=False):
        vectors = {key: np.concatenate(parts) for key, parts in vectors.items()}
        metrics = {}
        ks = (1,) if predicted_space else (1, 5)
        prefix = "val_pred" if predicted_space else "val"
        for severity, label in [(0, "clean"), (5, "murk")]:
            pairs = [recall_at_k(vectors[q, severity], vectors[d, 0], pos, ks)
                     for q, d, pos in self.pairs]
            for k in ks:
                metrics[f"{prefix}_{label}_r{k}"] = np.mean([p[k] for p in pairs]).item()
        if predicted_space:
            return metrics
        clean = np.concatenate([v for (_, s), v in vectors.items() if s == 0])
        metrics["val_eff_rank"] = collapse_stats(torch.from_numpy(clean))["eff_rank"]
        metrics["val_score"] = (metrics["val_clean_r1"] + metrics["val_murk_r1"]) / 2
        return metrics


def save(path, state):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        torch.save(state, staged)
        os.replace(staged, path)


def train(c):
    c = {k: str(v) if isinstance(v, Path) else v for k, v in c.items()}
    out = Path(c["out"])
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    csv_path = out / "metrics.csv"
    device = torch.device(c["device"])
    cuda = device.type == "cuda"
    mode = c.setdefault("augment_device", "cpu")
    if mode not in ("cpu", "cuda", "torch") or (mode == "cuda" and not cuda):
        raise ValueError("augment_device must be cpu, torch, or cuda with a CUDA training device")
    if min(c["steps"], c["eval_every"], c["log_every"]) < 1 or c["batch"] < 2:
        raise ValueError("Need positive step intervals and batch >= 2")
    if not c["resume"] and (csv_path.exists() or last.exists()):
        raise FileExistsError(f"Existing training run in {out}. Set resume=true or choose another out")
    torch.manual_seed(c["seed"])
    encoder = make_encoder(c)
    model = objective(c, encoder).to(device)
    if isinstance(model, JEPA):
        c.update(pred_loss=model.pred_loss, pred_weight=model.pred_weight, reg_weight=model.reg_weight)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=c["lr"], weight_decay=c["weight_decay"])
    start, gpu_seconds, streak, best = 0, 0., 0, -math.inf
    distill = isinstance(model, Distillation)
    teacher_seconds = 0.
    if distill:
        teacher_params = sum(p.numel() for p in model.teacher.parameters())
    if c["resume"]:
        ck = torch.load(last, weights_only=True, map_location="cpu")
        mutable = {"steps", "num_workers", "out", "cache_dir", "resume", "device", "log_every"}
        old_config = ck["config"]
        old_config.setdefault("augment_device", "cpu")
        if not isinstance(model, (JEPA, Distillation)):
            mutable.update(("reg_weight", "pred_loss", "pred_weight"))
        elif "pred_loss" not in old_config:
            old_config.update(pred_loss="smooth_l1_legacy", pred_weight=1.0)
        if any(c[key] != value for key, value in old_config.items() if key not in mutable):
            raise ValueError("Resume config differs from the checkpoint's training settings")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start, gpu_seconds, streak, best = (ck[k] for k in ("step", "gpu_seconds", "streak", "best"))
        if distill:
            teacher_seconds = ck["teacher_gpu_seconds"]
        torch.set_rng_state(ck["rng"])
        if cuda and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        if c["steps"] < start:
            raise ValueError("Step budget is below the checkpoint step")
        if start == c["steps"]:
            return last
        del ck
    # Cache misses start decode loaders. Isolate their RNG use from SIGReg.
    with torch.random.fork_rng(devices=[]):
        examples = TrainExamples(source(c), c)
        sampler = StepBatches(len(examples), c, start)
        batches = loader(examples, sampler, c, collate_fn=collate_raw if examples.raw else None)
        validation = Validation(source(c, validation=True), c)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                         text=True, capture_output=True).stdout.strip() or "unknown"
    fields = ("step epoch samples_seen gpu_seconds lr loss pred_loss reg_loss std_mean std_min "
              "pred_loss_raw reg_loss_raw pred_reg_ratio wall_seconds_per_step data_wait_seconds_per_step "
              "eff_rank val_clean_r1 val_clean_r5 val_murk_r1 val_murk_r5 val_eff_rank val_score").split()
    if distill:
        fields.extend(("teacher_gpu_seconds", "teacher_params"))
    if c["method"] == "distill_jepa":
        fields.extend(("val_pred_clean_r1", "val_pred_murk_r1"))
    if start and csv_path.exists():
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            legacy_metrics = "pred_loss_raw" not in (reader.fieldnames or ())
            rows = [r for r in reader if int(r["step"]) <= start]
        if legacy_metrics and isinstance(model, JEPA):
            for row in rows:
                row["pred_loss_raw"] = row["pred_loss"]
                row["reg_loss_raw"] = row["reg_loss"]
                weighted_reg = float(row["reg_loss"]) * model.reg_weight
                row["reg_loss"] = weighted_reg
                if weighted_reg:
                    row["pred_reg_ratio"] = float(row["pred_loss"]) / weighted_reg
        with csv_path.open("w") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
    with SummaryWriter(str(out), purge_step=start + 1 if start else None) as tb, csv_path.open("a") as f:
        writer = csv.DictWriter(f, fields)
        if f.tell() == 0:
            writer.writeheader()
        warm = min(c["steps"], c["warmup_steps"])
        last_log_time = perf_counter()
        last_log_step = start
        iterator = iter(batches)
        data_wait = perf_counter() - last_log_time
        for step in range(start + 1, c["steps"] + 1):
            wait_start = perf_counter()
            batch = next(iterator)
            data_wait += perf_counter() - wait_start
            factor = (step / warm if step <= warm else
                      (1 + math.cos(math.pi * (step-warm-1) / max(1, c["steps"]-warm))) / 2)
            lr = optimizer.param_groups[0]["lr"] = c["lr"] * factor
            if examples.raw:
                frames, sizes, _ = batch
                batch = training_views(frames.to(device, non_blocking=True),
                                       sizes.to(device, non_blocking=True), c,
                                       step_generator(device, c["seed"], step))
            else:
                batch = [x.to(device, non_blocking=True) for x in batch]
            if cuda:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(torch.cuda.current_stream(device))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                loss_fn = model.loss_temporal if c["method"] == "temporal" else model.loss
                loss, metrics = loss_fn(*batch)
            loss.backward()
            optimizer.step()
            if isinstance(model, JEPA):
                model.update_target()
            if cuda:
                end.record(torch.cuda.current_stream(device))
                end.synchronize()
                gpu_seconds += begin.elapsed_time(end) / 1000
            if distill:
                teacher_seconds += metrics["teacher_gpu_seconds"]
                metrics.update(teacher_gpu_seconds=teacher_seconds, teacher_params=teacher_params)
            evaluate = step % c["eval_every"] == 0 or step == c["steps"]
            if not evaluate and step % c["log_every"]:
                continue
            encoder.eval()
            with torch.no_grad():
                images = batch[0][:, -1] if c["method"] == "temporal" else batch[0]
                metrics.update(collapse_stats(encoder(images)))
            encoder.train()
            metrics.update(step=step, epoch=(step-1)//sampler.per_epoch, samples_seen=step*c["batch"],
                           gpu_seconds=gpu_seconds, lr=lr)
            if evaluate:
                predictor = model.predictor if c["method"] == "distill_jepa" else None
                metrics.update(validation.score(encoder, device, predictor))
                streak = streak + 1 if metrics["val_eff_rank"] < 2 else 0
                if streak == 3:
                    message = "Validation effective rank below 2 for three consecutive evaluations"
                    logging.warning(message)
                    tb.add_text("warning", message, step)
            now = perf_counter()
            interval = step - last_log_step
            metrics.update(wall_seconds_per_step=(now - last_log_time) / interval,
                           data_wait_seconds_per_step=data_wait / interval)
            last_log_time, last_log_step, data_wait = now, step, 0.
            writer.writerow(metrics)
            f.flush()
            for key, value in metrics.items():
                if key != "step":
                    tb.add_scalar(key, value, step)
            if evaluate:
                improved = metrics["val_score"] > best
                best = max(best, metrics["val_score"])
                state = dict(config=c, git_hash=git, step=step, samples_seen=metrics["samples_seen"],
                             gpu_seconds=gpu_seconds, streak=streak, best=best, rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(device) if cuda else None,
                             model=model.state_dict(), optimizer=optimizer.state_dict(),
                             encoder=encoder.state_dict())
                if distill:
                    state.update(predictor=model.predictor.state_dict(), teacher_dim=model.teacher_dim,
                                 teacher_gpu_seconds=teacher_seconds)
                if improved:
                    save(out / "best.pt", state)
                save(last, state)
    return last
