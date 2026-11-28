"""Step-budgeted metric depth training with deterministic crops and validation."""

import csv
import hashlib
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from murkjepa.depth.cache import DepthFrames
from murkjepa.depth.dataset import DepthTrainExamples, DepthValidation, depth_loader
from murkjepa.depth.flsea import FLSeaDepthExamples, MixedDepthExamples, alternating_batches, flsea_validation, read_pairs
from murkjepa.depth.losses import depth_loss, gradient_matching, silog
from murkjepa.models.depth_net import build_depth_net
from .train import StepBatches, save


def load_depth_config(path, overrides=()):
    base = Path(__file__).resolve().parents[3] / "configs/depth_base.yaml"
    defaults = yaml.safe_load(base.read_text())
    values = yaml.safe_load(Path(path).read_text()) or {}
    for override in overrides:
        key, value = override.split("=", 1)
        values[key] = yaml.safe_load(value)
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return {**defaults, **values}


def _visit_dirs(c):
    train_sites = set(c["train_sites"])
    val_site, test_site = c["val_site"], c["test_site"]
    if {test_site, val_site} & train_sites or test_site == val_site:
        raise ValueError("Training, validation and test sites must be disjoint")
    root = Path(c["cache_root"])
    train, val = [], []
    for path in sorted(root.glob(f"*_s{c['size']}")):
        if path.name.startswith(test_site) or not (path / "done").is_file():
            continue
        with (path / "frames.csv").open() as f:
            site = (next(csv.DictReader(f), {}) or {}).get("site")
        if not site:
            site = next((s for s in (*train_sites, val_site) if path.name.startswith(s)), None)
        if site in train_sites:
            train.append(path)
        elif site == val_site:
            val.append(path)
    if not train or not val:
        raise ValueError(f"Missing completed training or validation visits under {root} for size {c['size']}")
    return train, val


def _student(c):
    return build_depth_net(c["model_size"], c["decoder_ch"])


def load_depth_student(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = _student(checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def _loss(pred, target, valid, c):
    if c["silog_lambda"] == 0.85:
        return depth_loss(pred, target, valid, c["w_grad"])
    si = silog(pred, target, valid, c["silog_lambda"])
    grad = gradient_matching(pred, target, valid)
    loss = si + c["w_grad"] * grad
    return loss, dict(loss=loss.item(), silog=si.item(), grad=grad.item())


def _truncate_metrics(path, fields, start):
    # Discard updates logged after the last durable checkpoint.
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with path.open() as src, staged.open("w") as dst:
            writer = csv.DictWriter(dst, fields)
            writer.writeheader()
            writer.writerows(row for row in csv.DictReader(src) if int(row["step"]) <= start)
        staged.replace(path)


def train_depth(c):
    c = {k: str(v) if isinstance(v, Path) else v for k, v in c.items()}
    out = Path(c["out"])
    last, best_path, csv_path = out / "last.pt", out / "best.pt", out / "metrics.csv"
    if not c["resume"] and (any(p.exists() for p in (last, best_path, csv_path))
                            or any(out.glob("events.out.tfevents.*"))):
        raise FileExistsError(f"Existing training run in {out}. Set resume=true or choose another out")
    if min(c["steps"], c["log_every"], c["eval_every"], c["batch"]) < 1 or c["warmup_steps"] < 0:
        raise ValueError("Need positive batch and step intervals and nonnegative warmup_steps")
    if not 0 <= c["silog_lambda"] <= 1 or c["init_depth"] <= 0:
        raise ValueError("Need silog_lambda in [0, 1] and positive init_depth")
    device = torch.device(c["device"])
    cuda = device.type == "cuda"
    flsea_paths = [c.get(key) for key in ("flsea_train_manifest", "flsea_val_manifest")]
    flsea_hashes = None
    if any(flsea_paths):
        if not all(flsea_paths):
            raise ValueError("Mixed FLSea training requires both manifests")
        if not 0 <= c["flsea_silog_lambda"] <= 1:
            raise ValueError("flsea_silog_lambda must be in [0, 1]")
        flsea_loss = {**c, "silog_lambda": c["flsea_silog_lambda"]}
        manifests = list(map(Path, flsea_paths))
        flsea_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests]
        flsea_train, flsea_val = (
            FLSeaDepthExamples(p.parent, read_pairs(p), c["size"], c["seed"])
            for p in manifests
        )
        train_scenes, val_scenes = set(flsea_train.scenes), set(flsea_val.scenes)
        # These two official FLSea sequences are the existing transfer test.
        test_scenes = {"canyons/u_canyon", "red_sea/sub_pier"}
        if train_scenes & val_scenes or (train_scenes | val_scenes) & test_scenes:
            raise ValueError("FLSea training, validation and test sequences must be disjoint")
    torch.manual_seed(c["seed"])
    model = _student(c).to(device)
    torch.nn.init.constant_(model.head.bias, math.log(c["init_depth"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    start, gpu_seconds, best = 0, 0., math.inf
    if c["resume"]:
        ck = torch.load(last, weights_only=True, map_location="cpu")
        mutable = {"steps", "num_workers", "out", "cache_root", "resume", "device", "log_every"}
        if (any(c.get(k) != v for k, v in ck["config"].items() if k not in mutable)
                or ck.get("flsea_manifest_sha256") != flsea_hashes):
            raise ValueError("Resume config differs from the checkpoint's training settings")
        start, gpu_seconds, best = ck["step"], ck["gpu_seconds"], ck["best"]
        if ck.get("score_version", 1) == 1:
            best = math.inf  # Legacy AbsRel scores use a different scale.
        if c["steps"] < start:
            raise ValueError("Step budget is below the checkpoint step")
        if start == c["steps"]:
            return last
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        if cuda and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        del ck
    elif c.get("init_checkpoint"):
        initial = torch.load(c["init_checkpoint"], weights_only=True, map_location="cpu")
        model.load_state_dict(initial["model"])

    train_dirs, val_dirs = _visit_dirs(c)
    examples = DepthTrainExamples(DepthFrames(train_dirs), c)
    if flsea_hashes is not None:
        sampler = alternating_batches(examples, flsea_train, c, start)
        batches = depth_loader(MixedDepthExamples(examples, flsea_train), sampler, c)
    else:
        batches = depth_loader(examples, StepBatches(len(examples), c, start), c)
    validation = DepthValidation(DepthFrames(val_dirs), c)
    git_hash = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True).stdout.strip() or "unknown"
    fields = ("step lr loss silog grad samples_seen gpu_seconds wall_seconds_per_step "
              "data_wait_seconds_per_step params val_score").split()
    for severity in c["val_severities"]:
        fields.extend(f"val_{key}_s{severity}" for key in ("absrel", "d1", "absrel_median", "relief"))
    if flsea_hashes is not None:
        fields.extend(("source", "val_flsea_absrel", "val_mixed_score"))
    out.mkdir(parents=True, exist_ok=True)
    if start and csv_path.exists():
        _truncate_metrics(csv_path, fields, start)
    warm = min(c["steps"], c["warmup_steps"])
    with SummaryWriter(str(out), purge_step=start + 1 if start else None) as tb, csv_path.open("a") as f:
        writer = csv.DictWriter(f, fields)
        first_row = f.tell() == 0
        if first_row:
            writer.writeheader()
        log_time, log_step = perf_counter(), start
        iterator = iter(batches)
        data_wait = perf_counter() - log_time
        for step in range(start + 1, c["steps"] + 1):
            wait_start = perf_counter()
            images, _, target, valid = next(iterator)
            data_wait += perf_counter() - wait_start
            images, target, valid = (x.to(device, non_blocking=True) for x in (images, target, valid))
            factor = (step / warm if step <= warm else
                      (1 + math.cos(math.pi * (step-warm-1) / max(1, c["steps"]-warm))) / 2)
            lr = optimizer.param_groups[0]["lr"] = c["lr"] * factor
            if cuda:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record(torch.cuda.current_stream(device))
            optimizer.zero_grad(set_to_none=True)
            loss_config = flsea_loss if flsea_hashes is not None and step % 2 == 0 else c
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                loss, metrics = _loss(model(images), target, valid, loss_config)
            if not math.isfinite(metrics["loss"]):
                raise FloatingPointError(f"Non-finite depth loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if cuda:
                end.record(torch.cuda.current_stream(device))
                end.synchronize()
                gpu_seconds += begin.elapsed_time(end) / 1000
            evaluate = step % c["eval_every"] == 0 or step == c["steps"]
            if not evaluate and step % c["log_every"]:
                continue
            metrics.update(step=step, lr=lr, samples_seen=step*c["batch"], gpu_seconds=gpu_seconds)
            if flsea_hashes is not None:
                metrics["source"] = "flsea" if step % 2 == 0 else "sealoc"
            if evaluate:
                metrics.update(validation.score(model, device))
                if flsea_hashes is not None:
                    metrics["val_flsea_absrel"] = flsea_validation(model, flsea_val, device, c["batch"])
                    sealoc_raw = sum(metrics[f"val_absrel_s{s}"] for s in c["val_severities"])
                    metrics["val_mixed_score"] = (sealoc_raw / len(c["val_severities"])
                                                  + metrics["val_flsea_absrel"]) / 2
            if first_row:
                metrics["params"] = sum(p.numel() for p in model.parameters())
                tb.add_text("model_params", str(metrics["params"]), step)
                first_row = False
            now = perf_counter()
            interval = step - log_step
            metrics.update(wall_seconds_per_step=(now-log_time)/interval,
                           data_wait_seconds_per_step=data_wait/interval)
            log_time, log_step, data_wait = now, step, 0.
            writer.writerow(metrics)
            f.flush()
            for key, value in metrics.items():
                if key not in ("step", "source"):
                    tb.add_scalar(key, value, step)
            if evaluate:
                score = metrics.get("val_mixed_score", metrics["val_score"])
                improved = score < best
                best = min(best, score)
                state = dict(config=c, step=step, samples_seen=metrics["samples_seen"],
                             gpu_seconds=gpu_seconds, best=best, score_version=2, git_hash=git_hash,
                             rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if cuda else None,
                             model=model.state_dict(), optimizer=optimizer.state_dict())
                if flsea_hashes is not None:
                    state["flsea_manifest_sha256"] = flsea_hashes
                if improved:
                    save(best_path, state)
                save(last, state)
    return last
