"""Compare ordinary and target-weighted metric fine-tuning on SAUVC."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from depth_eval_competition import decode_mask
from murkjepa.depth.losses import gradient_matching, silog
from murkjepa.train.depth_train import load_depth_student
from murkjepa.train.train import StepBatches, save


def load_frames(root, rows, short):
    images, depths, instances, classes = [], [], [], []
    for row in rows:
        image = cv2.imread(str(root / row["image"]), cv2.IMREAD_COLOR_RGB)
        with np.load(root / row["depth"], allow_pickle=False) as archive:
            depth = archive["axial_depth_m"]
        if image is None or image.shape[:2] != depth.shape:
            raise ValueError(f"Invalid RGB/depth pair: {row['image']}")
        w = round(depth.shape[1] * short / depth.shape[0])
        ids = np.zeros(depth.shape, dtype=np.uint8)
        kinds = []
        for i, target in enumerate(row["targets"], 1):
            ids[decode_mask(target["segmentation"], depth.shape)] = i
            kinds.append(target["category_id"])
        images.append(cv2.resize(image, (w, short), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
        depths.append(cv2.resize(depth, (w, short), interpolation=cv2.INTER_NEAREST_EXACT))
        instances.append(cv2.resize(ids, (w, short), interpolation=cv2.INTER_NEAREST_EXACT))
        classes.append(kinds)
    return (*[torch.from_numpy(np.stack(values)) for values in (images, depths, instances)], classes)


def target_depth_loss(log, z, valid, ids, max_id):
    log_error = log.float() - torch.where(valid, z, 1).log()
    errors = F.smooth_l1_loss(log_error, torch.zeros_like(log_error), reduction="none", beta=.2)
    supported = valid & (ids > 0)
    index = ids.flatten(1).long()
    sums = errors.new_zeros((errors.shape[0], max_id + 1))
    sums.scatter_add_(1, index, (errors * supported).flatten(1))
    counts = sums.new_zeros(sums.shape)
    counts.scatter_add_(1, index, supported.flatten(1).float())
    return (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


@torch.inference_mode()
def validate(model, frames, device, batch):
    model.eval()
    images, depths, instances, classes = frames
    by_class = {1: [], 4: []}
    full = []
    for start in range(0, len(images), batch):
        data = images[start:start + batch].to(device).float() / 255
        pred = model.predict_depth(data)[:, 0].cpu()
        for p, d, ids, kinds in zip(pred, depths[start:], instances[start:], classes[start:]):
            valid = d.isfinite() & (d >= .1) & (d <= 12)
            full.append(float(((p[valid] - d[valid]).abs() / d[valid]).mean()))
            for i, kind in enumerate(kinds, 1):
                mask = valid & (ids == i)
                if mask.sum() >= 3:
                    by_class[kind].append(float((p[mask].median() - d[mask].median()).abs()))
    return mean(full), mean(by_class[1]), mean(by_class[4])


def train(args, train_data, val_data, source_config, weight, name):
    out = args.out / name
    out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(2026)
    model = load_depth_student(args.initial, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=.01)
    rgb, depth, instance, classes = train_data
    max_id = max(map(len, classes))
    c = {"batch": args.batch, "steps": args.steps, "seed": 2026}
    best = math.inf
    with (out / "metrics.csv").open("w") as f:
        fields = ["step", "loss", "val_absrel", "gate_mae_m", "flare_mae_m"]
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for step, keys in enumerate(StepBatches(len(rgb), c, 0), 1):
            ix = [i for _, i in keys]
            x = rgb[ix].to(args.device).float() / 255
            z = depth[ix, None].to(args.device)
            ids = instance[ix, None].to(args.device)
            valid = z.isfinite() & (z >= .1) & (z <= 12)
            if step % 2:
                x, z, ids, valid = (v.flip(-1) for v in (x, z, ids, valid))
            model.train()
            optimizer.param_groups[0]["lr"] = .00015 * (
                min(step / 20, 1) * (.2 + .8 * (1 + math.cos(math.pi * step / args.steps)) / 2))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                pred = model(x)
            loss = silog(pred, z, valid, .5) + .5 * gradient_matching(pred, z, valid)
            if weight:
                loss = loss + weight * target_depth_loss(pred, z, valid, ids, max_id)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid loss at {name} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step % 40 == 0 or step == args.steps:
                raw, gate, flare = validate(model, val_data, args.device, args.batch)
                row = dict(step=step, loss=float(loss.detach()), val_absrel=raw,
                           gate_mae_m=gate, flare_mae_m=flare)
                writer.writerow(row)
                f.flush()
                if (gate + flare) / 2 < best:
                    best = (gate + flare) / 2
                    save(out / "best.pt", dict(config=source_config, model=model.state_dict(),
                                              step=step, target_weight=weight, validation=row))
                print(name, row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "initial"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--short", type=int, default=448)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.short) <= 0:
        parser.error("Steps, batch and input size must be positive")
    cv2.setNumThreads(1)
    path = args.root / "sauvc_adaptation.json"
    payload = path.read_bytes()
    data = json.loads(payload)
    test = {row["layout"] for row in json.loads((args.root / "sauvc_pairs.json").read_text())}
    train_rows, val_rows = ([r for r in data if r["split"] == part] for part in ("train", "val"))
    train_layouts, val_layouts = ({r["layout"] for r in rows} for rows in (train_rows, val_rows))
    if train_layouts & val_layouts or (train_layouts | val_layouts) & test or not val_rows:
        raise ValueError("Training, validation and test must be layout-disjoint and populated")
    initial = torch.load(args.initial, weights_only=True, map_location="cpu")
    config = dict(initial["config"], sauvc_short=args.short, sauvc_steps=args.steps,
                  sauvc_manifest_sha256=hashlib.sha256(payload).hexdigest())
    train_data = load_frames(args.root, train_rows, args.short)
    val_data = load_frames(args.root, val_rows, args.short)
    print(f"Loaded {len(train_rows)} training and {len(val_rows)} validation frames", flush=True)
    for name, weight in (("ordinary", 0.), ("target_weighted", 1.)):
        train(args, train_data, val_data, config, weight, name)


if __name__ == "__main__":
    main()
