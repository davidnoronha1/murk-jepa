"""Fit a forward-facing metric scale on training images and verify it on validation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from depth_eval import native_depth
from depth_eval_flsea import resize_flsea_input
from murkjepa.depth.flsea import read_frame, read_pairs
from murkjepa.train.depth_train import load_depth_student
from murkjepa.train.train import save


@torch.inference_mode()
def predictions(model, manifest, short_side, device, stride):
    pairs = read_pairs(manifest)
    for offset in range(0, len(pairs), 8):
        rgb, target = zip(*(read_frame(manifest.parent, p) for p in pairs[offset:offset + 8]))
        image = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).to(device, torch.float32) / 255
        pred = model.predict_depth(resize_flsea_input(image, short_side))
        for z, gt in zip(native_depth(pred, target[0].shape), target):
            z, gt = z[::stride, ::stride], gt[::stride, ::stride]
            valid = np.isfinite(gt) & (gt > 0)
            if not valid.any() or not (np.isfinite(z[valid]) & (z[valid] > 0)).all():
                raise ValueError("Missing reference or invalid predictions in calibration batch")
            yield z[valid], gt[valid]


def fit_scale(samples):
    # Mean per-image AbsRel is a weighted L1 loss in the global scale factor.
    ratios, weights = [], []
    for pred, gt in samples:
        ratio = gt / pred
        ratios.append(ratio)
        weights.append(1 / (len(ratio) * ratio))
    ratios, weights = np.concatenate(ratios), np.concatenate(weights)
    order = np.argsort(ratios)
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    return float(ratios[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the calibration and checkpoint")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = state["config"]
    train, val = (Path(config[f"flsea_{part}_manifest"]) for part in ("train", "val"))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (train, val)]
    if hashes != state.get("flsea_manifest_sha256"):
        raise ValueError("Calibration manifests must match the mixed training checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    model = load_depth_student(args.checkpoint, args.device)
    scale = fit_scale(predictions(model, train, config["size"], args.device, stride=8))
    raw, calibrated = [], []
    for pred, gt in predictions(model, val, config["size"], args.device, stride=1):
        for factor, errors in ((1., raw), (scale, calibrated)):
            errors.append(np.mean(np.abs(np.clip(pred * factor, .05, 50) - gt) / gt))
    report = dict(factor=scale, validation_raw_absrel=float(np.mean(raw)),
                  validation_scaled_absrel=float(np.mean(calibrated)),
                  train_manifest_sha256=hashes[0], validation_manifest_sha256=hashes[1])
    (args.out / "scale_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["validation_scaled_absrel"] < report["validation_raw_absrel"]:
        state["model"]["head.bias"] += math.log(scale)
        state.pop("optimizer", None)
        state["flsea_scale_calibration"] = report
        save(args.out / "front_calibrated.pt", state)


if __name__ == "__main__":
    main()
