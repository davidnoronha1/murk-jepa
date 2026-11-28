"""Evaluate monocular predictions against valid stereo pixels on held-out visits."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from murkjepa.depth.cache import DepthFrames
from murkjepa.depth.metrics import DEPTH_METRICS, depth_metrics
from murkjepa.depth.teacher import DepthAnythingTeacher, align_inverse_depth, to_metric
from murkjepa.eval.compute import profile

HW = (336, 448)
METRICS = list(DEPTH_METRICS)
TEACHERS = ("teacher", "teacher_clean")


def frame_view(frames, i, severity, held_out=False):
    from murkjepa.depth.dataset import murk_view

    clean = torch.from_numpy(frames.image(i).copy()).float().div_(255)
    ref = frames.stereo(i)
    dense = frames.fused(i)
    if dense is None:
        valid = np.isfinite(ref) & (ref > 0)
        if not valid.any():
            raise ValueError(f"Frame {i} has no valid stereo or fused depth")
        dense = np.where(valid, ref, np.median(ref[valid]))
    seed = hash((int(i), int(severity), bool(held_out))) % (2**32)
    return clean, murk_view(clean, torch.from_numpy(dense), severity, seed, held_out), ref


def resize_rgb(batch):
    if batch.shape[-2:] == HW:
        return batch
    return F.interpolate(batch, HW, mode="bilinear", align_corners=False, antialias=True)


def native_depth(pred, hw):
    pred = pred.reshape(-1, 1, *pred.shape[-2:]).float()
    if pred.shape[-2:] != hw:
        pred = F.interpolate(pred, hw, mode="bilinear", align_corners=False)
    return pred[:, 0].cpu().numpy()


def oracle_depth(disp, ref):
    s, t = align_inverse_depth(disp, ref, ref > 0)
    return to_metric(disp, s, t, min_depth=.05, max_depth=50.)


def calibrate(frames, indices, teacher, device, batch):
    """Bound the pooled fit to 128 clean frames and 2048 valid pixels per frame."""
    fits = {}
    for visit, group in frames.frames.loc[indices].groupby("visit_dir"):
        ids = group.index.to_numpy()
        ids = ids[np.linspace(0, len(ids)-1, min(128, len(ids)), dtype=int)]
        path = Path(visit) / "teacher_disp.npy"
        cached = np.load(path, mmap_mode="r") if path.exists() else None
        pixels, depths = [], []
        for start in range(0, len(ids), batch):
            chunk = ids[start:start+batch]
            if cached is None:
                imgs = np.stack([frames.image(i) for i in chunk])
                disp = teacher(resize_rgb(torch.from_numpy(imgs).to(device).float() / 255))
                disp = native_depth(disp, imgs.shape[-2:])
            for j, i in enumerate(chunk):
                ref = frames.stereo(i).ravel()
                raw = disp[j] if cached is None else cached[int(group.loc[i, "index"])]
                raw = raw.ravel()
                valid = np.flatnonzero((ref > 0) & np.isfinite(raw) & np.isfinite(ref))
                take = valid[np.linspace(0, len(valid)-1, min(len(valid), 2048), dtype=int)]
                pixels.append(raw[take])
                depths.append(ref[take])
        x, z = np.concatenate(pixels)[None].astype(np.float32), np.concatenate(depths)[None]
        s, t = align_inverse_depth(x, z, z > 0)
        if not np.isfinite([s, t]).all():
            raise ValueError(f"Insufficient clean stereo observations for {visit}")
        fits[visit] = {"s": float(s), "t": float(t), "frames": ids.tolist(), "pixels": x.size}
    return fits


class TeacherPixels(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(pixel_values=x).predicted_depth


class AltitudePlane(nn.Module):
    def forward(self, x):
        # Profiling proxy for broadcasting one supplied scalar per image.
        return x[:, 0, :1, :1].expand(-1, x.shape[-2], x.shape[-1])


def teacher_cost(model, shape, device):
    try:
        return profile(model, shape, device)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        print(f"Teacher profile failed ({exc}). Timing forward passes without FLOP tracing.")
    cuda = torch.device(device).type == "cuda"
    cost = dict(params=sum(p.numel() for p in model.parameters()), gflops=np.nan, peak_vram_mb=0.)
    for bs in (1, 32):
        x = torch.zeros((bs, *shape[1:]), device=device)
        if cuda and bs == 1:
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        with torch.autocast(torch.device(device).type, torch.float16, enabled=cuda):
            model(x)
            times = []
            for _ in range(5):
                if cuda:
                    torch.cuda.synchronize(device)
                start = perf_counter()
                model(x)
                if cuda:
                    torch.cuda.synchronize(device)
                times.append((perf_counter() - start) * 1000)
        cost[f"latency_ms_bs{bs}"] = median(times)
        if cuda and bs == 1:
            cost["peak_vram_mb"] = (torch.cuda.max_memory_allocated(device) - baseline +
                                    sum(p.numel()*p.element_size() for p in model.parameters())) / 1024**2
    return cost


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dirs", required=True, nargs="+")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--severities", type=int, choices=range(9), nargs="+", default=list(range(9)))
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if min(args.batch, args.stride) < 1 or (args.max_frames is not None and args.max_frames < 1):
        ap.error("Batch, stride and frame limit must be positive")
    frames = DepthFrames(args.cache_dirs)
    selected = frames.frames.groupby("visit_dir", sort=False).cumcount() % args.stride == 0
    ids = frames.frames.index[selected & (frames.frames.valid_frac >= .2)].tolist()[:args.max_frames]
    if not ids:
        ap.error("No sampled frames have at least 20% valid stereo pixels")
    models, costs = {}, []
    teacher = None
    for spec in args.models:
        if spec in TEACHERS:
            if teacher is None:
                teacher = DepthAnythingTeacher(device=args.device)
                shared_cost = teacher_cost(TeacherPixels(teacher.model), (1, 3, 518, 686), args.device)
            name, model, cost = spec, teacher, shared_cost
        else:
            if spec == "plane":
                name, model = spec, AltitudePlane()
            elif spec.startswith("student:") and "=" in spec:
                from murkjepa.train.depth_train import load_depth_student
                name, path = spec[len("student:"):].split("=", 1)
                if not name or name in (*TEACHERS, "plane"):
                    ap.error(f"Invalid student name {name!r}")
                model = load_depth_student(path, args.device)
            else:
                ap.error(f"Unknown model spec {spec!r}")
            cost = profile(model, (1, 3, *HW), args.device)
        if name in models:
            ap.error(f"Duplicate model name {name!r}")
        models[name] = model
        costs.append(dict(model=name, **cost))

    fits = calibrate(frames, ids, teacher, args.device, args.batch) if teacher else {}
    rows = []
    cuda = torch.device(args.device).type == "cuda"
    for sev in dict.fromkeys(args.severities):
        for held in ([False, True] if sev and args.held_out else [False]):
            for start in range(0, len(ids), args.batch):
                chunk = ids[start:start+args.batch]
                clean, murky, refs = zip(*(frame_view(frames, i, sev, held) for i in chunk))
                inputs = resize_rgb(torch.stack(murky).to(args.device))
                for name, model in models.items():
                    with torch.autocast(torch.device(args.device).type, torch.float16, enabled=cuda):
                        if name == "plane":
                            alts = frames.frames.loc[chunk, "altitude"]
                            preds = [np.full_like(ref, a if a > 0 else np.nan) for ref, a in zip(refs, alts)]
                        else:
                            if name == "teacher_clean":
                                pred = model(resize_rgb(torch.stack(clean).to(args.device)))
                            elif name == "teacher":
                                pred = model(inputs)
                            else:
                                pred = model.predict_depth(inputs)
                            preds = native_depth(pred, refs[0].shape)
                    for i, raw, ref in zip(chunk, preds, refs):
                        meta = frames.frames.iloc[i]
                        aligns = ("affine_inv", "median") if name in TEACHERS else ("none", "median", "affine_inv")
                        for align in aligns:
                            pred, score_align, note = raw, align, ""
                            if name in TEACHERS and align == "affine_inv":
                                pred, score_align = oracle_depth(raw, ref), "none"
                                note = "Per-image oracle affine fit to evaluation stereo"
                            elif name in TEACHERS:
                                fit = fits[meta.visit_dir]
                                pred = to_metric(raw, fit["s"], fit["t"])
                                note = "Fixed clean visit affine calibration, then per-image stereo median scaling"
                            scores = depth_metrics(pred, ref, ref > 0, score_align)
                            rows.append(dict(model=name, severity=sev, held_out=held, align=align,
                                             visit=meta.visit, frame_index=i, image_label=meta.image_label,
                                             **scores, alignment_note=note))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    per = pd.DataFrame(rows)
    keys = ["model", "severity", "held_out", "align"]
    grouped = per.groupby(keys)
    averages = grouped[METRICS].mean()
    averages["n_images"] = grouped.n.apply(lambda n: (n > 0).sum())
    averages["alignment_note"] = grouped.alignment_note.first()
    results = averages.reset_index()
    results.to_csv(out / "results.csv", index=False)
    per.to_csv(out / "per_image.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "cost.csv", index=False)
    config = vars(args) | {"out": str(out), "frame_indices": ids, "clean_visit_calibration": fits}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for align, title in [("affine_inv", "Per-image affine fit to stereo (inverse depth)"),
                         ("none", "Raw metric depth (no stereo alignment)")]:
        headline = results[(results["align"] == align) & ~results.held_out]
        if headline.empty:
            continue
        print(title)
        for metric, label, scale in [("absrel", "AbsRel", 1), ("relief_rmse", "relief_rmse (mm)", 1000)]:
            print(label)
            table = headline.pivot(index="model", columns="severity", values=metric) * scale
            print(table.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
