"""Evaluate frozen monocular depth models on paired FLSea RGB and metric TIFFs."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from depth_eval import native_depth
from murkjepa.depth.flsea import read_frame, read_pairs, scenes_for
from murkjepa.depth.metrics import DEPTH_METRICS, depth_metrics
from murkjepa.depth.teacher import DepthAnythingTeacher, align_inverse_depth, to_metric
from murkjepa.train.depth_train import load_depth_student


BANDS = {"all_valid": (0, math.inf), "0.1_to_12m": (0.1, 12)}


def resize_flsea_input(image, short_side):
    h, w = image.shape[-2:]
    scale = short_side / min(h, w)
    return F.interpolate(image, (round(h * scale), round(w * scale)),
                         mode="bilinear", align_corners=False, antialias=True)


def fit_from_inverse(pred_inv, reference, mask):
    disparity = torch.as_tensor(pred_inv, dtype=torch.float64)
    depth = torch.as_tensor(reference, dtype=torch.float64)
    s, t = align_inverse_depth(disparity, depth, mask)
    if not torch.isfinite(torch.stack((s, t))).all():
        raise ValueError("Per-image inverse-depth alignment could not be fitted")
    return to_metric(disparity, s, t, min_depth=.05, max_depth=50).numpy()


def parse_students(values):
    students = {}
    for value in values:
        name, sep, checkpoint = value.partition("=")
        if not name or not sep or not checkpoint or name in {*students, "teacher", "constant_2m"}:
            raise ValueError("Use distinct --student NAME=CHECKPOINT arguments")
        students[name] = Path(checkpoint)
    return students


def make_panel(examples, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, first_depth_panels = examples[0]
    nrows, ncols = len(examples), len(first_depth_panels) + 1
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, layout="constrained",
                             figsize=(2.45 * ncols, 1.7 * nrows + .4))
    fig.suptitle("White marks missing reference depth. Raw predictions show the full frame.")
    for axes_row, (label, image, panels) in zip(axes, examples):
        axes_row[0].set_title(label)
        axes_row[0].imshow(image)
        valid = np.isfinite(panels[0][1]) & (panels[0][1] > 0)
        for ax, (title, depth) in zip(axes_row[1:], panels):
            ax.set_title(title)
            values = depth if title.endswith(" raw") else np.ma.masked_where(~valid, depth)
            shown = ax.imshow(values, vmin=.5, vmax=8, cmap="viridis")
        for ax in axes_row:
            ax.axis("off")
    fig.colorbar(shown, ax=axes[:, 1:].ravel().tolist(), shrink=.72, extend="both", label="Depth (m)")
    fig.savefig(out / "panel.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args):
    checkpoints = parse_students(args.student)
    students = {name: load_depth_student(ckpt, args.device) for name, ckpt in checkpoints.items()}
    teacher = DepthAnythingTeacher(device=args.device) if args.teacher else None
    pairs = read_pairs(args.manifest)
    scenes = scenes_for(pairs, args.scene_path_parts)
    counts = Counter(scenes)
    examples_per_scene = max(1, 4 // len(counts))
    seen = defaultdict(int)
    rows, panels = [], []
    for i, (paths, scene) in enumerate(zip(pairs, scenes)):
        rgb, ref = read_frame(args.root, paths)
        image = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(args.device, torch.float32) / 255
        resized = resize_flsea_input(image, args.student_short)
        student_h, student_w = resized.shape[-2:]
        predictions = {name: native_depth(student.predict_depth(resized), ref.shape)[0]
                       for name, student in students.items()}
        if any(not (np.isfinite(pred).all() and (pred > 0).all()) for pred in predictions.values()):
            raise ValueError(f"Invalid student prediction for {paths[0]}")
        raw = predictions | {"constant_2m": np.full_like(ref, 2)}
        inverse = {name: np.reciprocal(pred.astype(np.float64)) for name, pred in raw.items()}
        if teacher is not None:
            inverse["teacher"] = native_depth(teacher(image), ref.shape)[0]
            if not np.isfinite(inverse["teacher"]).all():
                raise ValueError(f"Invalid teacher prediction for {paths[0]}")
        valid = np.isfinite(ref) & (ref > 0)
        for band, (low, high) in BANDS.items():
            mask = valid & (ref >= low) & (ref <= high)
            if mask.sum() < 10:
                continue
            aligned = {name: fit_from_inverse(pred, ref, mask) for name, pred in inverse.items()}
            for method, preds in (("raw", raw), ("affine_inverse", aligned)):
                for name, pred in preds.items():
                    scores = depth_metrics(pred, ref, mask)
                    rows.append(dict(scene=scene, frame=str(paths[0]), ref=str(paths[1]), model=name,
                                     native_h=ref.shape[0], native_w=ref.shape[1],
                                     student_h=student_h, student_w=student_w, band=band,
                                     alignment=method, coverage=mask.mean(),
                                     ref_median_m=np.median(ref[mask]),
                                     pred_median_m=np.median(pred[mask]), **scores))
            if band == "all_valid" and seen[scene] < examples_per_scene and len(panels) < 4:
                shown = [("Reference", ref)]
                for name in students:
                    shown.extend([(f"{name} raw", raw[name]), (f"{name} aligned", aligned[name])])
                if teacher is not None:
                    shown.append(("Teacher aligned", aligned["teacher"]))
                panels.append((scene.rsplit("/", 1)[-1] if args.scene_path_parts else "FLSea RGB", rgb, shown))
                seen[scene] += 1
        print(f"{i + 1}/{len(pairs)} {paths[0]}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    per_frame = pd.DataFrame(rows)
    per_frame.to_csv(args.out / "per_frame.csv", index=False)
    groups = per_frame.groupby(["scene", "band", "alignment", "model"])
    means = groups[[*DEPTH_METRICS, "coverage", "ref_median_m", "pred_median_m"]].mean()
    means["n_frames"] = groups.size()
    means.to_csv(args.out / "summary.csv")
    config = dict(root=str(args.root), manifest=str(args.manifest),
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  student_short=args.student_short, device=args.device, scene_path_parts=args.scene_path_parts,
                  teacher="depth-anything/Depth-Anything-V2-Small-hf" if args.teacher else None,
                  students={name: {"path": str(ckpt), "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}
                            for name, ckpt in checkpoints.items()})
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    make_panel(panels, args.out)
    print(means[["absrel", "rmse", "d1", "coverage", "n_frames"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--student", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--student-short", type=int, default=336)
    parser.add_argument("--scene-path-parts", type=int, default=0,
                        help="Group by this many leading path components of each pair")
    args = parser.parse_args()
    if args.student_short < 16:
        parser.error("--student-short must be at least 16")
    if args.scene_path_parts < 0:
        parser.error("--scene-path-parts must be nonnegative")
    evaluate(args)


if __name__ == "__main__":
    main()
