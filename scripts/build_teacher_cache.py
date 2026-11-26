"""Add metric-aligned Depth Anything targets to visit caches."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from murkjepa.depth.teacher import DepthAnythingTeacher, align_inverse_depth, to_metric


def build_visit(directory, teacher, batch, min_valid):
    start = perf_counter()
    images = np.load(directory / "images.npy", mmap_mode="r")
    stereo = np.load(directory / "stereo.npy", mmap_mode="r")
    n, h, w = stereo.shape
    if images.shape != (n, 3, h, w):
        raise ValueError(f"{directory}: incompatible image and stereo shapes")
    with TemporaryDirectory(dir=directory, prefix=".teacher-") as tmp:
        def output(name, dtype, shape):
            return np.lib.format.open_memmap(Path(tmp) / name, "w+", dtype, shape)

        disparity = output("teacher_disp.npy", np.float16, stereo.shape)
        fits = output("teacher_align.npy", np.float32, (n, 2))
        fits[:] = np.nan
        errors = []
        for i in range(0, n, batch):
            sl = slice(i, min(n, i + batch))
            image = torch.tensor(images[sl], device=teacher.device, dtype=torch.float32)
            raw = teacher(image.div_(255)).half()
            stored = raw.cpu().numpy()
            if not np.isfinite(stored).all():
                raise ValueError(f"{directory}: nonfinite teacher disparity in batch starting at {i}")
            disparity[sl] = stored
            for j in range(i, sl.stop):
                ref = stereo[j].astype(np.float32)
                valid = ref > 0
                if valid.mean() < min_valid:
                    continue
                # Fit the stored (quantized) disparity so the cache reproduces the target.
                disp = raw[j - i]
                s, t = align_inverse_depth(disp, ref, valid)
                fit = torch.stack((s, t)).cpu().numpy()
                if np.isfinite(fit).all():
                    fits[j] = fit
                    depth = to_metric(disp, s, t).cpu().numpy()
                    errors.append(np.mean(np.abs(depth[valid] - ref[valid]) / ref[valid]))

        aligned = np.isfinite(fits).all(axis=1)
        if not aligned.any():
            raise ValueError(f"{directory}: no frame has enough valid stereo for metric alignment")
        fits[~aligned] = np.median(fits[aligned], axis=0)
        metric = output("teacher_depth.npy", np.float16, stereo.shape)
        fused = output("fused.npy", np.float16, stereo.shape)
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            metric[sl] = to_metric(disparity[sl], fits[sl, 0], fits[sl, 1])
            fused[sl] = np.where(stereo[sl] > 0, stereo[sl], metric[sl]).clip(0.3, 10)
        for array in (disparity, fits, metric, fused):
            array.flush()
            path = Path(array.filename)
            os.replace(path, directory / path.name)
    print(f"{directory}: N={n} time={perf_counter() - start:.1f}s "
          f"median AbsRel={np.median(errors):.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input-short", type=int, default=518)
    parser.add_argument("--min-valid", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or not 0 <= args.min_valid <= 1:
        parser.error("batch must be positive and min-valid must be in [0,1]")
    teacher = None
    for directory in args.cache_dirs:
        if not args.overwrite and all((directory / name).exists()
                                      for name in ("teacher_depth.npy", "fused.npy")):
            print(f"{directory}: skipping completed cache", flush=True)
            continue
        if teacher is None:
            teacher = DepthAnythingTeacher(input_short=args.input_short, device=args.device)
        build_visit(directory, teacher, args.batch, args.min_valid)


if __name__ == "__main__":
    main()
