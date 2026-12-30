"""Build the browser demo's sample frames and the README/demo videos.

Two steps:

  extract  Read held-out frames from depth caches (scripts/build_depth_cache.py
           output) into one small .npz bundle. Run this where the caches live.
  build    From that bundle and two exported ONNX students, write
           site/samples/ (JPEG + uint16 depth) and the sweep videos/GIFs.

    PYTHONPATH=src .venv/bin/python scripts/build_demo_assets.py extract \
        --cache-root ../data/cache/depth --out demo_bundle.npz
    PYTHONPATH=src .venv/bin/python scripts/build_demo_assets.py build demo_bundle.npz
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from murkjepa.depth.dataset import murk_view

VISITS = ["qdch0ftq_20100428_020202", "qdch0ftq_20110415_020103",
          "qdch0ftq_20120430_002423", "qdch0ftq_20130406_023610"]
FEATURED = "PR_20100428_042330_933_LC16"


def extract(args):
    images, stereo, fused, labels, visits = [], [], [], [], []
    clip = None
    for visit in VISITS:
        d = args.cache_root / f"{visit}_s336"
        frames = pd.read_csv(d / "frames.csv")
        im = np.load(d / "images.npy", mmap_mode="r")
        st = np.load(d / "stereo.npy", mmap_mode="r")
        fu = np.load(d / "fused.npy", mmap_mode="r")
        good = frames[frames.valid_frac > 0.6].index.to_numpy()
        ids = list(good[np.linspace(0, len(good) - 1, args.per_visit, dtype=int)])
        hit = frames.index[frames.image_label == FEATURED]
        if len(hit):
            ids = [int(hit[0]), *ids]
            span = range(int(hit[0]) - 30, int(hit[0]) + 60)
            clip = dict(clip_images=np.stack([im[i] for i in span]),
                        clip_fused=np.stack([fu[i] for i in span]))
        for i in ids:
            images.append(im[i]); stereo.append(st[i]); fused.append(fu[i])
            labels.append(frames.image_label[i]); visits.append(visit)
        intrinsics = json.loads((d / "intrinsics.json").read_text())
    np.savez_compressed(args.out, images=np.stack(images), stereo=np.stack(stereo),
                        fused=np.stack(fused), labels=np.array(labels),
                        visits=np.array(visits), intrinsics=json.dumps(intrinsics), **clip)


class Students:
    def __init__(self, model_dir):
        import onnxruntime as ort
        self.sessions = {name: ort.InferenceSession(str(model_dir / f"{name}.onnx"),
                                                    providers=["CPUExecutionProvider"])
                         for name in ("murk-trained", "no-murk")}

    def __call__(self, name, rgb):
        return self.sessions[name].run(None, {"rgb": rgb[None].numpy()})[0][0, 0]


def absrel(pred, ref):
    valid = np.isfinite(ref) & (ref > 0)
    return float(np.mean(np.abs(pred[valid] - ref[valid]) / ref[valid]))


def colorize(depth, lo, hi):
    scaled = np.clip((depth - lo) / (hi - lo), 0, 1)
    out = cv2.applyColorMap((255 * (1 - scaled)).astype(np.uint8), cv2.COLORMAP_TURBO)
    invalid = ~(np.isfinite(depth) & (depth > 0))
    out[invalid] = 20
    return out


def tile(bgr, title, subtitle=""):
    pad = cv2.copyMakeBorder(bgr, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(41, 32, 20))
    cv2.putText(pad, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(pad, subtitle, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 220, 235), 1, cv2.LINE_AA)
    return pad


def to_bgr(chw):
    return cv2.cvtColor((chw.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def encode(frame_dir, fps, mp4, gif, gif_width):
    mp4.parent.mkdir(parents=True, exist_ok=True)
    gif.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frame_dir / "%05d.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(mp4)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
                    "-vf", f"scale={gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                           "[b][p]paletteuse=dither=bayer:bayer_scale=4", "-loop", "0", str(gif)], check=True)


def sweep_video(bundle, students, args):
    """Featured frame, severity 0 -> 8 -> 0, both students and the stereo reference."""
    i = 0
    clean = torch.from_numpy(bundle["images"][i]).float() / 255
    dense = torch.from_numpy(bundle["fused"][i].astype(np.float32))
    ref = bundle["stereo"][i].astype(np.float32)
    lo, hi = np.percentile(ref[ref > 0], [2, 98])
    order = list(range(9)) + list(range(7, 0, -1))
    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for severity in order:
            murky = murk_view(clean, dense, severity, seed=1000 + severity)
            preds = {k: students(k, murky) for k in ("murk-trained", "no-murk")}
            row = np.hstack([
                tile(to_bgr(murky), f"Input, murk severity {severity}"),
                tile(colorize(preds["murk-trained"], lo, hi), "Trained with murk",
                     f"AbsRel {absrel(preds['murk-trained'], ref):.3f}"),
                tile(colorize(preds["no-murk"], lo, hi), "Trained without murk",
                     f"AbsRel {absrel(preds['no-murk'], ref):.3f}"),
                tile(colorize(ref, lo, hi), "Stereo reference", f"red {lo:.1f} m to blue {hi:.1f} m")])
            for _ in range(args.hold):
                cv2.imwrite(f"{tmp}/{n:05d}.png", row); n += 1
        encode(Path(tmp), 10, args.site / "media/murk_sweep.mp4", args.docs / "murk_sweep.gif", 960)


def clip_video(bundle, students, args):
    """90 consecutive survey frames with severity ramping from clean to extreme."""
    images, fused = bundle["clip_images"], bundle["clip_fused"].astype(np.float32)
    lo, hi = np.percentile(fused[fused > 0], [2, 98])
    count = len(images)
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(count):
            severity = min(8, int(9 * k / count))
            clean = torch.from_numpy(images[k]).float() / 255
            murky = murk_view(clean, torch.from_numpy(fused[k]), severity, seed=k)
            a = students("murk-trained", murky)
            b = students("no-murk", murky)
            row = np.hstack([
                tile(to_bgr(murky), f"Survey frame {k + 1}/{count}", f"murk severity {severity}"),
                tile(colorize(a, lo, hi), "Trained with murk", f"AbsRel {absrel(a, fused[k]):.3f}"),
                tile(colorize(b, lo, hi), "Trained without murk", f"AbsRel {absrel(b, fused[k]):.3f}"),
                tile(colorize(fused[k], lo, hi), "Reference (stereo + teacher)", f"red {lo:.1f} m to blue {hi:.1f} m")])
            cv2.imwrite(f"{tmp}/{k:05d}.png", row)
        encode(Path(tmp), 6, args.site / "media/survey_clip.mp4", args.docs / "survey_clip.gif", 880)


def severity_strip(bundle, args):
    """One frame rendered at every severity, the reference renderer's output."""
    clean = torch.from_numpy(bundle["images"][0]).float() / 255
    dense = torch.from_numpy(bundle["fused"][0].astype(np.float32))
    tiles = []
    for severity in range(9):
        murky = murk_view(clean, dense, severity, seed=2000 + severity)
        small = cv2.resize(to_bgr(murky), (224, 168), interpolation=cv2.INTER_AREA)
        tiles.append(tile(small, f"severity {severity}" + (" (clean)" if severity == 0 else "")))
    grid = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:] + [np.full_like(tiles[0], (41, 32, 20))])])
    args.docs.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.docs / "severity_strip.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def examples(bundle, students, args, severity=6):
    """A few held-out frames from different years at one severity."""
    rows = []
    for j in (0, 8, 14, 20):
        clean = torch.from_numpy(bundle["images"][j]).float() / 255
        dense = torch.from_numpy(bundle["fused"][j].astype(np.float32))
        ref = bundle["stereo"][j].astype(np.float32)
        lo, hi = np.percentile(ref[ref > 0], [2, 98])
        pad = max(0.25, 0.3 * (hi - lo))  # narrow scenes would otherwise saturate
        lo, hi = lo - pad, hi + pad
        murky = murk_view(clean, dense, severity, seed=3000 + j)
        a, b = students("murk-trained", murky), students("no-murk", murky)
        year = str(bundle["visits"][j]).split("_")[1][:4]
        row = np.hstack([
            tile(to_bgr(clean), f"Clean, {year} survey"),
            tile(to_bgr(murky), f"Input, severity {severity}"),
            tile(colorize(a, lo, hi), "Trained with murk", f"AbsRel {absrel(a, ref):.3f}"),
            tile(colorize(b, lo, hi), "Trained without murk", f"AbsRel {absrel(b, ref):.3f}"),
            tile(colorize(ref, lo, hi), "Stereo reference", f"red {lo:.1f} m to blue {hi:.1f} m")])
        rows.append(cv2.resize(row, (row.shape[1] // 2 * 1, row.shape[0] // 2 * 1), interpolation=cv2.INTER_AREA)
                    if args.half else row)
    cv2.imwrite(str(args.docs / "examples.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def samples(bundle, args):
    out = args.site / "samples"
    out.mkdir(parents=True, exist_ok=True)
    picks = [0] + [j for j in range(1, len(bundle["labels"])) if j % 2 == 1]
    manifest = []
    for j in picks:
        label = str(bundle["labels"][j])
        rgb = bundle["images"][j].transpose(1, 2, 0)
        cv2.imwrite(str(out / f"{label}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 94])
        for kind in ("fused", "stereo"):
            depth = np.nan_to_num(bundle[kind][j].astype(np.float32), nan=0., posinf=0., neginf=0.)
            mm = np.clip(np.round(depth * 1000), 0, 65535).astype("<u2")
            (out / f"{label}.{kind}.u16").write_bytes(mm.tobytes())
        manifest.append(dict(id=label, visit=str(bundle["visits"][j])))
    intrinsics = json.loads(str(bundle["intrinsics"]))
    (out / "manifest.json").write_text(json.dumps(dict(frames=manifest, intrinsics=intrinsics), indent=1))


def build(args):
    bundle = dict(np.load(args.bundle))
    students = Students(args.site / "models")
    samples(bundle, args)
    severity_strip(bundle, args)
    examples(bundle, students, args)
    sweep_video(bundle, students, args)
    clip_video(bundle, students, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--cache-root", type=Path, default=Path("../data/cache/depth"))
    e.add_argument("--per-visit", type=int, default=6)
    e.add_argument("--out", type=Path, default=Path("demo_bundle.npz"))
    b = sub.add_parser("build")
    b.add_argument("bundle", type=Path)
    b.add_argument("--site", type=Path, default=Path("site"))
    b.add_argument("--docs", type=Path, default=Path("docs/media"))
    b.add_argument("--half", action="store_true", help="halve the examples image")
    b.add_argument("--hold", type=int, default=8, help="video frames per severity in the sweep")
    args = parser.parse_args()
    extract(args) if args.cmd == "extract" else build(args)


if __name__ == "__main__":
    main()
