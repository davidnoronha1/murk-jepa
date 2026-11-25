"""Measure full-resolution RGB images on a 0–1 scale under each degradation severity."""

import argparse
import csv
import glob
from pathlib import Path

import cv2
import numpy as np
import torch

from murkjepa.degrade import degrade, params_for_severity


METRICS = ("rms_contrast", "colourfulness", "mean_r", "mean_g", "mean_b", "laplacian_variance")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def statistics(rgb: np.ndarray) -> tuple:
    """Use BT.601 luma for contrast and sharpness, and Hasler–Süsstrunk RGB colourfulness."""
    r, g, b = rgb.transpose(2, 0, 1)
    rg, yb = r - g, (r + g) / 2 - b
    colour = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (luma.std(), colour, r.mean(), g.mean(), b.mean(), cv2.Laplacian(luma, cv2.CV_32F).var())


def preview_tile(rgb: np.ndarray, severity: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    scale = min(1, 256 / max(height, width))
    tile = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)
    tile = cv2.cvtColor((tile * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    tile = cv2.copyMakeBorder(tile, 20, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(tile, str(severity), (4, 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", help="image directory (recursive) or quoted glob")
    parser.add_argument("-n", "--samples", type=int, default=10, help="maximum images to sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=Path("murk_stats.csv"))
    parser.add_argument("--preview", type=Path, default=Path("murk_preview.jpg"))
    args = parser.parse_args()
    if args.samples < 1 or args.seed < 0:
        parser.error("samples must be positive and seed nonnegative")
    if args.preview.suffix.lower() not in {".jpg", ".jpeg"}:
        parser.error("preview requires a JPEG filename")

    root = Path(args.images)
    paths = root.rglob("*") if root.is_dir() else map(Path, glob.iglob(args.images, recursive=True))
    files = sorted({p for p in paths if p.suffix.lower() in EXTENSIONS and p.is_file()
                    and p.resolve() != args.preview.resolve()})
    if not files:
        parser.error("no matching images")
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(files), min(args.samples, len(files)), replace=False)
    labels = ["raw", *map(str, range(9))]
    sums = np.zeros((len(labels), len(METRICS)))
    tiles = []
    for i, index in enumerate(indices):
        bgr = cv2.imread(str(files[index]))
        if bgr is None:
            parser.error(f"could not read {files[index]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        sums[0] += statistics(rgb)
        seed = int(rng.integers(2**63 - 1))
        for severity in range(9):
            params = params_for_severity(severity, np.random.default_rng(seed))
            result = degrade(image, params, None, seed).permute(1, 2, 0).numpy()
            sums[severity + 1] += statistics(result)
            if i == 0:
                tiles.append(preview_tile(result, severity))

    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in (0, 3, 6)])
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.preview), grid):
        raise OSError(f"could not write {args.preview}")
    header = ("severity", "samples", *METRICS)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        print(*header, sep="\t")
        for label, means in zip(labels, sums / len(indices)):
            writer.writerow((label, len(indices), *means))
            print(label, len(indices), *(f"{value:.6f}" for value in means), sep="\t")


if __name__ == "__main__":
    main()
