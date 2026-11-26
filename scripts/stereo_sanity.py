"""Write frame statistics and a visual check of the stereo reference cache."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from murkjepa.depth.cache import DepthFrames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="A completed visit directory or a root containing multiple visits")
    parser.add_argument("--output-dir", "--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.cache_dir
    visits = [root] if (root / "done").is_file() else sorted(p.parent for p in root.glob("*/done"))
    cache = DepthFrames(visits)
    frames = cache.frames
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames.to_csv(args.output_dir / "stereo_sanity.csv", index=False)

    fig = plt.figure(figsize=(15, 10), layout="constrained")
    grid = fig.add_gridspec(3, 6)
    hist, scatter = fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])
    for visit, group in frames.groupby("visit", sort=False):
        hist.hist(group.valid_frac, bins=np.linspace(0, 1, 21), histtype="step", label=visit)
        valid = group[(group.altitude > 0) & (group.valid_frac > 0)]
        scatter.scatter(valid.altitude, valid.stereo_median, s=5, alpha=.5)
    hist.set(xlabel="Valid fraction", ylabel="Frames")
    hist.legend(fontsize=7, ncols=1 + len(visits)//6)
    scatter.axline((0, 0), slope=1, color="0.5", linestyle="--")
    scatter.set(xlabel="DVL altitude (m)", ylabel="Median stereo depth (m)", xlim=(0, None),
                ylim=(0, None))

    indices = np.linspace(0, len(cache)-1, min(6, len(cache)), dtype=int)
    depths = [np.ma.masked_equal(cache.stereo(i), 0) for i in indices]
    positive = np.concatenate([depth.compressed() for depth in depths])
    limits = np.percentile(positive, [2, 98]) if positive.size else (.3, 8.)
    norm = Normalize(*limits)
    cmap = plt.get_cmap("viridis").with_extremes(bad="black")
    depth_axes = []
    for j, (i, depth) in enumerate(zip(indices, depths)):
        row, col = 1 + j//3, 2*(j%3)
        rgb, z = fig.add_subplot(grid[row, col]), fig.add_subplot(grid[row, col+1])
        rgb.imshow(cache.image(i).transpose(1, 2, 0))
        rgb.set_title(frames.image_label.iloc[i], fontsize=7)
        im = z.imshow(depth, norm=norm, cmap=cmap, interpolation="nearest")
        z.set_title(f"{frames.valid_frac.iloc[i]:.0%} valid", fontsize=8)
        rgb.axis("off")
        z.axis("off")
        depth_axes.append(z)
    fig.colorbar(im, ax=depth_axes, label="Left-camera depth (m)", shrink=.8)
    fig.savefig(args.output_dir / "stereo_sanity.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
