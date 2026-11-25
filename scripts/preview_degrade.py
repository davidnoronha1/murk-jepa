"""Save one RGB image across underwater degradation severities in a labelled grid."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from murkjepa.degrade import degrade, params_for_severity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="destination PNG")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("output must have a .png extension")
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        parser.error(f"could not read {args.image}")
    rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    rng = np.random.default_rng(args.seed)
    tiles = []
    for severity in range(6):
        params = params_for_severity(severity, rng)
        result = degrade(rgb, params, None, args.seed)
        pixels = (result.permute(1, 2, 0) * 255).round().byte().numpy()
        tile = cv2.copyMakeBorder(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR),
                                  24, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, str(severity), (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), grid):
        raise OSError(f"could not write {args.output}")


if __name__ == "__main__":
    main()
