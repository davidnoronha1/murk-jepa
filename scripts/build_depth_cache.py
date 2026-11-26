"""Build the metric stereo reference cache for selected SEALOC visits."""

import argparse
import ast
import time
from pathlib import Path

import pandas as pd

from murkjepa.depth.cache import DEFAULT_CACHE_ROOT, build_visit_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../data/raw/sealoc"))
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--sites", nargs="+")
    select.add_argument("--visits", nargs="+")
    parser.add_argument("--size", type=int, default=336)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    args = parser.parse_args()
    visits = args.visits
    if args.sites:
        groups = pd.read_csv(args.data_root / "meta/camera_groups.csv")
        sites = groups.meta.map(lambda v: ast.literal_eval(v)["reference_site"])
        missing = set(args.sites) - set(sites)
        if missing:
            parser.error(f"Unknown sites: {sorted(missing)}")
        visits = groups.loc[sites.isin(args.sites), "camera_group_label"]
    for visit in visits:
        start = time.monotonic()
        dest = build_visit_cache(args.data_root, visit, args.size, args.cache_root,
                                 args.workers, args.stride)
        frames = pd.read_csv(dest / "frames.csv")
        valid = frames[(frames.altitude > 0) & (frames.valid_frac > 0)]
        ratio = (valid.stereo_median / valid.altitude).median()
        print(f"{visit} N={len(frames)} mean valid_frac={frames.valid_frac.mean():.4f} "
              f"median(stereo_median/altitude)={ratio:.4f} wall={time.monotonic()-start:.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
