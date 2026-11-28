"""Download evenly spaced original RGB and depth pairs from FLSea-VI v5."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

API = "https://api.kaggle.com/v1/datasets.DatasetApiService"
DATASET = {"ownerSlug": "viseaonlab", "datasetSlug": "flsea-vi", "datasetVersionNumber": 5}
SEQUENCES = {"canyons/u_canyon": 2895, "red_sea/sub_pier": 1091}
DEVELOPMENT_SEQUENCES = {"canyons/flatiron", "canyons/horse_canyon", "canyons/tiny_canyon",
                         "red_sea/coral_table_loop", "red_sea/northeast_path", "red_sea/landward_path"}
TIFF_HEADERS = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def fetch(method, **params):
    request = Request(
        f"{API}/{method}",
        data=json.dumps(DATASET | params).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "kagglehub/1.0.3"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def list_frames(folder, pattern):
    frames = {}
    token = ""
    while True:
        params = {"path": folder, "pageSize": 200}
        if token:
            params["pageToken"] = token
        page = json.loads(fetch("ListTreeDatasetFiles", **params))
        for item in page.get("files", []):
            match = re.fullmatch(pattern, item["name"])
            if match:
                if item["relativeUrl"] != f"{folder}/{item['name']}" or match[1] in frames:
                    raise ValueError(f"Unexpected or duplicate file in {folder}")
                frames[match[1]] = item
        token = page.get("nextPageToken")
        if not token:
            return frames


def save_frame(root, item):
    relative = item["relativeUrl"]
    target = root / relative
    data = target.read_bytes() if target.exists() else b""
    if len(data) != item["totalBytes"] or not data.startswith(TIFF_HEADERS):
        data = fetch("DownloadDataset", fileName=relative)
        if len(data) != item["totalBytes"] or not data.startswith(TIFF_HEADERS):
            raise ValueError(f"Download size or TIFF header mismatch for {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        partial.write_bytes(data)
        partial.replace(target)
    return {"path": relative, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-sequence", type=int, default=32)
    parser.add_argument("--sequence", action="append", choices=sorted(SEQUENCES.keys() | DEVELOPMENT_SEQUENCES),
                        help="Select one sequence, repeat for more. Defaults to U Canyon and Sub Pier.")
    args = parser.parse_args()
    if args.per_sequence < 1:
        parser.error("--per-sequence must be positive")
    sequences = args.sequence or list(SEQUENCES)
    if len(set(sequences)) != len(sequences):
        parser.error("Each --sequence must be distinct")

    with ThreadPoolExecutor(max_workers=8) as pool:
        listings = {
            sequence: (
                pool.submit(list_frames, f"{sequence}/imgs", r"(\d+)\.tiff"),
                pool.submit(list_frames, f"{sequence}/depth", r"(\d+)_SeaErra_abs_depth\.tif"),
            )
            for sequence in sequences
        }
        pairs = []
        sequence_counts = {}
        for sequence, (rgb_job, depth_job) in listings.items():
            rgb, depth = rgb_job.result(), depth_job.result()
            matched = rgb.keys() & depth.keys()
            if sequence in SEQUENCES and not len(matched) == len(rgb) == len(depth) == SEQUENCES[sequence]:
                raise ValueError(f"Incomplete RGB/depth timestamp match in {sequence}: "
                                 f"{len(rgb)} RGB and {len(depth)} depth frames")
            if len(matched) < args.per_sequence:
                raise ValueError(f"{sequence} contains only {len(matched)} matching pairs")
            sequence_counts[sequence] = {"rgb": len(rgb), "depth": len(depth), "matched": len(matched)}
            timestamps = sorted(matched, key=int)
            for i in range(args.per_sequence):
                index = (2 * i + 1) * len(timestamps) // (2 * args.per_sequence)
                timestamp = timestamps[index]
                pairs.append((sequence, timestamp, index, rgb[timestamp], depth[timestamp]))
            print(f"{sequence}: selected {args.per_sequence} of {len(timestamps)} pairs "
                  f"({len(rgb)} RGB, {len(depth)} depth)", flush=True)

        files = [item for _, _, _, rgb, depth in pairs for item in (rgb, depth)]
        receipts = list(pool.map(lambda item: save_frame(args.out, item), files))

    records = [
        {"sequence": sequence, "timestamp": timestamp, "frame_index": index,
         "rgb": receipts[2 * i], "depth": receipts[2 * i + 1]}
        for i, (sequence, timestamp, index, _, _) in enumerate(pairs)
    ]
    (args.out / "pairs.txt").write_text(
        "".join(f"{row['rgb']['path']} {row['depth']['path']}\n" for row in records)
    )
    metadata = {"dataset": DATASET, "sequence_counts": sequence_counts, "frames": records}
    (args.out / "subset.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Downloaded and verified {len(records)} RGB/depth pairs into {args.out}")


if __name__ == "__main__":
    main()
