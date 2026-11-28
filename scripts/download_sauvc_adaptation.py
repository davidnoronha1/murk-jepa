"""Fetch separate SAUVC training and validation layouts and test camera metadata."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

URL = "https://huggingface.co/datasets/jack-www/sauvc-v1/resolve/main/"


def select(annotations):
    objects = defaultdict(list)
    for target in annotations["annotations"]:
        if target["category_id"] in (1, 4):
            objects[target["image_id"]].append(target)
    layouts = defaultdict(lambda: defaultdict(dict))
    for image in annotations["images"]:
        if image["split"] in ("train", "val") and image["width"] == 1920:
            layouts[image["layout_id"]][image["geometry_id"]][image["variant_id"]] = image
    result = []
    for j, (_, geometries) in enumerate(sorted(layouts.items())):
        categories = {1: [], 4: []}
        for key, variants in geometries.items():
            for target in objects[variants["light_0_haze_0"]["id"]]:
                categories[target["category_id"]].append((target["distance_m"], key))
        chosen = list(dict.fromkeys(key for entries in categories.values() if entries
                                    for _, key in (min(entries), max(entries))))
        for i, key in enumerate(chosen or [next(iter(geometries))]):
            variants = geometries[key]
            frame = variants[sorted(variants)[(2*j + i) % len(variants)]]
            result.append(dict(image=frame["file_name"], depth=frame["depth_file"],
                               layout=frame["layout_id"], variant=frame["variant_id"],
                               split=frame["split"], targets=objects[frame["id"]]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    manifest = json.loads((root / "sauvc_manifest.json").read_text())["files"]
    payload = (root / "sauvc_annotations.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["annotations.json"]["sha256"]:
        raise ValueError("SAUVC annotation checksum mismatch")
    rows = select(json.loads(payload))
    test = json.loads((root / "sauvc_pairs.json").read_text())
    paths = {row[key] for row in rows for key in ("image", "depth")}
    paths.update("metadata/" + Path(row["image"]).with_suffix(".json").name for row in test)

    def fetch(name):
        parts = Path(name).parts
        if len(parts) != 2 or parts[0] not in {"images", "depth", "metadata"} or not parts[1].startswith("layout_"):
            raise ValueError(f"Invalid asset path {name}")
        dest = root / name
        expected = manifest[name]["sha256"]
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            return
        dest.parent.mkdir(exist_ok=True, parents=True)
        partial = dest.with_suffix(".partial")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "85",
                        "-o", str(partial), URL + name], check=True)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Asset checksum mismatch for {name}")
        partial.replace(dest)

    print(f"Fetching {len(paths)} assets for {len(rows)} development frames and test camera metadata", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch, sorted(paths)))
    (root / "sauvc_adaptation.json").write_text(json.dumps(rows))
    print("All downloaded assets verified", flush=True)


if __name__ == "__main__":
    main()
