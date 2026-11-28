"""Fetch a held-out set of paired SAUVC images and metric depth maps."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    raw_annotations = (root / "sauvc_annotations.json").read_bytes()
    manifest = json.loads((root / "sauvc_manifest.json").read_text())["files"]
    if hashlib.sha256(raw_annotations).hexdigest() != manifest["annotations.json"]["sha256"]:
        raise ValueError("SAUVC annotations do not match the release manifest")
    annotations = json.loads(raw_annotations)
    groups = defaultdict(dict)
    for image in annotations["images"]:
        if image["split"] == "test" and image["width"] == 1920:
            groups[image["geometry_id"]][image["variant_id"]] = image
    objects = defaultdict(list)
    for obj in annotations["annotations"]:
        if obj["category_id"] in (1, 4):
            objects[obj["image_id"]].append(obj)
    by_layout = defaultdict(list)
    for key, variants in groups.items():
        by_layout[variants["light_0_haze_0"]["layout_id"]].append(key)
    samples = []
    for layout, keys in sorted(by_layout.items()):
        chosen = set()
        for category in (1, 4):
            candidate = [(sum(a["area"] for a in objects[groups[key]["light_0_haze_0"]["id"]]
                              if a["category_id"] == category), key) for key in keys if key not in chosen]
            area, key = max(candidate, default=(0, ""))
            if area:
                chosen.add(key)
        for key in sorted(chosen):
            ref = groups[key]["light_0_haze_0"]["depth_file"]
            for variant in ("light_0_haze_0", "light_0_haze_2"):
                image = groups[key][variant]
                if manifest[image["depth_file"]]["sha256"] != manifest[ref]["sha256"]:
                    raise ValueError(f"The two renders do not share depth for {key}")
                samples.append(dict(image=image["file_name"], depth=ref, layout=layout, geometry=key,
                                    variant=variant, targets=objects[image["id"]]))
    files = sorted({row[k] for row in samples for k in ("image", "depth")})
    base = "https://huggingface.co/datasets/jack-www/sauvc-v1/resolve/main/"

    def fetch(name):
        parts = Path(name).parts
        if len(parts) != 2 or parts[0] not in ("images", "depth") or not parts[1].startswith("layout_"):
            raise ValueError(f"Unexpected SAUVC asset path {name}")
        p = root / name
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != manifest[name]["sha256"]:
            partial = p.with_suffix(".partial")
            subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "85", "-o", str(partial), base + name],
                           check=True)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != manifest[name]["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            partial.replace(p)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, files))
    (root / "sauvc_pairs.json").write_text(json.dumps(samples))
    print(len(samples), len(files), len(by_layout))


if __name__ == "__main__":
    main()
