"""Compare frozen SAUVC checkpoints on individual gate and flare ranges."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from depth_eval_competition import decode_mask, gate_masks, make_panel, narwhal, predict
from murkjepa.train.depth_train import load_depth_student


def colored_uprights(rgb):
    """Find a red/green upright pair using color, shape and pair consistency."""
    original_width = rgb.shape[1]
    width = 960
    image = cv2.resize(rgb, (width, round(rgb.shape[0]*width/original_width)), interpolation=cv2.INTER_AREA)
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    red = (r > g + 7) & (r > b + 3)
    green = (g > r + 8) & (g > b + 7)
    candidates = []
    for colors in (red, green):
        connected = cv2.morphologyEx(colors.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (3, 37)))
        _, _, stats, _ = cv2.connectedComponentsWithStats(connected)
        candidates.append([(x + w / 2, y, h, area) for x, y, w, h, area in stats[1:]
                           if 20 <= h <= image.shape[0] * .8 and 1 <= w <= h / 3 and area >= 45])
    pairs = []
    for left in candidates[0]:
        for right in candidates[1]:
            lx, ly, lh, la = left
            rx, ry, rh, ra = right
            gap = rx - lx
            if not 20 < gap < 750 or abs(ly - ry) > .5 * max(lh, rh):
                continue
            if min(lh, rh) < .45 * max(lh, rh) or not .5 < gap / max(lh, rh) < 3:
                continue
            pairs.append((min(la, ra) / (1 + abs(ly - ry) / max(lh, rh)), left, right))
    if not pairs:
        return None
    _, left, right = max(pairs)
    ratio = original_width / width
    return [(x * ratio, y * ratio, height * ratio) for x, y, height, _ in (left, right)]


def gate_pose(posts, camera):
    """Fit a planar gate pose from the approximate RGB upright endpoints."""
    (lx, ly, lh), (rx, ry, rh) = posts
    pixels = np.array([[lx, ly], [rx, ry], [rx, ry + rh], [lx, ly + lh]], dtype=np.float64)
    half_width, half_height = .75, .52
    corners = np.array([[-half_width, -half_height, 0], [half_width, -half_height, 0],
                        [half_width, half_height, 0], [-half_width, half_height, 0]], dtype=np.float64)
    intrinsics = np.array([[camera["fx"], 0, camera["cx"]],
                           [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=np.float64)
    ok, rotation, translation = cv2.solvePnP(corners, pixels, intrinsics, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok or not (translation[2, 0] > 0):
        return None
    projected, _ = cv2.projectPoints(corners, rotation, translation, intrinsics, None)
    residual = np.linalg.norm(projected[:, 0] - pixels, axis=1).mean() / (rx - lx)
    if not np.isfinite(residual) or residual > .05:
        return None
    return rotation[:, 0].tolist(), translation[:, 0].tolist(), float(residual)


def evaluate(args):
    cv2.setNumThreads(1)
    models = {name: load_depth_student(path, args.device)
              for name, path in (value.split("=", 1) for value in args.student)}
    pairs = json.loads((args.root / "sauvc_pairs.json").read_text())
    objects, frames, geometry = [], [], []
    panels = []
    for index, sample in enumerate(pairs):
        rgb = cv2.imread(str(args.root / sample["image"]), cv2.IMREAD_COLOR_RGB)
        with np.load(args.root / sample["depth"], allow_pickle=False) as data:
            reference = data["axial_depth_m"]
        valid = np.isfinite(reference) & (reference >= .1) & (reference <= 12)
        predictions = predict(rgb, models, args.device, args.short)
        predictions["fixed_2m"] = np.full_like(reference, 2)
        meta = args.root / "metadata" / Path(sample["image"]).with_suffix(".json").name
        record = json.loads(meta.read_text())
        camera = record["camera"]
        posts = colored_uprights(rgb)
        coords = [post[0] for post in posts] if posts is not None else None
        estimated = camera["fx"] * 1.5 / (coords[1] - coords[0]) if coords is not None else None
        pose = gate_pose(posts, camera) if posts is not None else None
        fields = {k: sample[k] for k in ("image", "layout", "geometry", "variant")}
        gate_boxes = [t["bbox"] for t in sample["targets"] if t["category_id"] == 1]
        box = gate_boxes[0] if len(gate_boxes) == 1 else None
        matched = (box is not None and posts is not None
                   and max(abs(coords[0] - box[0]), abs(coords[1] - box[0] - box[2])) <= .2 * box[2])
        normal_error = None
        if pose and matched:
            gate_normal_world = np.array(next(i for i in record["world_instances"] if i["category"] == "gate")
                                         ["world_pose"]["matrix_row_major"])[0, :3]
            world_axes_from_link = np.array(camera["world_from_camera_link"])[:3, :3]
            forward, left, up = world_axes_from_link @ gate_normal_world
            normal_optical = np.array([-left, -up, forward])
            predicted_normal = cv2.Rodrigues(np.array(pose[0]))[0][:, 2]
            normal_error = np.degrees(np.arccos(np.clip(abs(normal_optical @ predicted_normal), 0, 1)))
        geometry.append(dict(**fields, gate_visible=bool(gate_boxes), gate_detected=posts is not None,
                             posts_matched=matched, estimated_m=estimated,
                             rotation_vector=pose[0] if pose else None,
                             translation_m=pose[1] if pose else None,
                             normalized_reprojection_error=pose[2] if pose else None,
                             plane_normal_error_deg=normal_error))
        for region, mask in ({"all": valid} | gate_masks(sample["targets"], reference.shape)).items():
            supported = valid & mask
            if supported.sum() < 10:
                continue
            for model, pred in predictions.items():
                z = reference[supported]
                frames.append(dict(**fields, model=model, region=region,
                                   absrel=np.mean(np.abs(pred[supported] - z) / z)))
        for target in sample["targets"]:
            mask = valid & decode_mask(target["segmentation"], reference.shape)
            if mask.sum() < 10:
                continue
            category = "gate" if target["category_id"] == 1 else "flare"
            z = np.median(reference[mask])
            estimates = {name: np.median(values[mask]) for name, values in predictions.items()}
            if category == "gate" and matched:
                estimates["color_plus_geometry"] = estimated
                if pose:
                    estimates["color_plus_pnp"] = pose[1][2]
            for name, value in estimates.items():
                error = abs(value - z)
                objects.append(dict(**fields, category=category, instance_id=target["instance_id"],
                                    model=name, reference_m=z, estimated_m=value, error_m=error,
                                    large_miss=error >= .5, absrel=error / z))
        if index in (0, 1, len(pairs) - 2, len(pairs) - 1):
            panels.append([(sample["variant"], rgb), ("Reference", np.where(valid, reference, np.nan)),
                           *((name, pred) for name, pred in predictions.items() if name != "fixed_2m")])
    args.out.mkdir(exist_ok=True, parents=True)
    scores = pd.DataFrame(objects)
    scores["distance_bin"] = pd.cut(scores.reference_m, [0, 1, 2, 4, 8, 12], include_lowest=True)
    scores.to_csv(args.out / "objects.csv", index=False)
    frame_rows = pd.DataFrame(frames)
    frame_rows.to_csv(args.out / "frames.csv", index=False)
    pd.DataFrame(geometry).to_csv(args.out / "geometry_detection.csv", index=False)
    overview = scores.groupby(["variant", "category", "model"]).agg(
        mae_m=("error_m", "mean"), median_error_m=("error_m", "median"), miss_rate=("large_miss", "mean"),
        absrel=("absrel", "mean"), objects=("error_m", "size"))
    overview.to_csv(args.out / "object_summary.csv")
    scores.groupby(["distance_bin", "category", "model"], observed=True).agg(
        median_error_m=("error_m", "median"), miss_rate=("large_miss", "mean"), objects=("error_m", "size")
    ).to_csv(args.out / "distance_summary.csv")
    frame_rows.groupby(["variant", "region", "model"]).absrel.agg(["mean", "size"]).to_csv(
        args.out / "frame_summary.csv"
    )
    make_panel(panels, args.out / "panel.png")
    narwhal(args.root, models, args.device, args.out, args.short)
    print(overview.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--student", action="append", metavar="NAME=CHECKPOINT", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--short", type=int, default=448)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
