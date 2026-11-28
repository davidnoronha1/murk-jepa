"""Evaluate frozen depth checkpoints on SAUVC and inspect real competition footage."""

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from depth_eval import native_depth
from depth_eval_flsea import resize_flsea_input
from murkjepa.train.depth_train import load_depth_student


def decode_mask(encoded, shape):
    counts = np.asarray(encoded["counts"])
    if tuple(encoded["size"]) != shape or (counts < 0).any() or counts.sum() != np.prod(shape):
        raise ValueError("Invalid uncompressed COCO mask")
    return np.repeat(np.arange(len(counts)) % 2 != 0, counts).reshape(shape, order="F")


def gate_masks(targets, shape):
    masks = {1: np.zeros(shape, dtype=bool), 4: np.zeros(shape, dtype=bool)}
    for target in targets:
        masks[target["category_id"]] |= decode_mask(target["segmentation"], shape)
    return {"gate": masks[1], "flare": masks[4]}


@torch.inference_mode()
def predict(rgb, models, device, short=336):
    image = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device, torch.float32) / 255
    resized = resize_flsea_input(image, short)
    return {
        name: native_depth(model.predict_depth(resized), rgb.shape[:2])[0]
        for name, model in models.items()
    }


def make_panel(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), len(rows[0]), squeeze=False,
                             figsize=(3.2 * len(rows[0]), 2.2 * len(rows)), layout="constrained")
    depth_axes = []
    for plots, row in zip(axes, rows):
        for ax, (title, values) in zip(plots, row):
            if values.ndim == 2:
                shown = ax.imshow(values, cmap="viridis", vmin=.3, vmax=8)
                depth_axes.append(ax)
            else:
                ax.imshow(values)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.colorbar(shown, ax=depth_axes, label="Axial depth (m)", extend="both")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sauvc(root, models, device, out):
    samples = json.loads((root / "sauvc_pairs.json").read_text())
    rows, panels = [], []
    for index, sample in enumerate(samples):
        rgb = cv2.cvtColor(cv2.imread(str(root / sample["image"])), cv2.COLOR_BGR2RGB)
        with np.load(root / sample["depth"], allow_pickle=False) as archive:
            reference = archive["axial_depth_m"]
        if reference.shape != rgb.shape[:2]:
            raise ValueError("SAUVC image and reference grids differ")
        valid = np.isfinite(reference) & (reference >= .1) & (reference <= 12)
        predictions = predict(rgb, models, device)
        predictions["constant_2m"] = np.full_like(reference, 2)
        masks = {"all": valid, **gate_masks(sample["targets"], reference.shape)}
        for region, mask in masks.items():
            supported = valid & mask
            target = reference[supported]
            if target.size < 10:
                continue
            for model, pred in predictions.items():
                values = pred[supported]
                if not (np.isfinite(values).all() and (values > 0).all()):
                    raise ValueError(f"Invalid {model} prediction for {sample['image']}")
                ratios = np.maximum(values / target, target / values)
                rows.append(dict(image=sample["image"], layout=sample["layout"], geometry=sample["geometry"],
                                 variant=sample["variant"], region=region, model=model, pixels=target.size,
                                 absrel=np.mean(np.abs(values - target) / target),
                                 delta1=np.mean(ratios < 1.25)))
        if index in (0, 1, len(samples) - 2, len(samples) - 1):
            layer = np.where(valid, reference, np.nan)
            panels.append([(sample["variant"], rgb), ("Reference", layer)] +
                          [(name, predictions[name]) for name in models])
        print(f"SAUVC {index + 1}/{len(samples)}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "sauvc_per_frame.csv", index=False)
    means = scores.groupby(["variant", "region", "model"]).agg(
        absrel=("absrel", "mean"), delta1=("delta1", "mean"), frames=("absrel", "size")
    )
    means.to_csv(out / "sauvc_summary.csv")
    make_panel(panels, out / "sauvc_panel.png")
    print(means.round(4).to_string())


def narwhal(root, models, device, out, short=336):
    bag = root / "narwhal_11_19_45.db3"
    with sqlite3.connect(f"file:{bag}?mode=ro", uri=True) as db:
        image_topic, = db.execute(
            "SELECT id FROM topics WHERE name = '/narwhal_cam/image_raw'").fetchone()
        start, end = db.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM messages WHERE topic_id = "
            "(SELECT id FROM topics WHERE name = '/gate/distance')").fetchone()
        panels, rows = [], []
        for i in range(6):
            picked = start + (end - start) * (2 * i + 1) // 12
            timestamp, data = db.execute(
                "SELECT timestamp, data FROM messages WHERE topic_id = ? AND timestamp >= ? "
                "ORDER BY timestamp LIMIT 1", (image_topic, picked)).fetchone()
            # CompressedImage serializes a complete JPEG inside the CDR payload.
            soi, eoi = data.find(b"\xff\xd8"), data.rfind(b"\xff\xd9")
            if soi < 0 or eoi <= soi:
                raise ValueError("Narwhal camera frame does not contain a JPEG")
            rgb = cv2.imdecode(np.frombuffer(data[soi:eoi + 2], np.uint8), cv2.IMREAD_COLOR_RGB)
            if rgb is None:
                raise ValueError("Could not decode Narwhal camera frame")
            predictions = predict(rgb, models, device, short)
            dt = (timestamp - start) / 1e9
            rows.append(dict(timestamp_ns=timestamp, seconds_since_first_gate_estimate=dt))
            panels.append([(f"Narwhal gate window +{dt:.1f}s", rgb),
                           *((name, results) for name, results in predictions.items())])
    pd.DataFrame(rows).to_csv(out / "narwhal_frames.csv", index=False)
    make_panel(panels, out / "narwhal_panel.png")


def previews(root, models, device, out):
    """Use author previews when the downloadable dataset archives are unavailable."""
    clip = cv2.VideoCapture(str(root / "dfki_docking_rov.mp4"))
    docking = []
    try:
        for i in (295, 755, 985, 1330):
            clip.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = clip.read()
            if not ok:
                raise ValueError(f"Could not decode DFKI frame {i}")
            docking.append((f"DFKI ROV preview, frame {i}", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        clip.release()
    with Image.open(root / "MIMIR-sandpipe.gif") as gif:
        pipeline = []
        for i in (20, 100, 160, 230):
            gif.seek(i)
            pipeline.append((f"SandPipe preview, frame {i}", np.array(gif.convert("RGB"))))
    for name, samples in (("dfki_docking", docking), ("sandpipe", pipeline)):
        panels = [[(label, rgb), *predict(rgb, models, device).items()] for label, rgb in samples]
        make_panel(panels, out / f"{name}_panel.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--front", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = {key: load_depth_student(path, args.device)
              for key, path in (("Original", args.base), ("Front-facing", args.front))}
    sauvc(args.root, models, args.device, args.out)
    narwhal(args.root, models, args.device, args.out)
    previews(args.root, models, args.device, args.out)


if __name__ == "__main__":
    main()
