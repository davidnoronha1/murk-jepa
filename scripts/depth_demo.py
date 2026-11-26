"""Render monocular and stereo depth for one cached left-camera frame."""

import argparse
import base64
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from murkjepa.depth.cache import DepthFrames
from murkjepa.depth.metrics import depth_metrics
from murkjepa.depth.pointcloud import backproject, write_ply
from murkjepa.depth.teacher import DepthAnythingTeacher

if __package__:
    from .depth_eval import frame_view, native_depth, oracle_depth, resize_rgb
else:
    from depth_eval import frame_view, native_depth, oracle_depth, resize_rgb


def sample(points, colors, limit):
    if len(points) <= limit:
        return points, colors
    ids = np.random.default_rng(0).choice(len(points), limit, replace=False)
    return points[ids], colors[ids]


def write_html(path, student, stereo):
    """Embed two (points, colors) pairs. Only the pinned viewer library uses the network."""
    payload = {}
    for name, cloud in (("Student", student), ("Stereo", stereo)):
        points, colors = sample(*cloud, 150_000)
        payload[name] = [base64.b64encode(np.asarray(a, dtype=d).tobytes()).decode("ascii")
                         for a, d in [(points, "<f4"), (colors, "u1")]]
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Murk-Depth · point clouds</title>
<style>body{margin:0;background:#142029;color:white;font:16px system-ui}canvas{display:block}
header{position:absolute;padding:1em;background:#142029dd}select{font:inherit}</style>
<header><label>Point cloud <select id="choice"><option>Student</option><option>Stereo</option></select></label>
<br><small>Drag to orbit · scroll to zoom · right-drag to pan</small></header>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
"three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const base64 = CLOUD_DATA;
const decode = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x142029);
const renderer = new THREE.WebGLRenderer({antialias:true});
document.body.append(renderer.domElement);
const camera = new THREE.PerspectiveCamera(45, 1, .001, 1000);
camera.up.set(0,-1,0);
const controls = new OrbitControls(camera, renderer.domElement);
const bounds = new THREE.Box3();
for (const [name,[xyz,rgb]] of Object.entries(base64)) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position',new THREE.BufferAttribute(new Float32Array(decode(xyz).buffer),3));
  geom.setAttribute('color',new THREE.BufferAttribute(decode(rgb),3,true));
  const cloud = new THREE.Points(geom,new THREE.PointsMaterial({vertexColors:true,size:2,sizeAttenuation:false}));
  cloud.name = name;
  cloud.visible = name === 'Student';
  scene.add(cloud);
  geom.computeBoundingBox();
  bounds.union(geom.boundingBox);
}
const center = bounds.getCenter(new THREE.Vector3());
const radius = Math.max(.1,bounds.getSize(new THREE.Vector3()).length()/2);
camera.position.copy(center).add(new THREE.Vector3(.45,-.25,-2.6).multiplyScalar(radius));
controls.target.copy(center);
controls.update();
function draw() { renderer.render(scene,camera); }
controls.addEventListener('change', draw);
document.querySelector('#choice').onchange = e => {
  for (const cloud of scene.children) cloud.visible = cloud.name === e.target.value;
  draw();
};
function resize() {
  camera.aspect = innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth,innerHeight);
  draw();
}
addEventListener('resize',resize);
resize();
</script></html>"""
    Path(path).write_text(html.replace("CLOUD_DATA", json.dumps(payload)), encoding="utf-8")


def auto_frame(frames):
    best, idx = (-1., -1.), None
    for i, fraction in enumerate(frames.frames.valid_frac.iloc[:500]):
        ref = frames.stereo(i)
        z = ref[(ref > 0) & np.isfinite(ref)]
        if len(z):
            span = np.diff(np.percentile(z, [2, 98])).item()
            score = (fraction * span, fraction)
            if score > best:
                best, idx = score, i
    if idx is None:
        raise ValueError("No valid stereo in the first 500 frames")
    return idx


@torch.inference_mode()
def main(argv=None):
    from murkjepa.train.depth_train import load_depth_student

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--frame", default="auto")
    ap.add_argument("--severity", type=int, choices=range(9), default=6)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    frames = DepthFrames([args.cache_dir])
    i = auto_frame(frames) if args.frame == "auto" else int(args.frame)
    clean, murky, ref = frame_view(frames, i, args.severity)
    valid = (ref > 0) & np.isfinite(ref)
    if not valid.any():
        ap.error("Selected frame has no valid stereo depth")
    vmin, vmax = np.percentile(ref[valid], [2, 98])
    x = resize_rgb(murky[None].to(args.device))
    model = load_depth_student(args.student, args.device)
    with torch.autocast(torch.device(args.device).type, torch.float16,
                        enabled=torch.device(args.device).type == "cuda"):
        student = native_depth(model.predict_depth(x), ref.shape)[0]
    depths = [("Stereo reference", ref)]
    if args.teacher:
        disp = native_depth(DepthAnythingTeacher(device=args.device)(x), ref.shape)[0]
        depths.append(("Teacher (oracle affine)", oracle_depth(disp, ref)))
    depths.append(("Student", student))
    fig, axes = plt.subplots(1, len(depths)+2, figsize=(3.3*(len(depths)+2), 3.4), layout="constrained")
    for ax, img, label in zip(axes[:2], [clean, murky], ["Clean", f"Murky (severity {args.severity})"]):
        ax.imshow(img.permute(1, 2, 0))
        ax.set_title(label)
    for ax, (label, depth) in zip(axes[2:], depths):
        im = ax.imshow(np.ma.masked_less_equal(depth, 0), vmin=vmin, vmax=vmax, cmap="turbo")
        score = depth_metrics(depth, ref, valid)["absrel"]
        ax.set_title(f"{label}\nAbsRel {score:.3f}")
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(im, ax=list(axes[2:]), shrink=.65, label="Depth (m)")
    fig.suptitle(f"{frames.frames.iloc[i].image_label} · frame {i}")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "panel.png", dpi=150)
    plt.close(fig)
    rgb = frames.image(i)
    clouds = [backproject(d, frames.intrinsics, rgb) for d in (student, ref)]
    for name, cloud in zip(["student", "stereo"], clouds):
        write_ply(out / f"{name}.ply", *cloud)
    write_html(out / "index.html", *clouds)
    xyz, colors = sample(*clouds[0], 35_000)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*xyz.T, c=colors / 255, s=1, linewidth=0, depthshade=False)
    ax.set(xlabel="Camera X (m)", ylabel="Camera Y (m)", zlabel="Depth Z (m)", title="Student on murky input")
    ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), .01))
    ax.view_init(elev=-65, azim=-65)
    fig.tight_layout()
    fig.savefig(out / "student_cloud.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
