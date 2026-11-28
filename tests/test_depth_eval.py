import base64
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import torch

from murkjepa.depth.pointcloud import backproject, write_ply

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_plane_geometry_and_ply(tmp_path):
    intrinsics = dict(fx=4., fy=5., cx=2., cy=1., H=3, W=5, dist=[0.]*5)
    depth = np.full((3, 5), 2.)
    depth[2, 4] = 0
    rgb = np.arange(45, dtype=np.uint8).reshape(3, 3, 5)
    xyz, colors = backproject(depth, intrinsics, rgb)
    assert xyz.dtype == np.float32 and colors.dtype == np.uint8
    np.testing.assert_array_equal(xyz[:, 2], 2.)
    np.testing.assert_array_equal(xyz[7], [0, 0, 2])
    np.testing.assert_allclose(xyz[0], [-1, -.4, 2])
    np.testing.assert_array_equal(colors, rgb[:, depth > 0].T)
    path = tmp_path / "plane.ply"
    write_ply(path, xyz, colors)
    header, data = path.read_bytes().split(b"end_header\n")
    assert b"element vertex 14" in header.splitlines()
    assert len(header.splitlines()) == 9
    records = np.frombuffer(data, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    np.testing.assert_array_equal(records["xyz"], xyz)
    np.testing.assert_array_equal(records["rgb"], colors)


def make_visit(path, seed):
    path.mkdir()
    n, h, w = 6, 48, 64
    rgb = np.random.default_rng(seed).integers(0, 256, (n, 3, h, w), dtype=np.uint8)
    disp = rgb[:, 0].astype(np.float32)/255
    fused = 1 / (.25 + .5 * disp)
    ref = fused.copy()
    ref[:, :5] = 0
    ref[2, :45] = 0
    for name, value in dict(images=rgb, stereo=ref, fused=fused, teacher_disp=disp,
                            teacher_align=np.tile([.5, .25], (n, 1)), teacher_depth=fused).items():
        np.save(path / f"{name}.npy", value.astype(np.float16) if value.ndim == 3 else value)
    pd.DataFrame(dict(image_label=[f"{path.name}-{i}" for i in range(n)], visit=path.name,
                      site="test", timestamp=range(n), altitude=2., backscatter=.1,
                      valid_frac=(ref > 0).mean(axis=(1, 2)),
                      stereo_median=[np.median(z[z > 0]) for z in ref])).to_csv(
                          path / "frames.csv", index_label="index")
    (path / "intrinsics.json").write_text(json.dumps(dict(H=h, W=w, fx=50., fy=51., cx=32.,
                                                         cy=24., dist=[0.]*5)))
    (path / "done").touch()
    return str(path)


@pytest.fixture
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_eval_and_plots(tmp_path, monkeypatch, cpu_threads, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import depth_eval
    import depth_plots

    dataset = "murkjepa.depth.dataset"
    if importlib.util.find_spec(dataset) is None:
        module = ModuleType(dataset)
        module.murk_view = lambda img, depth, severity, seed, held_out: img * (1 - .05 * severity)
        monkeypatch.setitem(sys.modules, dataset, module)
    visits = [make_visit(tmp_path / f"visit{i}", i) for i in range(2)]
    # Exercise the dense-depth fallback for the second visit.
    (Path(visits[1]) / "fused.npy").unlink()
    models = ["plane"]
    names = {"plane"}
    if importlib.util.find_spec("murkjepa.train.depth_train") is not None:
        from murkjepa.models.depth_net import build_depth_net
        net = build_depth_net("1m", 4)
        path = tmp_path / "student.pt"
        torch.save(dict(config=dict(model_size="1m", decoder_ch=4), model=net.state_dict()), path)
        models.append(f"student:tiny={path}")
        names.add("tiny")

    # Run the real inference path. Replace the 110 timed forwards per model.
    def fast_profile(model, shape, device):
        assert shape == (1, 3, 336, 448) and device == "cpu"
        return dict(params=sum(p.numel() for p in model.parameters()), gflops=0.,
                    latency_ms_bs1=1., latency_ms_bs32=32., peak_vram_mb=0.)

    monkeypatch.setattr(depth_eval, "profile", fast_profile)
    out = tmp_path / "metrics"
    depth_eval.main(["--cache-dirs", *visits, "--models", *models, "--device", "cpu",
                     "--stride", "2", "--severities", "0", "8", "--max-frames", "4",
                     "--held-out", "--batch", "2", "--out", str(out)])
    results = pd.read_csv(out / "results.csv")
    assert set(["model", "severity", "held_out", "align", "n_images", *depth_eval.METRICS]) <= set(results)
    assert len(results) == len(models) * 3 * 3
    assert set(results.model) == names
    assert set(results["align"]) == {"none", "median", "affine_inv"}
    assert set(results.n_images) == {4}
    assert np.isfinite(results[depth_eval.METRICS]).all().all()
    stdout = capsys.readouterr().out
    assert "AbsRel" in stdout and "relief_rmse (mm)" in stdout
    assert "Per-image affine fit to stereo" in stdout and "Raw metric depth" in stdout
    per_image = pd.read_csv(out / "per_image.csv")
    for table in (per_image, results):
        plane = table[table.model == "plane"]
        np.testing.assert_allclose(plane.relief_rmse, plane.relief_gt_rms)
        assert (plane.relief_corr == 0).all()
    assert set(per_image.frame_index) == {0, 4, 6, 10}
    assert set(pd.read_csv(out / "cost.csv").model) == names
    assert json.loads((out / "config.json").read_text())["frame_indices"] == [0, 4, 6, 10]
    fits = depth_eval.calibrate(depth_eval.DepthFrames(visits), [0, 4, 6, 10], None, "cpu", 2)
    for visit in visits:
        np.testing.assert_allclose([fits[visit]["s"], fits[visit]["t"]], [.5, .25], atol=.001)
    # Give the plotting CLI a relative teacher with a stereo-fitted score but no raw depth.
    teacher = results[(results.model == "plane") & (results["align"] != "none")].copy()
    teacher["model"] = "teacher"
    teacher["absrel"] = np.where(teacher["align"] == "affine_inv", .01, .25)
    pd.concat([results, teacher]).to_csv(out / "results.csv", index=False)
    cost = pd.read_csv(out / "cost.csv")
    teacher_cost = cost[cost.model == "plane"].assign(model="teacher", params=100, gflops=.5)
    pd.concat([cost, teacher_cost]).to_csv(out / "cost.csv", index=False)

    save = depth_plots.save

    def check_plot(fig, out, name, **kwargs):
        if name == "absrel":
            aligned, raw = ({line.get_label(): line.get_ydata() for line in ax.lines} for ax in fig.axes)
            np.testing.assert_allclose(aligned["teacher"], .01)
            for lines, align in [(aligned, "affine_inv"), (raw, "none")]:
                expected = results.loc[(results.model == "plane") & ~results.held_out
                                       & (results["align"] == align)].sort_values("severity")
                np.testing.assert_allclose(lines["plane"], expected.absrel)
            assert "teacher" not in raw
        if name in {"cost", "cost_raw"}:
            labels = {label.get_text() for label in fig.legends[0].get_texts()}
            assert ("teacher" in labels) == (name == "cost")
        save(fig, out, name, **kwargs)

    monkeypatch.setattr(depth_plots, "save", check_plot)
    depth_plots.main(["--results", str(out)])
    for name in ["absrel", "d1", "cost", "cost_raw", "relative_degradation",
                 "relief_vs_severity", "relief_corr_vs_severity"]:
        for ext in ["png", "pdf"]:
            assert (out / f"{name}.{ext}").stat().st_size > 1000


def test_html_embeds_clouds(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from depth_demo import write_html

    xyz = np.arange(18, dtype=np.float32).reshape(6, 3)
    rgb = xyz.astype(np.uint8)
    path = tmp_path / "index.html"
    write_html(path, (xyz, rgb), (xyz[:2], rgb[:2]))
    html = path.read_text()
    assert "three@0.160.0/build/three.module.js" in html and "OrbitControls.js" in html
    clouds = json.loads(re.search(r"const base64 = (.*);", html)[1])
    for label, size in [("Student", 6), ("Stereo", 2)]:
        p, c = map(base64.b64decode, clouds[label])
        np.testing.assert_array_equal(np.frombuffer(p, "<f4").reshape(-1, 3), xyz[:size])
        np.testing.assert_array_equal(np.frombuffer(c, "u1").reshape(-1, 3), rgb[:size])
