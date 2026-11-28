from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image


def test_flsea_scoring_uses_matched_reference_and_keeps_teacher_relative(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import depth_eval_flsea as flsea

    depth = np.linspace(1, 3, 16 * 24, dtype=np.float32).reshape(16, 24)
    ref = depth.copy()
    ref[:, :2] = 0
    manifest = tmp_path / "pairs.txt"
    pairs = []
    for scene in ("canyons/u_canyon", "red_sea/sub_pier"):
        rgb = Path(scene) / "imgs/123.tiff"
        target = Path(scene) / "depth/123_SeaErra_abs_depth.tif"
        (tmp_path / rgb).parent.mkdir(parents=True)
        (tmp_path / target).parent.mkdir(parents=True)
        assert cv2.imwrite(str(tmp_path / rgb), np.zeros((16, 24, 3), dtype=np.uint8))
        assert cv2.imwrite(str(tmp_path / target), ref)
        pairs.append(f"{rgb} {target}\n")
    manifest.write_text("".join(pairs))
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"fake checkpoint")
    predict = torch.from_numpy(depth)[None]

    student = Namespace(predict_depth=lambda _: 2 * predict[:, None])
    monkeypatch.setattr(flsea, "load_depth_student", lambda *_: student)
    monkeypatch.setattr(flsea, "DepthAnythingTeacher", lambda **_: lambda _: predict.reciprocal())
    panels = []
    make_panel = flsea.make_panel
    monkeypatch.setattr(flsea, "make_panel", lambda examples, _: panels.extend(examples))
    flsea.evaluate(Namespace(root=tmp_path, manifest=manifest, student=[f"base={checkpoint}"],
                             teacher=True, out=tmp_path, device="cpu", student_short=16, scene_path_parts=2))

    assert [item[0] for item in panels] == ["u_canyon", "sub_pier"]
    make_panel(panels, tmp_path)
    with Image.open(tmp_path / "panel.png") as panel:
        assert 1600 < panel.width < 2000
    results = pd.read_csv(tmp_path / "summary.csv")
    assert set(results["scene"]) == {"canyons/u_canyon", "red_sea/sub_pier"}
    assert set(results["n_frames"]) == {1}
    np.testing.assert_allclose(results["coverage"], 22 / 24)
    raw = results[results.alignment == "raw"]
    assert set(raw["model"]) == {"base", "constant_2m"}
    np.testing.assert_allclose(raw.loc[raw.model == "base", "absrel"], 1)
    aligned = results[(results.alignment == "affine_inverse") & results.model.isin(["base", "teacher"])]
    np.testing.assert_allclose(aligned["absrel"], 0, atol=1e-6)
    manifest.write_text(pairs[0].replace("123_SeaErra", "124_SeaErra"))
    with pytest.raises(ValueError, match="timestamps differ"):
        flsea.read_pairs(manifest)
