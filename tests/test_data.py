import numpy as np
import pytest
import torch

from murkjepa.data import (
    CrossConditionPairs, SyntheticPlaceDataset, TemporalWindows, assert_no_leakage,
    pose_positives, split_by_survey,
)


def test_survey_splits():
    ds = SyntheticPlaceDataset(2, 3, 8, seed=3)
    splits = split_by_survey(ds, [ds.survey_id(8)], [ds.survey_id(16)])
    np.testing.assert_array_equal(splits["val"], np.arange(8, 16))
    np.testing.assert_array_equal(splits["test"], np.arange(16, 24))
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(ds)))
    assert_no_leakage(ds, splits)
    with pytest.raises(ValueError):
        assert_no_leakage(ds, {"a": [0], "b": [1]})
    with pytest.raises(ValueError):
        split_by_survey(ds, [ds.survey_id(0)], [ds.survey_id(0)])


def test_revisit_positives():
    ds = SyntheticPlaceDataset(2, 2, 24, seed=1)
    q = np.arange(24)
    db = np.r_[np.arange(48, 72), np.arange(47, 23, -1)]
    forward = pose_positives(ds, q, db)
    reverse = pose_positives(ds, db, q)
    for i, matches in enumerate(forward):
        assert 47 - i in matches
        assert all(j >= 24 for j in matches)
        assert matches == {j for j, labels in enumerate(reverse) if i in labels}


def test_deterministic_frames_and_poses():
    a, b = (SyntheticPlaceDataset(1, 2, 12, seed=17) for _ in range(2))
    b.image(10)
    for i in (12, 0):
        np.testing.assert_equal(a.pose(i), b.pose(i))
        torch.testing.assert_close(a.image(i), b.image(i), rtol=0, atol=0)
        torch.testing.assert_close(a.depth(i), b.depth(i), rtol=0, atol=0)
        assert a.image(i).shape == (3, 128, 128)
        assert a.image(i).dtype == torch.float32
        assert 0 <= a.image(i).min() <= a.image(i).max() <= 1
        assert a.depth(i).shape == (128, 128)
        assert abs(a.depth(i).mean().item() - a.pose(i)[2, 3]) < 0.5
    assert not torch.equal(a.image(0), a.image(12))
    assert not torch.equal(a.image(0), SyntheticPlaceDataset(1, 2, 12, seed=18).image(0))


def test_pair_and_window_seeds_and_order():
    ds = SyntheticPlaceDataset(1, 2, 8, size=32, seed=8)
    calls = []

    def augment(image, depth, seed):
        calls.append((depth, seed))
        return image + len(calls)

    pairs = CrossConditionPairs(ds, [1], augment)
    ctx, tgt = pairs[0]
    assert ctx.shape == tgt.shape == (3, 32, 32)
    torch.testing.assert_close(ctx, ds.image(1) + 1)
    torch.testing.assert_close(tgt, ds.image(1) + 2)
    assert calls[0][1] != calls[1][1]
    calls.clear()
    windows = TemporalWindows(ds, np.arange(15, -1, -1), T=3, k=2, augment=augment)
    assert len(windows) == 8
    seq, tgt = windows[4]
    assert seq.shape == (3, 3, 32, 32) and tgt.shape == (3, 32, 32)
    for j, i in enumerate([8, 9, 10, 12]):
        torch.testing.assert_close(calls[j][0], ds.depth(i))
        torch.testing.assert_close(seq[j] if j < 3 else tgt, ds.image(i) + j + 1)
    assert len({seed for _, seed in calls}) == 4


def test_positive_thresholds_and_yaw_wraparound():
    class Survey:
        def site_id(self, i):
            return "reef"

        def pose(self, i):
            x, degrees = [(0, 179), (3, -179), (0, 150), (3.1, 179)][i]
            yaw = np.deg2rad(degrees)
            pose = np.eye(4)
            pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
            pose[0, 3] = x
            return pose

    assert pose_positives(Survey(), [0], [3, 1, 2], max_dist=3, max_yaw_deg=5) == [{1}]
