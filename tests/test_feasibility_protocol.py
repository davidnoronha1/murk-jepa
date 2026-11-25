import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import feasibility as f


@pytest.fixture
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_pairwise_and_extractor_cache(tmp_path, monkeypatch, cpu_threads):
    cmd = ["feasibility.py", "--synthetic", "--device", "cpu", "--no-pretrained",
           "--synthetic-sites", "2", "--synthetic-visits", "3", "--synthetic-frames", "3",
           "--size", "32", "--batch", "3", "--num-workers", "0", "--severities", "8", "0",
           "--out", str(tmp_path), "--extractor"]
    for name, dim in [("resnet18", 512), ("mobilenetv3_small_050", 1024)]:
        monkeypatch.setattr(sys, "argv", cmd + [name])
        f.main()
        pairs = pd.read_csv(tmp_path / "recall_pairs.csv")
        assert len(pairs) == 2 * 3 * 2 * 2
        for site, group in pairs.groupby("site"):
            expected = {(f"{site}-year-{q}", f"{site}-year-{d}")
                        for q in range(3) for d in range(q)}
            assert set(zip(group.query_visit, group.db_visit)) == expected
        assert set(pairs.severity) == {0, 8}
        means = pairs.groupby(["severity", "criterion"])[f.RECALL].mean()
        overall = pd.read_csv(tmp_path / "recall.csv").query("site == 'overall'")
        np.testing.assert_allclose(overall.set_index(["severity", "criterion"])[f.RECALL], means)
        shapes = [np.load(p, mmap_mode="r").shape for p in (tmp_path / "features").glob("*.npy")]
        assert shapes.count((3, dim)) == 10
    assert len(shapes) == 20
    table = (tmp_path / "recall_pairs_table.md").read_text()
    assert "site-1-year-2" in table and "overall" in table


def test_pair_means_weight_pairs_equally():
    pairs = pd.DataFrame([
        dict(site=site, severity=0, criterion="pose_5m", n_queries=n, n_valid=n,
             **dict.fromkeys(f.RECALL, score))
        for site, n, score in [("a", 1, 1), ("a", 9, 0), ("b", 6, 1), ("b", 0, np.nan)]
    ])
    for protocol, expected in [("pairwise", [0.5, 1, 2/3]), ("pooled", [0.1, 1, 7/16])]:
        report = f.summarize(pairs, protocol).set_index("site")
        np.testing.assert_allclose(report.loc[["a", "b", "overall"], "recall@1"], expected)


@pytest.mark.parametrize("sources,source_site", [(None, "site-1"), (["missing"], "site-0"),
                                                 (["site-0"], "site-0")])
def test_fit_clean_database_sample(tmp_path, monkeypatch, capsys, sources, source_site):
    monkeypatch.setattr(sys, "argv", ["feasibility.py", "--synthetic", "--num-workers", "0",
                                     "--sites", "site-0", "--fit-images", "3", "--out", str(tmp_path)])
    args = f.arguments()
    args.vocab_sites = sources
    ds = f.SyntheticSurvey(2, 3, 4, 16, args.seed)
    groups = f.visit_frames(ds, args)
    batches = Mock()
    monkeypatch.setattr(f, "VisitBatches", batches)
    extractor = Mock()
    extractor.save_vocab.side_effect = lambda p: p.write_bytes(b"test vocabulary")
    f.fit_vocabulary(ds, groups, "site-0", extractor, "base", args)
    indices = batches.call_args.args[1]
    assert len(set(indices)) == 3
    assert set(indices) <= set(sum(groups[source_site][:-1], []))
    batches.return_value.batches.assert_called_once_with(0)
    extractor.fit.assert_called_once_with(batches.return_value.batches.return_value)
    assert ("Warning" in capsys.readouterr().out) == (sources == ["missing"])
    f.fit_vocabulary(ds, groups, "site-0", extractor, "base", args)
    assert extractor.fit.call_count == 1
    extractor.load_vocab.assert_called_once()
