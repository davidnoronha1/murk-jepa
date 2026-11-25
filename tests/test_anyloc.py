import numpy as np
import pytest
import torch
from torch.nn import functional as F

from murkjepa.eval.extractors import get_extractor


@pytest.fixture(scope="module")
def small():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield dict(backbone="vit_small_patch14_reg4_dinov2", layer=1, size=56,
                   pretrained=False, n_clusters=4, max_descriptors=40, seed=19)
    finally:
        torch.set_num_threads(threads)


def test_value_facet(small):
    extractor = get_extractor("anyloc", "cpu", **{**small, "size": None})
    images = torch.rand(2, 3, 56, 42, generator=torch.Generator().manual_seed(7))
    qkv = []

    def record(module, args, output):
        qkv.append(output)

    model = extractor.model
    with torch.no_grad(), model.blocks[1].attn.qkv.register_forward_hook(record):
        normalized = (images - images.new_tensor([.485, .456, .406])[None, :, None, None])
        normalized /= images.new_tensor([.229, .224, .225])[None, :, None, None]
        model.forward_features(normalized)

    patches = extractor.patch_descriptors(images)
    assert patches.shape == (2, 12, 384)
    expected = qkv[0][:, 5:, 2 * 384:]
    torch.testing.assert_close(patches, F.normalize(expected, dim=-1))


def test_fit_and_vocab_round_trip(small, tmp_path):
    extractor = get_extractor("anyloc", "cpu", **small)
    images = torch.rand(6, 3, 49, 60, generator=torch.Generator().manual_seed(13))
    batches = images.split(2)
    assert extractor.needs_fit
    with pytest.raises(RuntimeError, match="fit"):
        extractor(images)
    extractor.fit(iter(batches))
    result = extractor(images)
    assert result.shape == (6, 4 * 384)
    assert result.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-6)

    # Direct per-cluster reference checks assignment, residuals and normalization.
    patches = extractor.patch_descriptors(images[:1])[0]
    centers = extractor.centroids
    labels = (patches @ centers.T).argmax(1)
    residuals = torch.stack([(patches[labels == i] - c).sum(0) for i, c in enumerate(centers)])
    expected = F.normalize(F.normalize(residuals).flatten(), dim=0)
    np.testing.assert_allclose(result[0], expected.numpy(), atol=1e-6)

    key = extractor.state_key()
    extractor.fit(iter(batches))
    assert extractor.state_key() == key
    path = tmp_path / "vocab.pt"
    extractor.save_vocab(path)
    restored = get_extractor("anyloc", "cpu", **small)
    restored.fit([images[:2]])
    assert restored.state_key() != key
    restored.load_vocab(path)
    assert restored.state_key() == key
    np.testing.assert_array_equal(restored(images), result)


def test_tiny_rectangular_extractors(small):
    name = "vit_tiny_patch16_224"
    images = torch.rand(2, 3, 32, 64)
    global_model = get_extractor(name, "cpu", size=32, pretrained=False)
    np.testing.assert_allclose(np.linalg.norm(global_model(images), axis=1), 1, atol=1e-6)
    anyloc = get_extractor("anyloc", "cpu", **{**small, "backbone": name, "size": 32})
    assert anyloc.patch_descriptors(images).shape == (2, 8, 192)
    anyloc.fit([images])
    np.testing.assert_allclose(np.linalg.norm(anyloc(images), axis=1), 1, atol=1e-6)
