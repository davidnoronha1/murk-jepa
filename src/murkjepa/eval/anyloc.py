"""AnyLoc retrieval with DINOv2 value descriptors and a fitted VLAD vocabulary."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import Tensor

from .extractors import IMAGENET_MEAN, IMAGENET_STD


def _sample(batches: Iterable[Tensor], limit: int, rng: torch.Generator) -> Tensor:
    """Uniform reservoir sampling over a stream of descriptor matrices."""
    seen = 0
    for batch in batches:
        if not len(batch):
            continue
        if seen == 0:
            reservoir = torch.empty(limit, batch.shape[1], dtype=batch.dtype)
        fill = min(len(batch), max(0, limit - seen))
        if fill:
            reservoir[seen:seen + fill] = batch[:fill].cpu()
        # Row i (one-based) replaces a uniformly drawn slot if that slot is < limit.
        count = len(batch) - fill
        if count:
            positions = torch.arange(seen + fill + 1, seen + len(batch) + 1)
            slots = (torch.rand(count, generator=rng, dtype=torch.float64) * positions).long()
            rows = torch.where(slots < limit)[0]
            # When multiple rows draw the same slot, the last replacement wins.
            unique, inverse = slots[rows].unique(return_inverse=True)
            last = torch.zeros_like(unique).scatter_reduce_(0, inverse, rows, reduce="amax")
            reservoir[unique] = batch[(last + fill).to(batch.device)].cpu()
        seen += len(batch)
    if not seen:
        raise ValueError("Cannot fit AnyLoc on an empty stream")
    return reservoir[:min(limit, seen)]


def _kmeans(x: Tensor, k: int, seed: int) -> Tensor:
    """Spherical Lloyd iterations with k-means++ seeding on unit vectors."""
    if len(x) < k:
        raise ValueError("Fitting requires at least n_clusters patch descriptors")
    rng = torch.Generator(device=x.device).manual_seed(seed)
    choice = torch.randint(len(x), (), device=x.device, generator=rng)
    centers = [x[choice]]
    distances = x.new_full((len(x),), float("inf"))
    for _ in range(1, k):
        # Half the squared Euclidean distance between two unit vectors.
        distances = torch.minimum(distances, (1 - x @ centers[-1]).clamp_min_(0))
        distances[choice] = 0
        weights = distances if distances.any() else torch.ones_like(distances)
        choice = torch.multinomial(weights, 1, generator=rng).squeeze(0)
        centers.append(x[choice])
    centers = torch.stack(centers)
    for _ in range(50):
        sums = torch.zeros_like(centers)
        for chunk in x.split(16384):
            labels = (chunk @ centers.T).argmax(1)
            sums += F.one_hot(labels, k).to(x.dtype).T @ chunk
        norms = sums.norm(dim=1, keepdim=True)
        updated = torch.where(norms > 0, sums / norms.clamp_min(1e-12), centers)
        if torch.allclose(centers, updated):
            break
        centers = updated
    return centers


class AnyLoc:
    needs_fit = True
    name = "anyloc"

    def __init__(self, device, backbone="vit_giant_patch14_dinov2.lvd142m", layer=31,
                 facet="value", n_clusters=32, size=None, pretrained=True, *,
                 max_descriptors=500_000, seed=0):
        if facet != "value":
            raise ValueError("AnyLoc requires the value facet")
        if not 1 <= n_clusters <= max_descriptors:
            raise ValueError("Expected 1 <= n_clusters <= max_descriptors")
        self.device = torch.device(device)
        self.layer, self.size = layer, size
        self.n_clusters, self.max_descriptors, self.seed = n_clusters, max_descriptors, seed
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.model = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                           dynamic_img_size=True)
        if not 0 <= layer < len(self.model.blocks):
            raise ValueError("layer outside backbone block range")
        self.model.to(self.device).eval()
        self._config = (self.name, backbone, pretrained, None if pretrained else seed,
                        layer, facet, n_clusters, size)
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.centroids = None

    @torch.inference_mode()
    def patch_descriptors(self, x: Tensor) -> Tensor:
        """Return unit value vectors in patch-grid order, shaped (B, H*W, D)."""
        x = x.to(self.device)
        target = x.shape[-2:]
        if self.size is not None and target[0] == target[1]:
            target = (self.size, self.size)
        ph, pw = self.model.patch_embed.patch_size
        h, w = max(1, target[0] // ph), max(1, target[1] // pw)
        if x.shape[-2:] != (h * ph, w * pw):
            x = F.interpolate(x, (h * ph, w * pw), mode="bicubic", align_corners=False,
                              antialias=True)
        values = []

        def capture(module, args, qkv):
            v = qkv.chunk(3, dim=-1)[2][:, self.model.num_prefix_tokens:]
            values.append(v.reshape(x.shape[0], h, w, -1))

        projection = self.model.blocks[self.layer].attn.qkv
        with projection.register_forward_hook(capture), torch.autocast(
                self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            self.model.forward_intermediates((x - self._mean) / self._std, indices=[self.layer],
                                             stop_early=True, intermediates_only=True)
        return F.normalize(values[0].flatten(1, 2).float(), dim=-1)

    def fit(self, batches: Iterable[Tensor]) -> None:
        patches = (self.patch_descriptors(batch).flatten(0, 1) for batch in batches)
        sample = _sample(patches, self.max_descriptors, torch.Generator().manual_seed(self.seed))
        self.centroids = _kmeans(sample.to(self.device), self.n_clusters, self.seed)

    def _vocab(self) -> Tensor:
        if self.centroids is None:
            raise RuntimeError("Call fit or load_vocab before extracting VLAD descriptors")
        return self.centroids

    @torch.inference_mode()
    def __call__(self, x: Tensor) -> np.ndarray:
        centers = self._vocab()
        patches = self.patch_descriptors(x)
        labels = (patches @ centers.T).argmax(-1)
        residuals = patches - centers[labels]
        assignments = F.one_hot(labels, self.n_clusters).to(patches.dtype)
        vlad = assignments.transpose(1, 2) @ residuals
        return F.normalize(F.normalize(vlad, dim=-1).flatten(1), dim=1).cpu().numpy()

    def save_vocab(self, path) -> None:
        torch.save(self._vocab().cpu(), path)

    def load_vocab(self, path) -> None:
        centers = torch.load(path, map_location=self.device, weights_only=True)
        if centers.shape != (self.n_clusters, self.model.embed_dim):
            raise ValueError("Vocabulary shape does not match the extractor")
        self.centroids = centers.float().contiguous()

    def state_key(self) -> str:
        digest = hashlib.sha256(repr(self._config).encode())
        if self.centroids is not None:
            digest.update(self.centroids.cpu().numpy().tobytes())
        return digest.hexdigest()
