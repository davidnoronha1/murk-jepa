"""Global-descriptor extractors shared by evaluation scripts.

Contract: ``get_extractor(name, device, **kw)`` returns an object with
- ``needs_fit: bool`` and ``fit(batches: Iterable[Tensor (B,3,H,W) in [0,1]]) -> None`` (e.g. VLAD vocabulary),
- ``__call__(x: Tensor (B,3,H,W) in [0,1]) -> np.ndarray (B,D) float32, L2-normalised``,
- ``name: str`` and ``state_key() -> str`` (identifies weights + fitted state, for feature caching).
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import Tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TimmGlobal:
    """Pooled output of a timm backbone (CLS token for DINOv2 ViTs)."""

    needs_fit = False

    def __init__(self, backbone: str, device, pretrained: bool = True, size: int | None = None):
        self.name = backbone
        self.device = torch.device(device)
        dynamic = timm.models.is_model_in_modules(backbone, "vision_transformer")
        options = {"dynamic_img_size": True} if dynamic else {}
        self.model = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **options)
        if size is not None and not dynamic and hasattr(self.model, "set_input_size"):
            self.model.set_input_size(img_size=size)
        self.model.to(self.device).eval()
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._pretrained = pretrained

    def fit(self, batches: Iterable[Tensor]) -> None:  # nothing to fit
        return None

    def state_key(self) -> str:
        return hashlib.sha1(f"{self.name}|{self._pretrained}".encode()).hexdigest()[:16]

    @torch.inference_mode()
    def __call__(self, x: Tensor) -> np.ndarray:
        x = (x.to(self.device, non_blocking=True) - self._mean) / self._std
        if getattr(self.model, "dynamic_img_size", False):
            # Static ViT patch projection also drops partial edge patches.
            ph, pw = self.model.patch_embed.patch_size
            h, w = x.shape[-2:]
            x = x[..., :h // ph * ph, :w // pw * pw]
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            z = self.model(x)
        return F.normalize(z.float(), dim=-1).cpu().numpy()


def get_extractor(name: str, device, **kw):
    """``dinov2_cls`` -> DINOv2 ViT-B CLS; ``anyloc`` -> AnyLoc (see eval/anyloc.py); else a timm model name."""
    if name == "dinov2_cls":
        return TimmGlobal("vit_base_patch14_dinov2.lvd142m", device, **kw)
    if name == "anyloc":
        from murkjepa.eval.anyloc import AnyLoc  # implemented in eval/anyloc.py
        return AnyLoc(device=device, **kw)
    return TimmGlobal(name, device, **kw)
