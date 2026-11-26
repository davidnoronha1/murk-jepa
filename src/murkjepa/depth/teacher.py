"""Frozen Depth Anything V2 inference and robust inverse-depth calibration."""

import numpy as np
import torch
from torch.nn import functional as F

from murkjepa.eval.extractors import IMAGENET_MEAN, IMAGENET_STD


class DepthAnythingTeacher:
    def __init__(self, model_id="depth-anything/Depth-Anything-V2-Small-hf",
                 input_short=518, device="cuda", pretrained=True):
        from transformers import (AutoConfig, AutoModelForDepthEstimation,
                                  DepthAnythingConfig, Dinov2Config)

        if input_short <= 0:
            raise ValueError("input_short must be positive")
        self.input_short = input_short
        self.device = torch.device(device)
        if pretrained:
            model = AutoModelForDepthEstimation.from_pretrained(model_id)
        else:
            try:
                config = AutoConfig.from_pretrained(model_id, local_files_only=True)
            except OSError:
                backbone = Dinov2Config(hidden_size=32, num_attention_heads=4,
                                        num_hidden_layers=4, image_size=56, patch_size=14,
                                        out_indices=[1, 2, 3, 4], reshape_hidden_states=False)
                config = DepthAnythingConfig(backbone_config=backbone, reassemble_hidden_size=32,
                                             neck_hidden_sizes=[8, 16, 24, 32],
                                             fusion_hidden_size=16, head_hidden_size=8)
            model = AutoModelForDepthEstimation.from_config(config)
        self.model = model.requires_grad_(False).to(self.device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, img):
        hw = img.shape[-2:]
        scale = self.input_short / min(hw)
        size = tuple(14 * max(1, round(dim * scale / 14)) for dim in hw)
        img = F.interpolate(img.to(self.device, dtype=torch.float32), size=size,
                            mode="bilinear", align_corners=False, antialias=True)
        cuda = self.device.type == "cuda"
        dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(self.device.type, dtype=dtype, enabled=cuda):
            disp = self.model(pixel_values=(img - self.mean) / self.std).predicted_depth
        return F.interpolate(disp[:, None].float(), size=hw, mode="bilinear",
                             align_corners=False)[:, 0]


def _fit(x, y, iters):
    if x.numel() < 10:
        return x.new_full((2,), float("nan"))
    # A deterministic median of pairwise slopes seeds the fit even when a
    # few erroneous matches have high leverage in disparity space.
    gen = torch.Generator(device=x.device).manual_seed(0)
    i, j = torch.randint(x.numel(), (2, 1024), device=x.device, generator=gen)
    dx = x[i] - x[j]
    slopes = (y[i] - y[j])[dx != 0] / dx[dx != 0]
    s = slopes.median() if slopes.numel() else x.new_zeros(())
    t = (y - s * x).median()
    for _ in range(iters):
        residual = (y - (s * x + t)).abs()
        # Huber weights from the median absolute residual. Zero residual
        # scale means a majority already agrees to machine precision.
        cutoff = 2 * residual.median()
        if cutoff <= torch.finfo(x.dtype).eps * y.abs().median():
            break
        weights = (cutoff / residual.clamp_min(torch.finfo(x.dtype).tiny)).clamp_max(1)
        mean_x = (weights * x).sum() / weights.sum()
        mean_y = (weights * y).sum() / weights.sum()
        centered = x - mean_x
        variance = (weights * centered.square()).sum()
        if variance > 0:
            s = (weights * centered * (y - mean_y)).sum() / variance
        t = mean_y - s * mean_x
    return torch.stack((s, t))


def align_inverse_depth(disp, ref_depth, valid, iters=3):
    """Fit one affine map per image. The output follows the disparity backend."""
    x = torch.as_tensor(disp)
    ref = torch.as_tensor(ref_depth, device=x.device)
    mask = torch.as_tensor(valid, device=x.device).bool()
    if x.shape != ref.shape or x.shape != mask.shape or x.ndim not in (2, 3):
        raise ValueError("Expected matching HW or BHW disparity, reference and mask")
    dtype = torch.float64 if torch.float64 in (x.dtype, ref.dtype) else torch.float32
    keep = mask & torch.isfinite(x) & torch.isfinite(ref) & (ref > 0)
    hw = x.shape[-2:]
    rows = []
    for a, b, m in zip(x.reshape(-1, *hw), ref.reshape(-1, *hw), keep.reshape(-1, *hw)):
        rows.append(_fit(a[m].to(dtype), b[m].to(dtype).reciprocal(), iters))
    fits = torch.stack(rows)
    if x.ndim == 2:
        fits = fits[0]
    if not isinstance(disp, torch.Tensor):
        fits = fits.numpy()
    return fits[..., 0], fits[..., 1]


def to_metric(disp, s, t, min_depth=0.3, max_depth=10.):
    """Invert calibrated disparity with physical depth bounds."""
    x = torch.as_tensor(disp)
    if x.dtype != torch.float64:
        x = x.float()
    s, t = (torch.as_tensor(v, device=x.device)[..., None, None] for v in (s, t))
    depth = (s * x + t).clamp(1 / max_depth, 1 / min_depth).reciprocal()
    return depth if isinstance(disp, torch.Tensor) else np.asarray(depth)
