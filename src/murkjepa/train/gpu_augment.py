"""Independent batched views on the training device."""

import hashlib

import torch
from torch.nn import functional as F

from murkjepa.degrade.gpu import degrade_batch


def step_generator(device, seed, step):
    digest = hashlib.blake2b(f"{seed}/{step}".encode(), digest_size=8).digest()
    return torch.Generator(device=device).manual_seed(int.from_bytes(digest, "little"))


def gpu_augment(images, size, severity_range, generator, *, sizes=None, clean_prob=None):
    """Return a murked crop, or (student, clean) when clean_prob is supplied.

    sizes optionally gives the original (height, width) before batch padding.
    Inputs may be cached uint8 frames or unit-range floats.
    """
    b, _, h, w = images.shape
    device = images.device
    if images.dtype == torch.uint8:
        images = images.float().div_(255)
    elif images.dtype in (torch.float16, torch.bfloat16):
        images = images.float()
    if sizes is None:
        sizes = torch.tensor([h, w], device=device).expand(b, 2)
    rand = torch.rand((b, 3), device=device, generator=generator)
    scale = (.5 + .5 * rand[:, :1]).sqrt()
    crop = (sizes * scale).round().clamp_min(1)
    origin = ((sizes - crop + 1) * rand[:, 1:]).floor()
    unit = (torch.arange(size, device=device, dtype=images.dtype) + .5) / size
    y, x = torch.meshgrid(unit, unit, indexing="ij")
    rot = torch.randint(4, (b, 1, 1), device=device, generator=generator)
    flip = torch.randint(2, (b, 1, 1), device=device, generator=generator).bool()
    x = torch.where(flip, 1 - x, x)
    # Inverse-map the quarter turn and horizontal flip into the crop.
    u = torch.where(rot % 2 == 0, x, y)
    v = torch.where(rot % 2 == 0, y, x)
    u = torch.where((rot == 1) | (rot == 2), 1 - u, u)
    v = torch.where(rot >= 2, 1 - v, v)

    def coordinate(unit_coord, axis, padded):
        extent = crop[:, axis, None, None]
        offset = origin[:, axis, None, None]
        pixel = (unit_coord * extent).clamp(min=.5)
        return (offset + torch.minimum(pixel, extent - .5)) * (2 / padded) - 1

    grid = torch.stack([coordinate(u, 1, w), coordinate(v, 0, h)], dim=-1)
    clean = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    low, high = severity_range
    severity = torch.randint(low, high + 1, (b,), device=device, generator=generator)
    if clean_prob is not None:
        bypass = torch.rand(b, device=device, generator=generator) < clean_prob
        severity = severity.masked_fill(bypass, 0)
    student = degrade_batch(clean, severity, None, generator)
    return student if clean_prob is None else (student, clean)


def training_views(frames, sizes, c, generator):
    def view(slot, **kwargs):
        return gpu_augment(frames[:, slot], c["size"], c["severity_range"], generator,
                           sizes=sizes[:, slot], **kwargs)

    method = c["method"]
    if method.startswith("distill_"):
        return view(0, clean_prob=c.get("student_clean_prob", .2))
    if method == "temporal":
        return torch.stack([view(i) for i in range(c["T"])], 1), view(-1)
    if method == "triplet":
        return view(0), view(1), torch.stack([view(i) for i in range(2, frames.shape[1])], 1)
    return view(0), view(0)
