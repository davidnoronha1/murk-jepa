"""Compute and inference costs of the retrieval network."""

from copy import deepcopy
from statistics import median
from time import perf_counter

import torch
from fvcore.nn import FlopCountAnalysis
from torch import Tensor, nn


class _Embedding(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        return self.model.embed(x)


@torch.inference_mode()
def profile(model: nn.Module, input_shape: tuple[int, ...] = (1, 3, 128, 128),
            device: str = "cuda") -> dict[str, int | float]:
    """Count supplied parameters and benchmark the model's retrieval path."""
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        target = torch.device("cpu")
    cuda = target.type == "cuda"
    baseline = torch.cuda.memory_allocated(target) if cuda else 0
    module = deepcopy(model).to(target).eval()
    if hasattr(module, "embed"):
        module = _Embedding(module)
    params = sum(p.numel() for p in module.parameters())
    one = torch.zeros((1, *input_shape[1:]), device=target)
    analysis = FlopCountAnalysis(module, (one,))
    gflops = analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False).total() / 1e9

    def measure(x: Tensor) -> float:
        times = []
        with torch.autocast(target.type, dtype=torch.float16, enabled=cuda):
            for _ in range(5):
                module(x)
            if cuda:
                torch.cuda.synchronize(target)
            for _ in range(50):
                start = perf_counter()
                module(x)
                if cuda:
                    torch.cuda.synchronize(target)
                times.append((perf_counter() - start) * 1000)
        return median(times)

    if cuda:
        torch.cuda.reset_peak_memory_stats(target)
    latency_one = measure(one)
    peak = (torch.cuda.max_memory_allocated(target) - baseline) / 1024**2 if cuda else 0.0
    latency_many = measure(one.repeat(32, *([1] * (one.ndim - 1))))
    return {"params": params, "gflops": gflops, "peak_vram_mb": peak,
            "latency_ms_bs1": latency_one, "latency_ms_bs32": latency_many}
