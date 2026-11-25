"""Joint embedding prediction with an exponential moving-average target."""

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .regularizers import effective_rank, sigreg, vicreg


class JEPA(nn.Module):
    def __init__(self, encoder: nn.Module, predictor: nn.Module, ema: float = 0.996,
                 reg: str = "vicreg", reg_weight: float = 1.0):
        super().__init__()
        if reg not in {"vicreg", "sigreg", "none"}:
            raise ValueError(f"Unknown regularizer {reg!r}")
        self.context_encoder = encoder
        self.target_encoder = deepcopy(encoder).requires_grad_(False).eval()
        self.predictor = predictor
        self.ema = ema
        self.reg = reg
        self.reg_weight = reg_weight

    def train(self, mode: bool = True) -> "JEPA":
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_target(self) -> None:
        for target, context in zip(self.target_encoder.parameters(),
                                   self.context_encoder.parameters()):
            target.lerp_(context, 1 - self.ema)
        # Use the context encoder's running BatchNorm statistics at inference.
        for target, context in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            target.copy_(context)

    def embed(self, x: Tensor) -> Tensor:
        return F.normalize(self.context_encoder(x).float(), dim=-1)

    def _objective(self, context: Tensor, tgt_img: Tensor) -> tuple[Tensor, dict[str, float]]:
        with torch.no_grad():
            target = F.normalize(self.target_encoder(tgt_img).float(), dim=-1)
        prediction = F.normalize(self.predictor(context).float(), dim=-1)
        pred_loss = F.smooth_l1_loss(prediction, target)
        z = context.reshape(-1, context.size(-1)).float()
        if self.reg == "vicreg":
            reg_loss = vicreg(z)
        elif self.reg == "sigreg":
            reg_loss = sigreg(z)
        else:
            reg_loss = z.new_zeros(())
        loss = pred_loss + self.reg_weight * reg_loss
        logs = {"loss": loss.item(), "pred_loss": pred_loss.item(), "reg_loss": reg_loss.item(),
                "std_mean": z.detach().std(0, correction=0).mean().item(),
                "eff_rank": effective_rank(z)}
        return loss, logs

    def loss(self, ctx_imgs: Tensor, tgt_imgs: Tensor) -> tuple[Tensor, dict[str, float]]:
        return self._objective(self.context_encoder(ctx_imgs), tgt_imgs)

    def loss_temporal(self, ctx_seq: Tensor, tgt_img: Tensor) -> tuple[Tensor, dict[str, float]]:
        batch, time = ctx_seq.shape[:2]
        context = self.context_encoder(ctx_seq.flatten(0, 1)).reshape(batch, time, -1)
        return self._objective(context, tgt_img)
