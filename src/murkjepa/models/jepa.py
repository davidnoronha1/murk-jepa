"""Joint embedding prediction with an exponential moving-average target."""

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .regularizers import effective_rank, sigreg, vicreg


class JEPA(nn.Module):
    def __init__(self, encoder: nn.Module, predictor: nn.Module, ema: float = 0.996,
                 reg: str = "vicreg", reg_weight: float | None = None,
                 pred_loss: str = "cosine", pred_weight: float | None = None):
        super().__init__()
        if reg not in {"vicreg", "sigreg", "none"}:
            raise ValueError(f"Unknown regularizer {reg!r}")
        if pred_loss not in {"cosine", "mse", "smooth_l1_legacy"}:
            raise ValueError(f"Unknown prediction loss {pred_loss!r}")
        self.context_encoder = encoder
        self.target_encoder = deepcopy(encoder).requires_grad_(False).eval()
        self.predictor = predictor
        self.ema = ema
        self.reg = reg
        self.pred_loss = pred_loss
        if pred_weight is None:
            pred_weight = 25.0 if pred_loss == "cosine" else 1.0
        if reg_weight is None:
            reg_weight = 1000.0 if reg == "sigreg" else 1.0
        self.pred_weight = pred_weight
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
            target = self.target_encoder(tgt_img).detach().float()
        prediction = self.predictor(context).float()
        if self.pred_loss == "cosine":
            pred_loss = (2 - 2 * F.cosine_similarity(prediction, target, dim=-1)).mean()
        elif self.pred_loss == "mse":
            pred_loss = (prediction - target).square().sum(dim=-1).mean()
        else:
            pred_loss = F.smooth_l1_loss(F.normalize(prediction, dim=-1), F.normalize(target, dim=-1))
        z = context.reshape(-1, context.size(-1)).float()
        if self.reg == "vicreg":
            reg_loss = vicreg(z)
        elif self.reg == "sigreg":
            reg_loss = sigreg(z)
        else:
            reg_loss = z.new_zeros(())
        weighted_pred = self.pred_weight * pred_loss
        weighted_reg = self.reg_weight * reg_loss
        loss = weighted_pred + weighted_reg
        logs = {"loss": loss.item(), "pred_loss": weighted_pred.item(), "reg_loss": weighted_reg.item(),
                "pred_loss_raw": pred_loss.item(), "reg_loss_raw": reg_loss.item(),
                "std_mean": z.detach().std(0, correction=0).mean().item(),
                "eff_rank": effective_rank(z)}
        if logs["reg_loss"] != 0:
            logs["pred_reg_ratio"] = logs["pred_loss"] / logs["reg_loss"]
        return loss, logs

    def loss(self, ctx_imgs: Tensor, tgt_imgs: Tensor) -> tuple[Tensor, dict[str, float]]:
        return self._objective(self.context_encoder(ctx_imgs), tgt_imgs)

    def loss_temporal(self, ctx_seq: Tensor, tgt_img: Tensor) -> tuple[Tensor, dict[str, float]]:
        batch, time = ctx_seq.shape[:2]
        context = self.context_encoder(ctx_seq.flatten(0, 1)).reshape(batch, time, -1)
        return self._objective(context, tgt_img)
