"""Predict clean, frozen timm descriptors from paired underwater views."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from murkjepa.eval.extractors import TimmGlobal, IMAGENET_MEAN, IMAGENET_STD
from murkjepa.models.regularizers import vicreg


DEFAULTS = dict(teacher="vit_base_patch14_dinov2.lvd142m", teacher_pretrained=True,
                teacher_size=224, student_clean_prob=0.2, predictor_hidden=1024,
                temperature=0.07, learnable_temperature=False)


def prediction_head(config, teacher_dim):
    dim = config["emb_dim"]
    if config["method"] == "distill_contrastive":
        return nn.Linear(dim, teacher_dim)
    hidden = config.get("predictor_hidden", DEFAULTS["predictor_hidden"])
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, teacher_dim))


class Distillation(nn.Module):
    def __init__(self, encoder, config):
        super().__init__()
        self.encoder = encoder
        self.teacher_size = config["teacher_size"]
        if self.teacher_size <= 0:
            raise ValueError("teacher_size must be positive")
        backbone = TimmGlobal(config["teacher"], "cpu", config["teacher_pretrained"], self.teacher_size)
        self.teacher = backbone.model.requires_grad_(False)
        self.teacher_dim = self.teacher.num_features
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.predictor = prediction_head(config, self.teacher_dim)
        self.contrastive = config["method"] == "distill_contrastive"
        self.pred_weight = config["pred_weight"] if config["pred_weight"] is not None else 1.
        self.reg_weight = config["reg_weight"] or 0.
        if self.contrastive:
            log_scale = torch.tensor(-math.log(config["temperature"]))
            if config["learnable_temperature"]:
                self.log_scale = nn.Parameter(log_scale)
            else:
                self.register_buffer("log_scale", log_scale)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def target(self, clean):
        h, w = clean.shape[-2:]
        scale = self.teacher_size / min(h, w)
        size = tuple(14 * max(1, round(d * scale / 14)) for d in (h, w))
        clean = F.interpolate(clean, size=size, mode="bilinear", align_corners=False, antialias=True)
        if getattr(self.teacher, "dynamic_img_size", False):
            # Match TimmGlobal for ViTs with a different patch size.
            ph, pw = self.teacher.patch_embed.patch_size
            clean = clean[..., :size[0] // ph * ph, :size[1] // pw * pw]
        with torch.autocast(clean.device.type, dtype=torch.bfloat16):
            embedding = self.teacher((clean - self.mean) / self.std)
        return F.normalize(embedding.float())

    def loss(self, student, clean):
        """Consume paired views from worker or device augmentation, sharing one crop."""
        if clean.is_cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            stream = torch.cuda.current_stream(clean.device)
            start.record(stream)
        target = self.target(clean)
        if clean.is_cuda:
            end.record(stream)
        z = self.encoder(student)
        prediction = F.normalize(self.predictor(z).float())
        with torch.autocast(student.device.type, enabled=False):
            if self.contrastive:
                logits = (prediction @ target.T) * self.log_scale.exp()
                labels = torch.arange(len(z), device=z.device)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                logs = {"loss": loss.item()}
            else:
                pred = (2 - 2 * (prediction * target).sum(-1)).mean()
                reg = vicreg(z) if self.reg_weight else z.new_zeros(())
                weighted_pred, weighted_reg = self.pred_weight * pred, self.reg_weight * reg
                loss = weighted_pred + weighted_reg
                logs = dict(loss=loss.item(), pred_loss=weighted_pred.item(), reg_loss=weighted_reg.item(),
                            pred_loss_raw=pred.item(), reg_loss_raw=reg.item())
                if logs["reg_loss"]:
                    logs["pred_reg_ratio"] = logs["pred_loss"] / logs["reg_loss"]
        # Reading loss.item() above has already synchronized the teacher events.
        logs["teacher_gpu_seconds"] = start.elapsed_time(end) / 1000 if clean.is_cuda else 0.
        return loss, logs
