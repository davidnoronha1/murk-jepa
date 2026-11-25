"""Synthetic underwater imaging conditions."""

from .presets import DegradeParams, MurkAugment, degrade, params_for_severity

__all__ = ["degrade", "DegradeParams", "params_for_severity", "MurkAugment"]
