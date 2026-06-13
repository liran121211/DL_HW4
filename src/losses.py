"""Loss helpers used by the GAN training loops."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def bce_logits_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Stable binary cross entropy on logits."""

    return nn.BCEWithLogitsLoss()(logits, targets)


def real_targets_like(logits: torch.Tensor, smooth_value: float = 1.0) -> torch.Tensor:
    """Create real labels with optional one-sided label smoothing."""

    return torch.full_like(logits, float(smooth_value))


def fake_targets_like(logits: torch.Tensor) -> torch.Tensor:
    """Create fake labels."""

    return torch.zeros_like(logits)


def feature_matching_loss(
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
) -> torch.Tensor:
    """Match discriminator hidden feature means for real and fake samples."""

    return F.mse_loss(fake_features.mean(dim=0), real_features.mean(dim=0))


def entropy_from_probabilities(probabilities: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute row-wise entropy for probability vectors."""

    safe_probs = probabilities.clamp_min(eps)
    return -(safe_probs * safe_probs.log()).sum(dim=1)
