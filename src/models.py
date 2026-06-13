"""PyTorch MLP models for GAN and conditional GAN training."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


def build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...],
    output_dim: int,
    final_activation: nn.Module | None = None,
    dropout: float = 0.0,
) -> nn.Sequential:
    """Build a simple fully connected network."""

    layers: list[nn.Module] = []
    previous_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(previous_dim, hidden_dim))
        layers.append(nn.LeakyReLU(0.2))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous_dim = hidden_dim
    layers.append(nn.Linear(previous_dim, output_dim))
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


def apply_categorical_strategy(
    raw_output: torch.Tensor,
    metadata: dict[str, Any],
    strategy: str = "gumbel_softmax",
    tau: float = 0.5,
    hard: bool = True,
) -> torch.Tensor:
    """Apply differentiable categorical handling block by block.

    Continuous columns stay linear. Each categorical block is converted with
    softmax or Gumbel-Softmax. Argmax is intentionally not used in the training
    path because it blocks gradients.
    """

    if strategy == "raw":
        return raw_output

    processed = raw_output.clone()
    for _, (start, end) in metadata["category_slices"].items():
        logits = raw_output[:, start:end]
        if strategy == "softmax":
            processed[:, start:end] = F.softmax(logits, dim=1)
        elif strategy == "gumbel_softmax":
            processed[:, start:end] = F.gumbel_softmax(
                logits,
                tau=tau,
                hard=hard,
                dim=1,
            )
        else:
            raise ValueError(f"Unknown categorical strategy: {strategy}")
    return processed


class Generator(nn.Module):
    """Unconditional generator for encoded Adult rows."""

    def __init__(
        self,
        noise_dim: int,
        output_dim: int,
        metadata: dict[str, Any],
        hidden_dims: tuple[int, ...] = (128, 256, 128),
        categorical_strategy: str = "gumbel_softmax",
        gumbel_tau: float = 0.5,
        gumbel_hard: bool = True,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.output_dim = output_dim
        self.metadata = metadata
        self.categorical_strategy = categorical_strategy
        self.gumbel_tau = gumbel_tau
        self.gumbel_hard = gumbel_hard
        self.network = build_mlp(noise_dim, hidden_dims, output_dim)

    def forward(
        self,
        noise: torch.Tensor,
        categorical_strategy: str | None = None,
        tau: float | None = None,
        hard: bool | None = None,
    ) -> torch.Tensor:
        raw = self.network(noise)
        return apply_categorical_strategy(
            raw,
            self.metadata,
            strategy=categorical_strategy or self.categorical_strategy,
            tau=self.gumbel_tau if tau is None else tau,
            hard=self.gumbel_hard if hard is None else hard,
        )


class Discriminator(nn.Module):
    """Binary discriminator that can also expose hidden features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim
        self.feature_extractor = nn.Sequential(*layers)
        self.output_layer = nn.Linear(previous_dim, 1)

    def forward(
        self,
        sample: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        features = self.feature_extractor(sample)
        logits = self.output_layer(features)
        if return_features:
            return logits, features
        return logits


class ConditionalGenerator(nn.Module):
    """Generator conditioned on a one-hot income label."""

    def __init__(
        self,
        noise_dim: int,
        condition_dim: int,
        output_dim: int,
        metadata: dict[str, Any],
        hidden_dims: tuple[int, ...] = (128, 256, 128),
        categorical_strategy: str = "gumbel_softmax",
        gumbel_tau: float = 0.5,
        gumbel_hard: bool = True,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.metadata = metadata
        self.categorical_strategy = categorical_strategy
        self.gumbel_tau = gumbel_tau
        self.gumbel_hard = gumbel_hard
        self.network = build_mlp(noise_dim + condition_dim, hidden_dims, output_dim)

    def forward(
        self,
        noise: torch.Tensor,
        condition: torch.Tensor,
        categorical_strategy: str | None = None,
        tau: float | None = None,
        hard: bool | None = None,
    ) -> torch.Tensor:
        raw = self.network(torch.cat([noise, condition], dim=1))
        return apply_categorical_strategy(
            raw,
            self.metadata,
            strategy=categorical_strategy or self.categorical_strategy,
            tau=self.gumbel_tau if tau is None else tau,
            hard=self.gumbel_hard if hard is None else hard,
        )


class ConditionalDiscriminator(nn.Module):
    """Discriminator that receives both a row and its income condition."""

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        self.base = Discriminator(input_dim + condition_dim, hidden_dims, dropout)

    def forward(
        self,
        sample: torch.Tensor,
        condition: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.base(torch.cat([sample, condition], dim=1), return_features)
