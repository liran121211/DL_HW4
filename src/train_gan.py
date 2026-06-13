"""Training loop for the unconditional GAN."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .losses import (
    bce_logits_loss,
    fake_targets_like,
    feature_matching_loss,
    real_targets_like,
)
from .models import Discriminator, Generator
from .utils import count_parameters, elapsed_seconds, get_device, save_json, set_seed


def _set_requires_grad(model: torch.nn.Module, requires_grad: bool) -> None:
    """Enable or disable gradients for every parameter in a module."""

    for parameter in model.parameters():
        parameter.requires_grad = requires_grad


def _add_instance_noise(sample: torch.Tensor, std: float) -> torch.Tensor:
    """Add small Gaussian noise to discriminator inputs when requested."""

    if std <= 0:
        return sample
    return sample + torch.randn_like(sample) * std


def _linear_schedule(epoch: int, num_epochs: int, start: float, end: float) -> float:
    """Linearly decay a value over epochs."""

    if num_epochs <= 1:
        return float(end)
    progress = (epoch - 1) / (num_epochs - 1)
    return float(start + progress * (end - start))


def train_gan(
    X_train: np.ndarray,
    metadata: dict[str, Any],
    config: Any,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
    model_name: str = "gan",
    categorical_strategy: str | None = None,
    epochs: int | None = None,
    generator_hidden_dims: tuple[int, ...] | None = None,
    discriminator_hidden_dims: tuple[int, ...] | None = None,
    d_steps: int = 1,
    feature_matching: bool = False,
    lambda_fm: float = 1.0,
    instance_noise_std: float | None = None,
    real_label_smoothing: float | None = None,
) -> dict[str, Any]:
    """Train an unconditional GAN on encoded tabular rows.

    GAN losses often fluctuate because generator and discriminator objectives
    are coupled. The logs intentionally include metrics beyond loss so the
    report does not over-interpret a noisy curve.
    """

    set_seed(seed)
    device = get_device(config.device)
    strategy = categorical_strategy or config.categorical_strategy
    num_epochs = config.effective_epochs(epochs)
    generator_dims = generator_hidden_dims or config.generator_hidden_dims
    discriminator_dims = discriminator_hidden_dims or config.discriminator_hidden_dims
    smoothing_value = (
        config.real_label_smoothing if real_label_smoothing is None else real_label_smoothing
    )
    initial_noise_std = (
        config.instance_noise_initial_std if instance_noise_std is None else instance_noise_std
    )

    logger.info("Starting %s training", model_name)
    logger.info("GAN losses are adversarial and may fluctuate; this is normal.")
    logger.info("seed=%s strategy=%s epochs=%s device=%s", seed, strategy, num_epochs, device)

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=False)

    generator = Generator(
        noise_dim=config.noise_dim,
        output_dim=metadata["input_dim"],
        metadata=metadata,
        hidden_dims=generator_dims,
        categorical_strategy=strategy,
        gumbel_tau=config.gumbel_tau,
        gumbel_hard=config.gumbel_hard,
    ).to(device)
    discriminator = Discriminator(
        input_dim=metadata["input_dim"],
        hidden_dims=discriminator_dims,
        dropout=config.discriminator_dropout,
    ).to(device)

    g_optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=config.learning_rate_g,
        betas=(config.beta1, config.beta2),
    )
    d_optimizer = torch.optim.Adam(
        discriminator.parameters(),
        lr=config.learning_rate_d,
        betas=(config.beta1, config.beta2),
    )

    logger.info("Generator parameters: %s", count_parameters(generator))
    logger.info("Discriminator parameters: %s", count_parameters(discriminator))

    history: list[dict[str, Any]] = []
    checkpoint_paths: list[Path] = []
    run_start = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        current_tau = _linear_schedule(
            epoch,
            num_epochs,
            config.gumbel_tau_start,
            config.gumbel_tau_end,
        )
        current_noise_std = _linear_schedule(
            epoch,
            num_epochs,
            initial_noise_std,
            config.instance_noise_final_std,
        )
        g_losses: list[float] = []
        d_losses: list[float] = []
        real_scores: list[float] = []
        fake_scores: list[float] = []

        for (real_batch,) in loader:
            real_batch = real_batch.to(device)
            batch_size = real_batch.size(0)

            _set_requires_grad(discriminator, True)
            for _ in range(max(1, d_steps)):
                d_optimizer.zero_grad()

                real_for_d = _add_instance_noise(real_batch, current_noise_std)
                real_logits = discriminator(real_for_d)
                real_loss = bce_logits_loss(
                    real_logits,
                    real_targets_like(real_logits, smoothing_value),
                )

                noise = torch.randn(batch_size, config.noise_dim, device=device)
                with torch.no_grad():
                    fake_batch = generator(noise, tau=current_tau)
                fake_for_d = _add_instance_noise(fake_batch.detach(), current_noise_std)
                fake_logits = discriminator(fake_for_d)
                fake_loss = bce_logits_loss(fake_logits, fake_targets_like(fake_logits))

                d_loss = 0.5 * (real_loss + fake_loss)
                d_loss.backward()
                d_optimizer.step()

            _set_requires_grad(discriminator, False)
            g_optimizer.zero_grad()
            noise = torch.randn(batch_size, config.noise_dim, device=device)
            fake_batch = generator(noise, tau=current_tau)
            fake_logits, fake_features = discriminator(fake_batch, return_features=True)
            adversarial_loss = bce_logits_loss(fake_logits, real_targets_like(fake_logits))

            if feature_matching:
                with torch.no_grad():
                    _, real_features = discriminator(real_batch, return_features=True)
                fm_loss = feature_matching_loss(real_features.detach(), fake_features)
                g_loss = adversarial_loss + lambda_fm * fm_loss
            else:
                fm_loss = torch.tensor(0.0, device=device)
                g_loss = adversarial_loss

            g_loss.backward()
            g_optimizer.step()
            _set_requires_grad(discriminator, True)

            d_losses.append(float(d_loss.detach().cpu()))
            g_losses.append(float(g_loss.detach().cpu()))
            real_scores.append(float(torch.sigmoid(real_logits).mean().detach().cpu()))
            fake_scores.append(float(torch.sigmoid(fake_logits).mean().detach().cpu()))

        row = {
            "seed": seed,
            "model": model_name,
            "categorical_strategy": strategy,
            "epoch": epoch,
            "batch_count": len(loader),
            "generator_loss": float(np.mean(g_losses)),
            "discriminator_loss": float(np.mean(d_losses)),
            "real_score_mean": float(np.mean(real_scores)),
            "fake_score_mean": float(np.mean(fake_scores)),
            "learning_rate": config.learning_rate_g,
            "learning_rate_g": config.learning_rate_g,
            "learning_rate_d": config.learning_rate_d,
            "gumbel_tau": current_tau,
            "feature_matching": bool(feature_matching),
            "feature_matching_lambda": lambda_fm if feature_matching else 0.0,
            "instance_noise_std": current_noise_std,
            "real_label_smoothing": smoothing_value,
            "training_time_epoch_seconds": elapsed_seconds(epoch_start),
        }
        history.append(row)

        checkpoint_interval = 1 if config.smoke_test else max(1, config.checkpoint_interval)
        if epoch % checkpoint_interval == 0 or epoch == num_epochs:
            epoch_checkpoint_path = (
                output_paths["checkpoints"] / f"{model_name}_seed_{seed}_epoch_{epoch:04d}.pt"
            )
            torch.save(
                {
                    "generator_state_dict": generator.state_dict(),
                    "discriminator_state_dict": discriminator.state_dict(),
                    "noise_dim": config.noise_dim,
                    "input_dim": metadata["input_dim"],
                    "categorical_strategy": strategy,
                    "generator_hidden_dims": generator_dims,
                    "discriminator_hidden_dims": discriminator_dims,
                    "epoch": epoch,
                    "gumbel_tau": current_tau,
                },
                epoch_checkpoint_path,
            )
            checkpoint_paths.append(epoch_checkpoint_path)

        if epoch == 1 or epoch == num_epochs or epoch % max(1, num_epochs // 10) == 0:
            logger.info(
                "%s seed=%s epoch=%s/%s d_loss=%.4f g_loss=%.4f real=%.3f fake=%.3f",
                model_name,
                seed,
                epoch,
                num_epochs,
                row["discriminator_loss"],
                row["generator_loss"],
                row["real_score_mean"],
                row["fake_score_mean"],
            )

    loss_df = pd.DataFrame(history)
    loss_path = output_paths["metrics"] / f"loss_{model_name}_seed_{seed}.csv"
    loss_df.to_csv(loss_path, index=False)

    checkpoint_path = output_paths["checkpoints"] / f"{model_name}_seed_{seed}.pt"
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "noise_dim": config.noise_dim,
            "input_dim": metadata["input_dim"],
            "categorical_strategy": strategy,
            "generator_hidden_dims": generator_dims,
            "discriminator_hidden_dims": discriminator_dims,
        },
        checkpoint_path,
    )

    try:
        from .visualization import plot_loss_curves

        plot_loss_curves(
            loss_df,
            output_paths["plots"] / f"loss_{model_name}_seed_{seed}.png",
            title=f"{model_name} loss curves, seed {seed}",
        )
    except Exception as exc:
        logger.warning("Could not save loss plot for %s: %s", model_name, exc)

    summary = {
        "experiment_name": model_name,
        "seed": seed,
        "categorical_strategy": strategy,
        "epochs": num_epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate_g,
        "learning_rate_g": config.learning_rate_g,
        "learning_rate_d": config.learning_rate_d,
        "optimizer": "Adam",
        "loss_function": "BCEWithLogitsLoss",
        "generator_parameters": count_parameters(generator),
        "discriminator_parameters": count_parameters(discriminator),
        "training_time_seconds": elapsed_seconds(run_start),
        "final_generator_loss": history[-1]["generator_loss"],
        "final_discriminator_loss": history[-1]["discriminator_loss"],
        "checkpoint_path": checkpoint_path,
        "loss_csv_path": loss_path,
        "feature_matching": bool(feature_matching),
        "feature_matching_lambda": lambda_fm if feature_matching else 0.0,
        "instance_noise_initial_std": initial_noise_std,
        "instance_noise_final_std": config.instance_noise_final_std,
        "real_label_smoothing": smoothing_value,
        "checkpoint_paths": checkpoint_paths,
    }
    save_json(summary, output_paths["logs"] / f"{model_name}_seed_{seed}.json")
    logger.info("Finished %s in %.2f seconds", model_name, summary["training_time_seconds"])

    return {
        "generator": generator,
        "discriminator": discriminator,
        "loss_history": loss_df,
        "summary": summary,
        "checkpoint_path": checkpoint_path,
        "checkpoint_paths": checkpoint_paths,
        "loss_path": loss_path,
    }
