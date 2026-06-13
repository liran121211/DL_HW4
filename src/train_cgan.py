"""Training loop for the conditional GAN."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .losses import bce_logits_loss, fake_targets_like, real_targets_like
from .models import ConditionalDiscriminator, ConditionalGenerator
from .utils import count_parameters, elapsed_seconds, get_device, save_json, set_seed


def _add_instance_noise(sample: torch.Tensor, std: float) -> torch.Tensor:
    """Add Gaussian instance noise to discriminator inputs."""

    if std <= 0:
        return sample
    return sample + torch.randn_like(sample) * std


def _linear_schedule(epoch: int, num_epochs: int, start: float, end: float) -> float:
    """Linearly decay a value over epochs."""

    if num_epochs <= 1:
        return float(end)
    progress = (epoch - 1) / (num_epochs - 1)
    return float(start + progress * (end - start))


def _sample_condition_labels(
    batch_size: int,
    label_probabilities: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Sample condition labels from the empirical training label distribution."""

    sampled = torch.multinomial(label_probabilities, batch_size, replacement=True)
    return sampled.to(device)


def train_cgan(
    X_train: np.ndarray,
    y_train: np.ndarray,
    metadata: dict[str, Any],
    config: Any,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
    model_name: str = "cgan",
    categorical_strategy: str | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Train a conditional GAN using income labels as one-hot conditions."""

    set_seed(seed)
    device = get_device(config.device)
    strategy = categorical_strategy or config.categorical_strategy
    num_epochs = config.effective_epochs(epochs)
    num_classes = metadata["num_classes"]

    logger.info("Starting %s training", model_name)
    logger.info("cGAN discriminator receives the same label condition as the sample.")
    logger.info("seed=%s strategy=%s epochs=%s device=%s", seed, strategy, num_epochs, device)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=False)

    label_counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    label_probabilities = torch.tensor(label_counts / label_counts.sum(), dtype=torch.float32)

    generator = ConditionalGenerator(
        noise_dim=config.noise_dim,
        condition_dim=num_classes,
        output_dim=metadata["input_dim"],
        metadata=metadata,
        hidden_dims=config.generator_hidden_dims,
        categorical_strategy=strategy,
        gumbel_tau=config.gumbel_tau,
        gumbel_hard=config.gumbel_hard,
    ).to(device)
    discriminator = ConditionalDiscriminator(
        input_dim=metadata["input_dim"],
        condition_dim=num_classes,
        hidden_dims=config.discriminator_hidden_dims,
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

    logger.info("Conditional generator parameters: %s", count_parameters(generator))
    logger.info("Conditional discriminator parameters: %s", count_parameters(discriminator))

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
            config.instance_noise_initial_std,
            config.instance_noise_final_std,
        )
        g_losses: list[float] = []
        d_losses: list[float] = []
        real_scores: list[float] = []
        fake_scores: list[float] = []

        for real_batch, labels in loader:
            real_batch = real_batch.to(device)
            labels = labels.to(device)
            batch_size = real_batch.size(0)
            real_conditions = F.one_hot(labels, num_classes=num_classes).float()

            d_optimizer.zero_grad()
            real_for_d = _add_instance_noise(real_batch, current_noise_std)
            real_logits = discriminator(real_for_d, real_conditions)
            real_loss = bce_logits_loss(
                real_logits,
                real_targets_like(real_logits, config.real_label_smoothing),
            )

            fake_labels = _sample_condition_labels(batch_size, label_probabilities, device)
            fake_conditions = F.one_hot(fake_labels, num_classes=num_classes).float()
            noise = torch.randn(batch_size, config.noise_dim, device=device)
            with torch.no_grad():
                fake_batch = generator(noise, fake_conditions, tau=current_tau)
            fake_for_d = _add_instance_noise(fake_batch.detach(), current_noise_std)
            fake_logits = discriminator(fake_for_d, fake_conditions)
            fake_loss = bce_logits_loss(fake_logits, fake_targets_like(fake_logits))

            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            d_optimizer.step()

            g_optimizer.zero_grad()
            fake_labels = _sample_condition_labels(batch_size, label_probabilities, device)
            fake_conditions = F.one_hot(fake_labels, num_classes=num_classes).float()
            noise = torch.randn(batch_size, config.noise_dim, device=device)
            fake_batch = generator(noise, fake_conditions, tau=current_tau)
            fake_logits = discriminator(fake_batch, fake_conditions)
            g_loss = bce_logits_loss(fake_logits, real_targets_like(fake_logits))
            g_loss.backward()
            g_optimizer.step()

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
            "instance_noise_std": current_noise_std,
            "real_label_smoothing": config.real_label_smoothing,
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
                    "num_classes": num_classes,
                    "categorical_strategy": strategy,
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
            "num_classes": num_classes,
            "categorical_strategy": strategy,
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
        "checkpoint_paths": checkpoint_paths,
        "instance_noise_initial_std": config.instance_noise_initial_std,
        "instance_noise_final_std": config.instance_noise_final_std,
        "real_label_smoothing": config.real_label_smoothing,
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
