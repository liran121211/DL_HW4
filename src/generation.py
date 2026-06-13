"""Synthetic data generation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .preprocessing import split_joint_features_labels
from .utils import get_device, set_seed


def _model_device(model: torch.nn.Module) -> torch.device:
    """Return the device where a PyTorch model lives."""

    return next(model.parameters()).device


def labels_matching_distribution(
    reference_labels: np.ndarray,
    num_samples: int,
    num_classes: int,
    seed: int,
) -> np.ndarray:
    """Create labels with approximately the same ratio as the reference labels."""

    rng = np.random.default_rng(seed)
    counts = np.bincount(reference_labels, minlength=num_classes).astype(float)
    proportions = counts / counts.sum()
    raw_counts = proportions * num_samples
    final_counts = np.floor(raw_counts).astype(int)

    remainder = num_samples - final_counts.sum()
    if remainder > 0:
        fractional_order = np.argsort(-(raw_counts - final_counts))
        for class_index in fractional_order[:remainder]:
            final_counts[class_index] += 1

    labels = np.concatenate(
        [np.full(count, class_index, dtype=np.int64) for class_index, count in enumerate(final_counts)]
    )
    rng.shuffle(labels)
    return labels


def generate_gan_encoded(
    generator: torch.nn.Module,
    num_samples: int,
    config: Any,
    seed: int,
    batch_size: int = 4096,
    hard: bool | None = None,
) -> np.ndarray:
    """Generate encoded rows from an unconditional GAN."""

    set_seed(seed)
    generator.eval()
    device = _model_device(generator)
    batches = []
    with torch.no_grad():
        for start in range(0, num_samples, batch_size):
            current_size = min(batch_size, num_samples - start)
            noise = torch.randn(current_size, config.noise_dim, device=device)
            samples = generator(noise, hard=hard)
            batches.append(samples.cpu().numpy())
    return np.vstack(batches).astype(np.float32)


def generate_cgan_encoded(
    generator: torch.nn.Module,
    requested_labels: np.ndarray,
    config: Any,
    metadata: dict[str, Any],
    seed: int,
    batch_size: int = 4096,
    hard: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate encoded feature rows from a cGAN for requested labels."""

    set_seed(seed)
    generator.eval()
    device = _model_device(generator)
    labels = np.asarray(requested_labels, dtype=np.int64)
    batches = []
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            label_batch = labels[start : start + batch_size]
            condition = F.one_hot(
                torch.tensor(label_batch, dtype=torch.long, device=device),
                num_classes=metadata["num_classes"],
            ).float()
            noise = torch.randn(len(label_batch), config.noise_dim, device=device)
            samples = generator(noise, condition, hard=hard)
            batches.append(samples.cpu().numpy())
    return np.vstack(batches).astype(np.float32), labels


def generate_gan_features_and_labels(
    generator: torch.nn.Module,
    num_samples: int,
    joint_metadata: dict[str, Any],
    base_metadata: dict[str, Any],
    config: Any,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate joint GAN samples and split them into features and labels."""

    joint_samples = generate_gan_encoded(generator, num_samples, config, seed, hard=True)
    X_synthetic, y_synthetic = split_joint_features_labels(joint_samples, base_metadata)
    return X_synthetic, y_synthetic, joint_samples


def save_synthetic_outputs(
    decoded_df,
    encoded_features: np.ndarray,
    labels: np.ndarray,
    output_dir: str | Path,
    model_name: str,
    seed: int,
) -> dict[str, Path]:
    """Save human-readable and encoded synthetic data."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{model_name}_synthetic_seed_{seed}.csv"
    npy_path = output_dir / f"{model_name}_synthetic_encoded_seed_{seed}.npy"
    labels_path = output_dir / f"{model_name}_synthetic_labels_seed_{seed}.npy"
    decoded_df.to_csv(csv_path, index=False)
    np.save(npy_path, encoded_features.astype(np.float32))
    np.save(labels_path, labels.astype(np.int64))
    return {"csv": csv_path, "encoded": npy_path, "labels": labels_path}
