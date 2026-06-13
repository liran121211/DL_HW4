"""Mode collapse indicators, induction, and mitigation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .generation import generate_gan_encoded, save_synthetic_outputs
from .preprocessing import split_joint_features_labels
from .train_gan import train_gan


DEFAULT_COVERAGE_COLUMNS = [
    "workclass",
    "education",
    "occupation",
    "marital-status",
    "sex",
    "income",
]


def compute_collapse_indicators(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: dict[str, Any],
    seed: int,
    model_name: str,
    output_path: str | Path | None = None,
    coverage_columns: list[str] | None = None,
) -> dict[str, float]:
    """Compute quantitative diversity indicators for mode collapse."""

    variance_ratios = {}
    for column in metadata["continuous_columns"]:
        real_var = float(pd.to_numeric(real_df[column], errors="coerce").var(ddof=0))
        synthetic_var = float(pd.to_numeric(synthetic_df[column], errors="coerce").var(ddof=0))
        ratio = synthetic_var / real_var if real_var > 0 else np.nan
        variance_ratios[f"variance_ratio_{column}"] = ratio

    continuous_variance_ratio = float(np.nanmean(list(variance_ratios.values())))

    selected_columns = coverage_columns or DEFAULT_COVERAGE_COLUMNS
    selected_columns = [column for column in selected_columns if column in real_df.columns]
    real_unique = real_df[selected_columns].astype(str).drop_duplicates().shape[0]
    synthetic_unique = synthetic_df[selected_columns].astype(str).drop_duplicates().shape[0]
    coverage_ratio = synthetic_unique / real_unique if real_unique > 0 else np.nan

    duplicate_ratio = 1.0 - (
        synthetic_df.astype(str).drop_duplicates().shape[0] / max(1, len(synthetic_df))
    )

    metrics = {
        "seed": seed,
        "model": model_name,
        "continuous_variance_ratio": continuous_variance_ratio,
        "real_unique_combinations": float(real_unique),
        "synthetic_unique_combinations": float(synthetic_unique),
        "categorical_coverage_ratio": float(coverage_ratio),
        "synthetic_duplicate_ratio": float(duplicate_ratio),
    }
    metrics.update({key: float(value) for key, value in variance_ratios.items()})

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([metrics]).to_csv(output_path, index=False)

    return metrics


def _plot_combined_losses(
    histories: dict[str, pd.DataFrame],
    output_path: Path,
    title: str,
) -> None:
    """Plot several generator/discriminator histories together."""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, history in histories.items():
        axes[0].plot(history["epoch"], history["generator_loss"], label=label)
        axes[1].plot(history["epoch"], history["discriminator_loss"], label=label)
    axes[0].set_title("Generator loss")
    axes[1].set_title("Discriminator loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _train_generate_measure(
    X_joint_train: np.ndarray,
    real_train_df: pd.DataFrame,
    preprocessor: Any,
    base_metadata: dict[str, Any],
    joint_metadata: dict[str, Any],
    config: Any,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
    model_name: str,
    epochs: int,
    generator_hidden_dims: tuple[int, ...] | None = None,
    discriminator_hidden_dims: tuple[int, ...] | None = None,
    d_steps: int = 1,
    feature_matching: bool = False,
) -> tuple[dict[str, Any], dict[str, float], pd.DataFrame]:
    """Shared mode-collapse training, generation, and measurement step."""

    trained = train_gan(
        X_joint_train,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name=model_name,
        epochs=epochs,
        generator_hidden_dims=generator_hidden_dims,
        discriminator_hidden_dims=discriminator_hidden_dims,
        d_steps=d_steps,
        feature_matching=feature_matching,
        lambda_fm=config.feature_matching_lambda,
    )
    joint_samples = generate_gan_encoded(
        trained["generator"],
        len(X_joint_train),
        config,
        seed + 303,
        hard=True,
    )
    X_synthetic, y_synthetic = split_joint_features_labels(joint_samples, base_metadata)
    synthetic_df = preprocessor.inverse_transform(X_synthetic, y_synthetic)
    X_synthetic_norm, y_synthetic_norm = preprocessor.transform(synthetic_df)
    save_synthetic_outputs(
        synthetic_df,
        X_synthetic_norm,
        y_synthetic_norm,
        output_paths["synthetic_data"],
        model_name,
        seed,
    )
    metrics = compute_collapse_indicators(
        real_train_df,
        synthetic_df,
        base_metadata,
        seed,
        model_name,
        output_paths["metrics"] / f"{model_name}_seed_{seed}.csv",
    )
    return trained, metrics, synthetic_df


def run_mode_collapse_experiment(
    X_joint_train: np.ndarray,
    real_train_df: pd.DataFrame,
    preprocessor: Any,
    base_metadata: dict[str, Any],
    joint_metadata: dict[str, Any],
    config: Any,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
) -> pd.DataFrame:
    """Run baseline, induced-collapse, and feature-matching mitigation runs."""

    epochs = config.smoke_auxiliary_epochs if config.smoke_test else config.mode_collapse_epochs
    logger.info("Mode collapse prediction before mitigation:")
    logger.info(
        "If feature matching works, variance ratio should move toward 1 and categorical coverage should increase."
    )

    baseline, baseline_metrics, _ = _train_generate_measure(
        X_joint_train,
        real_train_df,
        preprocessor,
        base_metadata,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name="mode_collapse_baseline",
        epochs=epochs,
    )

    induced, induced_metrics, _ = _train_generate_measure(
        X_joint_train,
        real_train_df,
        preprocessor,
        base_metadata,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name="mode_collapse_induced",
        epochs=epochs,
        generator_hidden_dims=(16,),
        discriminator_hidden_dims=(256, 256),
        d_steps=5,
    )

    mitigated, mitigated_metrics, _ = _train_generate_measure(
        X_joint_train,
        real_train_df,
        preprocessor,
        base_metadata,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name="mode_collapse_mitigated",
        epochs=epochs,
        generator_hidden_dims=(16,),
        discriminator_hidden_dims=(256, 256),
        d_steps=5,
        feature_matching=True,
    )

    comparison = pd.DataFrame(
        [
            {**baseline_metrics, "setting": "baseline"},
            {**induced_metrics, "setting": "induced_collapse"},
            {**mitigated_metrics, "setting": "feature_matching_mitigated"},
        ]
    )
    comparison_path = output_paths["metrics"] / f"mode_collapse_comparison_seed_{seed}.csv"
    comparison.to_csv(comparison_path, index=False)

    _plot_combined_losses(
        {
            "baseline": baseline["loss_history"],
            "induced": induced["loss_history"],
        },
        output_paths["plots"] / f"mode_collapse_losses_seed_{seed}.png",
        f"Mode collapse induction, seed {seed}",
    )
    _plot_combined_losses(
        {
            "induced": induced["loss_history"],
            "mitigated": mitigated["loss_history"],
        },
        output_paths["plots"] / f"mode_collapse_mitigation_losses_seed_{seed}.png",
        f"Feature matching mitigation, seed {seed}",
    )

    logger.info("Saved mode collapse comparison to %s", comparison_path)
    return comparison
