"""Plotting and distribution summary helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss_curves(loss_df: pd.DataFrame, output_path: str | Path, title: str) -> None:
    """Save generator and discriminator loss curves."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(loss_df["epoch"], loss_df["generator_loss"], label="Generator")
    ax.plot(loss_df["epoch"], loss_df["discriminator_loss"], label="Discriminator")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _safe_filename(value: str) -> str:
    """Create a plot-friendly filename fragment."""

    return (
        value.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


def plot_continuous_histograms(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    continuous_columns: list[str],
    output_dir: str | Path,
    model_name: str,
    seed: int,
) -> pd.DataFrame:
    """Save real-vs-synthetic histograms and return numeric summaries."""

    output_dir = Path(output_dir)
    rows = []
    for column in continuous_columns:
        real_values = pd.to_numeric(real_df[column], errors="coerce").dropna()
        synthetic_values = pd.to_numeric(synthetic_df[column], errors="coerce").dropna()

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(real_values, bins=30, alpha=0.55, density=True, label="Real")
        ax.hist(synthetic_values, bins=30, alpha=0.55, density=True, label="Synthetic")
        ax.set_title(f"{column}: real vs synthetic")
        ax.set_xlabel(column)
        ax.set_ylabel("Density")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"hist_{_safe_filename(column)}_{model_name}_seed_{seed}.png", dpi=150)
        plt.close(fig)

        real_std = float(real_values.std(ddof=0))
        synthetic_std = float(synthetic_values.std(ddof=0))
        rows.append(
            {
                "seed": seed,
                "model": model_name,
                "feature": column,
                "real_mean": float(real_values.mean()),
                "synthetic_mean": float(synthetic_values.mean()),
                "real_std": real_std,
                "synthetic_std": synthetic_std,
                "absolute_mean_difference": float(abs(real_values.mean() - synthetic_values.mean())),
                "absolute_std_difference": float(abs(real_std - synthetic_std)),
            }
        )
    return pd.DataFrame(rows)


def _jensen_shannon_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon distance without adding another dependency."""

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() > 0 else np.ones_like(p) / len(p)
    q = q / q.sum() if q.sum() > 0 else np.ones_like(q) / len(q)
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(np.sqrt(0.5 * kl(p, m) + 0.5 * kl(q, m)))


def plot_categorical_bars(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    categorical_columns: list[str],
    output_dir: str | Path,
    model_name: str,
    seed: int,
) -> pd.DataFrame:
    """Save real-vs-synthetic category bars and return distance summaries."""

    output_dir = Path(output_dir)
    rows = []
    for column in categorical_columns:
        categories = sorted(
            set(real_df[column].astype(str).unique()).union(
                set(synthetic_df[column].astype(str).unique())
            )
        )
        real_freq = real_df[column].astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        synthetic_freq = (
            synthetic_df[column].astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        )

        x = np.arange(len(categories))
        width = 0.42
        fig_width = max(7, min(16, len(categories) * 0.45))
        fig, ax = plt.subplots(figsize=(fig_width, 4.5))
        ax.bar(x - width / 2, real_freq.to_numpy(), width, label="Real")
        ax.bar(x + width / 2, synthetic_freq.to_numpy(), width, label="Synthetic")
        ax.set_title(f"{column}: category frequencies")
        ax.set_ylabel("Frequency")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=60, ha="right", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"bar_{_safe_filename(column)}_{model_name}_seed_{seed}.png", dpi=150)
        plt.close(fig)

        tvd = 0.5 * float(np.abs(real_freq.to_numpy() - synthetic_freq.to_numpy()).sum())
        jsd = _jensen_shannon_distance(real_freq.to_numpy(), synthetic_freq.to_numpy())
        rows.append(
            {
                "seed": seed,
                "model": model_name,
                "feature": column,
                "total_variation_distance": tvd,
                "jensen_shannon_distance": jsd,
                "num_categories": len(categories),
            }
        )
    return pd.DataFrame(rows)


def _plot_matrix(matrix: np.ndarray, output_path: Path, title: str, labels: list[str]) -> None:
    """Save a heatmap. Labels are omitted when too dense to read."""

    fig_size = 8 if len(labels) <= 40 else 10
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title(title)
    if len(labels) <= 40:
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_correlation_matrices(
    real_encoded: np.ndarray,
    synthetic_encoded: np.ndarray,
    feature_names: list[str],
    output_dir: str | Path,
    model_name: str,
    seed: int,
    logger: Any | None = None,
) -> dict[str, Path]:
    """Save real, synthetic, and absolute difference correlation matrices."""

    output_dir = Path(output_dir)
    real_encoded = np.asarray(real_encoded)
    synthetic_encoded = np.asarray(synthetic_encoded)

    real_var = np.var(real_encoded, axis=0)
    synthetic_var = np.var(synthetic_encoded, axis=0)
    zero_real = np.where(real_var <= 1e-12)[0]
    zero_synthetic = np.where(synthetic_var <= 1e-12)[0]
    remove_columns = sorted(set(zero_real.tolist()).union(set(zero_synthetic.tolist())))

    if remove_columns:
        removed_names = [feature_names[i] for i in remove_columns]
        if logger is not None:
            logger.info(
                "Correlation %s seed=%s removing zero-variance columns: %s",
                model_name,
                seed,
                removed_names,
            )
        pd.DataFrame(
            {
                "seed": seed,
                "model": model_name,
                "feature": removed_names,
                "zero_variance_real": [i in set(zero_real.tolist()) for i in remove_columns],
                "zero_variance_synthetic": [
                    i in set(zero_synthetic.tolist()) for i in remove_columns
                ],
            }
        ).to_csv(
            output_dir.parent / "metrics" / f"correlation_zero_variance_{model_name}_seed_{seed}.csv",
            index=False,
        )

    keep_columns = [i for i in range(real_encoded.shape[1]) if i not in set(remove_columns)]
    if len(keep_columns) < 2:
        real_corr = np.zeros((1, 1))
        synthetic_corr = np.zeros((1, 1))
        kept_names = ["no_nonconstant_columns"]
    else:
        real_encoded = real_encoded[:, keep_columns]
        synthetic_encoded = synthetic_encoded[:, keep_columns]
        kept_names = [feature_names[i] for i in keep_columns]
        real_corr = np.nan_to_num(np.corrcoef(real_encoded, rowvar=False), nan=0.0)
        synthetic_corr = np.nan_to_num(np.corrcoef(synthetic_encoded, rowvar=False), nan=0.0)
    diff_corr = np.abs(real_corr - synthetic_corr)

    paths = {
        "real": output_dir / f"corr_real_{model_name}_seed_{seed}.png",
        "synthetic": output_dir / f"corr_synthetic_{model_name}_seed_{seed}.png",
        "diff": output_dir / f"corr_diff_{model_name}_seed_{seed}.png",
    }
    _plot_matrix(real_corr, paths["real"], f"Real correlations: {model_name}", kept_names)
    _plot_matrix(synthetic_corr, paths["synthetic"], f"Synthetic correlations: {model_name}", kept_names)

    fig, ax = plt.subplots(figsize=(10, 10))
    image = ax.imshow(diff_corr, cmap="magma", vmin=0, vmax=min(1, float(diff_corr.max()) or 1))
    ax.set_title(f"Absolute correlation difference: {model_name}")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(paths["diff"], dpi=150)
    plt.close(fig)
    return paths


def save_distribution_outputs(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    real_encoded: np.ndarray,
    synthetic_encoded: np.ndarray,
    metadata: dict[str, Any],
    output_paths: dict[str, Path],
    model_name: str,
    seed: int,
    logger: Any | None = None,
) -> dict[str, Path]:
    """Create all standard plots and distribution summary CSVs."""

    continuous_summary = plot_continuous_histograms(
        real_df=real_df,
        synthetic_df=synthetic_df,
        continuous_columns=metadata["continuous_columns"],
        output_dir=output_paths["plots"],
        model_name=model_name,
        seed=seed,
    )
    categorical_summary = plot_categorical_bars(
        real_df=real_df,
        synthetic_df=synthetic_df,
        categorical_columns=metadata["categorical_columns"] + [metadata["target_column"]],
        output_dir=output_paths["plots"],
        model_name=model_name,
        seed=seed,
    )
    plot_correlation_matrices(
        real_encoded=real_encoded,
        synthetic_encoded=synthetic_encoded,
        feature_names=metadata["encoded_feature_names"]
        + [
            f"{metadata['target_column']}={metadata['inverse_label_mapping'][i]}"
            for i in range(metadata["num_classes"])
        ],
        output_dir=output_paths["plots"],
        model_name=model_name,
        seed=seed,
        logger=logger,
    )

    continuous_path = output_paths["metrics"] / f"continuous_distribution_{model_name}_seed_{seed}.csv"
    categorical_path = output_paths["metrics"] / f"categorical_distribution_{model_name}_seed_{seed}.csv"
    continuous_summary.to_csv(continuous_path, index=False)
    categorical_summary.to_csv(categorical_path, index=False)
    return {"continuous": continuous_path, "categorical": categorical_path}
