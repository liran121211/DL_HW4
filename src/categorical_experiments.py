"""Categorical generation strategy experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .evaluation import (
    detection_feature_names,
    evaluate_detection,
    evaluate_efficacy,
    normalize_real_and_synthetic_for_evaluation,
    validate_decoded_synthetic_data,
)
from .generation import generate_gan_encoded, save_synthetic_outputs
from .mode_collapse import compute_collapse_indicators
from .preprocessing import split_joint_features_labels
from .train_gan import train_gan


def _entropy(probabilities: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return row-wise entropy for a 2D probability array."""

    safe = np.clip(probabilities, eps, 1.0)
    return -(safe * np.log(safe)).sum(axis=1)


def compute_categorical_entropy(
    real_encoded: np.ndarray,
    generated_encoded_soft: np.ndarray,
    metadata: dict[str, Any],
    strategy: str,
    seed: int,
    output_path: str | Path,
) -> pd.DataFrame:
    """Compare real category entropy with generated pre-decoding entropy."""

    rows = []
    for feature in metadata["categorical_columns"]:
        start, end = metadata["category_slices"][feature]
        real_probs = real_encoded[:, start:end].mean(axis=0)
        generated_probs = generated_encoded_soft[:, start:end]
        real_entropy = float(_entropy(real_probs.reshape(1, -1))[0])
        generated_entropy = float(_entropy(generated_probs).mean())
        rows.append(
            {
                "feature": feature,
                "real_entropy": real_entropy,
                "generated_entropy": generated_entropy,
                "entropy_difference": generated_entropy - real_entropy,
                "num_categories": end - start,
                "strategy": strategy,
                "seed": seed,
            }
        )

    result = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def run_categorical_strategy_experiment(
    X_joint_train: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    real_train_df: pd.DataFrame,
    preprocessor: Any,
    base_metadata: dict[str, Any],
    joint_metadata: dict[str, Any],
    config: Any,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
) -> pd.DataFrame:
    """Train softmax and Gumbel-Softmax GAN variants and compare them."""

    epochs = config.smoke_auxiliary_epochs if config.smoke_test else config.categorical_epochs
    logger.info("Categorical experiment explanation:")
    logger.info(
        "Argmax is not used during training because it turns soft generator outputs into hard indices and blocks gradients."
    )
    logger.info(
        "Softmax path: logits -> probabilities -> discriminator, with gradients flowing through softmax."
    )
    logger.info(
        "Gumbel-Softmax path: logits -> hard-looking sample for the forward pass, while gradients use a differentiable estimator."
    )

    summary_rows = []
    for strategy in ("softmax", "gumbel_softmax"):
        model_name = f"categorical_{strategy}"
        trained = train_gan(
            X_joint_train,
            joint_metadata,
            config,
            seed,
            output_paths,
            logger,
            model_name=model_name,
            categorical_strategy=strategy,
            epochs=epochs,
        )

        generated_soft = generate_gan_encoded(
            trained["generator"],
            len(X_joint_train),
            config,
            seed + 505,
            hard=False,
        )
        entropy_name = "gumbel" if strategy == "gumbel_softmax" else "softmax"
        entropy_df = compute_categorical_entropy(
            X_joint_train,
            generated_soft,
            joint_metadata,
            entropy_name,
            seed,
            output_paths["metrics"] / f"categorical_entropy_{entropy_name}_seed_{seed}.csv",
        )

        generated_for_decoding = generate_gan_encoded(
            trained["generator"],
            len(X_joint_train),
            config,
            seed + 606,
            hard=True,
        )
        X_synthetic, y_synthetic = split_joint_features_labels(generated_for_decoding, base_metadata)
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

        validate_decoded_synthetic_data(
            synthetic_df=synthetic_df,
            metadata=base_metadata,
            model_name=model_name,
            seed=seed,
            logger=logger,
            output_dir=output_paths["metrics"],
            real_df=real_train_df,
        )
        normalized = normalize_real_and_synthetic_for_evaluation(
            preprocessor,
            real_train_df,
            synthetic_df,
            model_name,
            seed,
            logger,
            output_paths["metrics"],
        )
        detection = evaluate_detection(
            normalized["real_detection"],
            normalized["synthetic_detection"],
            seed,
            model_name,
            output_paths["metrics"] / f"detection_seed_{seed}_{model_name}.csv",
            logger,
            folds=config.detection_folds,
            n_estimators=config.random_forest_estimators,
            feature_names=detection_feature_names(base_metadata),
            diagnostics_output_path=(
                output_paths["metrics"] / f"detection_feature_importance_{model_name}_{seed}.csv"
            ),
        )
        efficacy = evaluate_efficacy(
            normalized["X_real"],
            normalized["y_real"],
            normalized["X_synthetic"],
            normalized["y_synthetic"],
            X_test,
            y_test,
            seed,
            model_name,
            output_paths["metrics"] / f"efficacy_seed_{seed}_{model_name}.csv",
            logger,
            n_estimators=config.random_forest_estimators,
        )
        diversity = compute_collapse_indicators(
            real_train_df,
            synthetic_df,
            base_metadata,
            seed,
            model_name,
        )
        summary_rows.append(
            {
                "seed": seed,
                "strategy": entropy_name,
                "model": model_name,
                "detection_auc": float(detection["average_auc"].iloc[0]),
                "efficacy_ratio": float(efficacy["efficacy_ratio"].iloc[0]),
                "mean_entropy_difference": float(entropy_df["entropy_difference"].mean()),
                "continuous_variance_ratio": diversity["continuous_variance_ratio"],
                "categorical_coverage_ratio": diversity["categorical_coverage_ratio"],
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = output_paths["metrics"] / f"categorical_strategy_summary_seed_{seed}.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved categorical strategy summary to %s", summary_path)
    return summary
