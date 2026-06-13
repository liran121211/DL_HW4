"""Open-ended modification experiment: feature matching."""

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


def _train_generate_evaluate(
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
    model_name: str,
    epochs: int,
    feature_matching: bool,
) -> dict[str, Any]:
    """Train one open-ended setting and collect standard metrics."""

    trained = train_gan(
        X_joint_train,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name=model_name,
        epochs=epochs,
        feature_matching=feature_matching,
        lambda_fm=config.feature_matching_lambda,
    )
    joint_samples = generate_gan_encoded(
        trained["generator"],
        len(X_joint_train),
        config,
        seed + 909,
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
    return {
        "model": model_name,
        "feature_matching": feature_matching,
        "feature_matching_lambda": config.feature_matching_lambda if feature_matching else 0.0,
        "detection_auc": float(detection["average_auc"].iloc[0]),
        "efficacy_ratio": float(efficacy["efficacy_ratio"].iloc[0]),
        "continuous_variance_ratio": diversity["continuous_variance_ratio"],
        "categorical_coverage_ratio": diversity["categorical_coverage_ratio"],
    }


def run_open_ended_experiment(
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
    """Compare a baseline GAN to a feature-matching GAN."""

    epochs = config.smoke_auxiliary_epochs if config.smoke_test else config.open_ended_epochs
    logger.info("Open-ended modification: feature matching")
    logger.info(
        "Prediction: feature matching should lower detection AUC while improving or preserving diversity."
    )

    baseline = _train_generate_evaluate(
        X_joint_train,
        X_train,
        y_train,
        X_test,
        y_test,
        real_train_df,
        preprocessor,
        base_metadata,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name="open_ended_baseline",
        epochs=epochs,
        feature_matching=False,
    )
    modified = _train_generate_evaluate(
        X_joint_train,
        X_train,
        y_train,
        X_test,
        y_test,
        real_train_df,
        preprocessor,
        base_metadata,
        joint_metadata,
        config,
        seed,
        output_paths,
        logger,
        model_name="feature_matching_gan",
        epochs=epochs,
        feature_matching=True,
    )

    comparison = pd.DataFrame(
        [
            {
                **baseline,
                "setting": "baseline",
                "modification": "none",
                "prediction": "reference setting",
            },
            {
                **modified,
                "setting": "modified",
                "modification": "feature_matching",
                "prediction": "lower detection AUC and similar or better diversity",
            },
        ]
    )
    output_path = output_paths["metrics"] / f"open_ended_comparison_seed_{seed}.csv"
    comparison.to_csv(output_path, index=False)
    logger.info("Saved open-ended comparison to %s", output_path)
    return comparison
