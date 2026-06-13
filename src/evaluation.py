"""Detection, efficacy, and summary metric utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from .preprocessing import append_label_one_hot


DETECTION_TOL = 1e-4


def _positive_class_probability(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Return P(y=1), even when sklearn stores class columns in another order."""

    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(X.shape[0], dtype=float)
    positive_index = classes.index(1)
    return probabilities[:, positive_index]


def evaluate_detection(
    real_encoded: np.ndarray,
    synthetic_encoded: np.ndarray,
    seed: int,
    model_name: str,
    output_path: str | Path,
    logger: Any,
    folds: int = 4,
    n_estimators: int = 120,
    feature_names: list[str] | None = None,
    diagnostics_output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Evaluate how easily a classifier detects synthetic rows.

    Lower AUC is better. An AUC near 0.5 means real and synthetic rows are hard
    to distinguish.
    """

    real_encoded = np.asarray(real_encoded)
    synthetic_encoded = np.asarray(synthetic_encoded)
    n_real = real_encoded.shape[0]
    n_synthetic = synthetic_encoded.shape[0]

    kfold_real = KFold(n_splits=folds, shuffle=True, random_state=seed)
    kfold_synthetic = KFold(n_splits=folds, shuffle=True, random_state=seed + 17)
    real_splits = list(kfold_real.split(np.arange(n_real)))
    synthetic_splits = list(kfold_synthetic.split(np.arange(n_synthetic)))

    rows = []
    for fold_index, ((real_train, real_test), (syn_train, syn_test)) in enumerate(
        zip(real_splits, synthetic_splits),
        start=1,
    ):
        X_train = np.vstack([real_encoded[real_train], synthetic_encoded[syn_train]])
        y_train = np.concatenate(
            [np.ones(len(real_train), dtype=int), np.zeros(len(syn_train), dtype=int)]
        )
        X_test = np.vstack([real_encoded[real_test], synthetic_encoded[syn_test]])
        y_test = np.concatenate(
            [np.ones(len(real_test), dtype=int), np.zeros(len(syn_test), dtype=int)]
        )

        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=seed + fold_index,
            n_jobs=-1,
        )
        classifier.fit(X_train, y_train)
        probabilities = _positive_class_probability(classifier, X_test)
        auc = roc_auc_score(y_test, probabilities)

        row = {
            "seed": seed,
            "model": model_name,
            "fold": fold_index,
            "train_real_size": len(real_train),
            "train_synthetic_size": len(syn_train),
            "test_real_size": len(real_test),
            "test_synthetic_size": len(syn_test),
            "fold_auc": float(auc),
        }
        rows.append(row)
        logger.info(
            "Detection %s seed=%s fold=%s AUC=%.4f",
            model_name,
            seed,
            fold_index,
            auc,
        )

    result = pd.DataFrame(rows)
    result["average_auc"] = result["fold_auc"].mean()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    logger.info(
        "Detection %s seed=%s average AUC=%.4f",
        model_name,
        seed,
        result["average_auc"].iloc[0],
    )

    if diagnostics_output_path is not None:
        save_detection_feature_importance(
            real_encoded,
            synthetic_encoded,
            feature_names,
            seed,
            model_name,
            diagnostics_output_path,
            logger,
            n_estimators=n_estimators,
        )
    return result


def save_detection_feature_importance(
    real_encoded: np.ndarray,
    synthetic_encoded: np.ndarray,
    feature_names: list[str] | None,
    seed: int,
    model_name: str,
    output_path: str | Path,
    logger: Any,
    n_estimators: int = 120,
    top_k: int = 20,
) -> pd.DataFrame:
    """Train a full detection RF and save top feature diagnostics."""

    real_encoded = np.asarray(real_encoded)
    synthetic_encoded = np.asarray(synthetic_encoded)
    X = np.vstack([real_encoded, synthetic_encoded])
    y = np.concatenate(
        [np.ones(len(real_encoded), dtype=int), np.zeros(len(synthetic_encoded), dtype=int)]
    )

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    if len(feature_names) != X.shape[1]:
        raise ValueError(
            f"Feature-name count ({len(feature_names)}) does not match detection matrix "
            f"width ({X.shape[1]}) for {model_name} seed={seed}."
        )

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed + 777,
        n_jobs=-1,
    )
    classifier.fit(X, y)

    importances = classifier.feature_importances_
    order = np.argsort(-importances)[: min(top_k, len(importances))]
    rows = []
    for rank, column_index in enumerate(order, start=1):
        feature_name = feature_names[column_index]
        real_mean = float(real_encoded[:, column_index].mean())
        synthetic_mean = float(synthetic_encoded[:, column_index].mean())
        real_std = float(real_encoded[:, column_index].std(ddof=0))
        synthetic_std = float(synthetic_encoded[:, column_index].std(ddof=0))
        is_indicator = "=" in feature_name
        rows.append(
            {
                "seed": seed,
                "model": model_name,
                "rank": rank,
                "feature": feature_name,
                "feature_index": int(column_index),
                "importance": float(importances[column_index]),
                "stat_type": "frequency" if is_indicator else "mean",
                "real_mean": real_mean,
                "synthetic_mean": synthetic_mean,
                "real_std": real_std,
                "synthetic_std": synthetic_std,
                "abs_mean_diff": abs(real_mean - synthetic_mean),
                "abs_std_diff": abs(real_std - synthetic_std),
                "real_frequency": real_mean if is_indicator else np.nan,
                "synthetic_frequency": synthetic_mean if is_indicator else np.nan,
            }
        )

    result = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    logger.info("Saved detection feature diagnostics to %s", output_path)
    logger.info("Top 20 detection features for %s seed=%s", model_name, seed)
    for _, row in result.head(top_k).iterrows():
        logger.info(
            "  %s | importance=%.6f real_mean=%.6f synthetic_mean=%.6f abs_mean_diff=%.6f",
            row["feature"],
            row["importance"],
            row["real_mean"],
            row["synthetic_mean"],
            row["abs_mean_diff"],
        )
    return result


def evaluate_efficacy(
    X_train_real: np.ndarray,
    y_train_real: np.ndarray,
    X_train_synthetic: np.ndarray,
    y_train_synthetic: np.ndarray,
    X_test_real: np.ndarray,
    y_test_real: np.ndarray,
    seed: int,
    model_name: str,
    output_path: str | Path,
    logger: Any,
    n_estimators: int = 120,
) -> pd.DataFrame:
    """Evaluate whether synthetic rows can replace real rows downstream."""

    real_classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
    )
    real_classifier.fit(X_train_real, y_train_real)
    real_probabilities = _positive_class_probability(real_classifier, X_test_real)
    auc_real = roc_auc_score(y_test_real, real_probabilities)

    unique_synthetic_labels = np.unique(y_train_synthetic)
    if len(unique_synthetic_labels) < 2:
        auc_synthetic = np.nan
        efficacy = np.nan
        logger.warning(
            "Efficacy %s seed=%s cannot train RF on one synthetic class: %s",
            model_name,
            seed,
            unique_synthetic_labels,
        )
    else:
        synthetic_classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=seed + 101,
            n_jobs=-1,
        )
        synthetic_classifier.fit(X_train_synthetic, y_train_synthetic)
        synthetic_probabilities = _positive_class_probability(synthetic_classifier, X_test_real)
        auc_synthetic = roc_auc_score(y_test_real, synthetic_probabilities)
        efficacy = auc_synthetic / auc_real if auc_real > 0 else np.nan

    result = pd.DataFrame(
        [
            {
                "seed": seed,
                "model": model_name,
                "auc_real_train": float(auc_real),
                "auc_synthetic_train": float(auc_synthetic),
                "efficacy_ratio": float(efficacy),
            }
        ]
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    logger.info(
        "Efficacy %s seed=%s real_auc=%.4f synthetic_auc=%.4f ratio=%.4f",
        model_name,
        seed,
        auc_real,
        auc_synthetic,
        efficacy,
    )
    return result


def make_detection_matrix(
    X: np.ndarray,
    y: np.ndarray,
    metadata: dict[str, Any],
) -> np.ndarray:
    """Combine features and labels for real-vs-synthetic detection."""

    return append_label_one_hot(X, y, metadata)


def detection_feature_names(metadata: dict[str, Any]) -> list[str]:
    """Return feature names for feature+income detection matrices."""

    return list(metadata["encoded_feature_names"]) + [
        f"{metadata['target_column']}={metadata['inverse_label_mapping'][i]}"
        for i in range(metadata["num_classes"])
    ]


def find_zero_variance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return columns with zero variance in an evaluation matrix."""

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    std = numeric_df.std(axis=0, ddof=0)
    return pd.DataFrame(
        {
            "feature": std.index,
            "std": std.to_numpy(dtype=float),
            "zero_variance": (std <= 1e-12).to_numpy(dtype=bool),
        }
    )


def save_zero_variance_diagnostics(
    real_eval: pd.DataFrame,
    synthetic_eval: pd.DataFrame,
    model_name: str,
    seed: int,
    output_path: str | Path,
    logger: Any,
) -> pd.DataFrame:
    """Save and log zero-variance columns for real and synthetic matrices."""

    real_std = real_eval.std(axis=0, ddof=0)
    synthetic_std = synthetic_eval.std(axis=0, ddof=0)
    result = pd.DataFrame(
        {
            "feature": real_eval.columns,
            "real_std": real_std.to_numpy(dtype=float),
            "synthetic_std": synthetic_std.to_numpy(dtype=float),
        }
    )
    result["zero_in_real"] = result["real_std"] <= 1e-12
    result["zero_in_synthetic"] = result["synthetic_std"] <= 1e-12
    result["zero_only_in_synthetic"] = (
        ~result["zero_in_real"] & result["zero_in_synthetic"]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    real_zero = result.loc[result["zero_in_real"], "feature"].tolist()
    synthetic_zero = result.loc[result["zero_in_synthetic"], "feature"].tolist()
    synthetic_only = result.loc[result["zero_only_in_synthetic"], "feature"].tolist()
    logger.info("Real zero-variance columns for %s seed=%s: %s", model_name, seed, real_zero)
    logger.info(
        "Synthetic zero-variance columns for %s seed=%s: %s",
        model_name,
        seed,
        synthetic_zero,
    )
    logger.info(
        "Columns zero-variance only in synthetic for %s seed=%s: %s",
        model_name,
        seed,
        synthetic_only,
    )
    logger.info("Saved zero-variance diagnostics to %s", output_path)
    return result


def _first_different_column(real_columns: list[str], synthetic_columns: list[str]) -> int | None:
    """Return the first column index where two column lists differ."""

    for index, (real_col, synthetic_col) in enumerate(zip(real_columns, synthetic_columns)):
        if real_col != synthetic_col:
            return index
    if len(real_columns) != len(synthetic_columns):
        return min(len(real_columns), len(synthetic_columns))
    return None


def _save_bad_values(
    real_eval: pd.DataFrame,
    synthetic_eval: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save columns containing NaN or infinite values for debugging."""

    rows = []
    for name, df in (("real", real_eval), ("synthetic", synthetic_eval)):
        array = df.to_numpy(dtype=float)
        bad_mask = ~np.isfinite(array)
        for column_index, column in enumerate(df.columns):
            rows.append(
                {
                    "matrix": name,
                    "feature": column,
                    "nan_count": int(df[column].isna().sum()),
                    "inf_count": int(np.isinf(array[:, column_index]).sum()),
                    "bad_count": int(bad_mask[:, column_index].sum()),
                }
            )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def assert_evaluation_frames_valid(
    real_eval: pd.DataFrame,
    synthetic_eval: pd.DataFrame,
    model_name: str,
    seed: int,
    output_dir: str | Path,
    logger: Any,
) -> None:
    """Log and enforce that real/synthetic evaluation frames are comparable."""

    output_dir = Path(output_dir)
    real_columns = list(real_eval.columns)
    synthetic_columns = list(synthetic_eval.columns)
    same_columns = real_columns == synthetic_columns

    logger.info("Evaluation sanity check for %s seed=%s", model_name, seed)
    logger.info("Real eval shape: %s", real_eval.shape)
    logger.info("Synthetic eval shape: %s", synthetic_eval.shape)
    logger.info("Real columns == Synthetic columns: %s", same_columns)
    logger.info("Number of evaluation columns: %d", real_eval.shape[1])

    if not same_columns:
        only_real = sorted(set(real_columns) - set(synthetic_columns))
        only_synthetic = sorted(set(synthetic_columns) - set(real_columns))
        first_diff = _first_different_column(real_columns, synthetic_columns)
        logger.error("Columns only in real: %s", only_real)
        logger.error("Columns only in synthetic: %s", only_synthetic)
        logger.error("First different column index: %s", first_diff)
        raise ValueError(
            "Real and synthetic evaluation columns differ. "
            f"Only real={only_real}; only synthetic={only_synthetic}; "
            f"first different index={first_diff}"
        )

    real_array = real_eval.to_numpy(dtype=float)
    synthetic_array = synthetic_eval.to_numpy(dtype=float)
    has_bad_values = (
        real_eval.isna().any().any()
        or synthetic_eval.isna().any().any()
        or not np.isfinite(real_array).all()
        or not np.isfinite(synthetic_array).all()
    )
    if has_bad_values:
        diagnostic_path = (
            output_dir / f"evaluation_bad_values_{model_name}_{seed}.csv"
        )
        _save_bad_values(real_eval, synthetic_eval, diagnostic_path)
        raise ValueError(
            "NaN or infinite values found in evaluation matrices. "
            f"Saved diagnostics to {diagnostic_path}"
        )


def validate_decoded_synthetic_data(
    synthetic_df: pd.DataFrame,
    metadata: dict[str, Any],
    model_name: str,
    seed: int,
    logger: Any,
    output_dir: str | Path | None = None,
    real_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Validate decoded synthetic rows and optionally compare category frequencies."""

    expected_columns = list(metadata["feature_columns"]) + [metadata["target_column"]]
    missing_columns = [column for column in expected_columns if column not in synthetic_df.columns]
    extra_columns = [column for column in synthetic_df.columns if column not in expected_columns]
    if missing_columns:
        raise ValueError(
            f"Synthetic data for {model_name} seed={seed} is missing columns: {missing_columns}"
        )
    if extra_columns:
        logger.warning(
            "Synthetic data for %s seed=%s has extra columns: %s",
            model_name,
            seed,
            extra_columns,
        )

    if synthetic_df[expected_columns].isna().any().any():
        bad_path = None
        if output_dir is not None:
            bad_path = Path(output_dir) / f"decoded_missing_values_{model_name}_{seed}.csv"
            synthetic_df[expected_columns].isna().sum().rename("missing_count").to_csv(
                bad_path,
                header=True,
            )
        raise ValueError(
            f"Decoded synthetic data contains missing values. Diagnostic path: {bad_path}"
        )

    fixed_categories = metadata.get("fixed_categories", {})
    category_columns = list(metadata["categorical_columns"]) + [metadata["target_column"]]
    for column in category_columns:
        if column not in synthetic_df.columns:
            raise ValueError(f"Synthetic data missing categorical column {column}")

        values = synthetic_df[column]
        if pd.api.types.is_numeric_dtype(values):
            raise ValueError(
                f"Categorical column {column} in {model_name} seed={seed} is numeric; "
                "expected decoded category labels."
            )

        valid_values = set(fixed_categories.get(column, []))
        if column != metadata["target_column"]:
            valid_values.add("Unknown")
        if not valid_values and column == metadata["target_column"]:
            valid_values = set(metadata["label_mapping"].keys())

        invalid_values = sorted(set(values.astype(str)) - valid_values)
        if invalid_values:
            raise ValueError(
                f"Invalid decoded categories in {column} for {model_name} seed={seed}: "
                f"{invalid_values[:20]}"
            )

    for column in metadata["continuous_columns"]:
        converted = pd.to_numeric(synthetic_df[column], errors="coerce")
        if converted.isna().any():
            raise ValueError(
                f"Continuous column {column} in {model_name} seed={seed} is not fully numeric."
            )
        if not np.isfinite(converted.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Continuous column {column} in {model_name} seed={seed} contains infinite values."
            )

    rows = []
    if real_df is not None:
        for feature in category_columns:
            valid_values = list(fixed_categories.get(feature, []))
            if feature != metadata["target_column"] and "Unknown" not in valid_values:
                valid_values.append("Unknown")
            if not valid_values:
                valid_values = sorted(
                    set(real_df[feature].astype(str)).union(set(synthetic_df[feature].astype(str)))
                )

            real_frequency = (
                real_df[feature].astype(str).value_counts(normalize=True).reindex(valid_values, fill_value=0.0)
            )
            synthetic_frequency = (
                synthetic_df[feature]
                .astype(str)
                .value_counts(normalize=True)
                .reindex(valid_values, fill_value=0.0)
            )
            for category in valid_values:
                rows.append(
                    {
                        "seed": seed,
                        "model": model_name,
                        "feature": feature,
                        "category": category,
                        "real_frequency": float(real_frequency[category]),
                        "synthetic_frequency": float(synthetic_frequency[category]),
                        "abs_frequency_diff": float(
                            abs(real_frequency[category] - synthetic_frequency[category])
                        ),
                    }
                )

    result = pd.DataFrame(rows)
    if output_dir is not None and not result.empty:
        output_path = (
            Path(output_dir) / f"category_frequency_comparison_{model_name}_{seed}.csv"
        )
        result.to_csv(output_path, index=False)
        logger.info("Saved category frequency comparison to %s", output_path)
        logger.info("Top category frequency mismatches for %s seed=%s", model_name, seed)
        for _, row in result.sort_values("abs_frequency_diff", ascending=False).head(20).iterrows():
            logger.info(
                "  %s=%s real=%.6f synthetic=%.6f abs_diff=%.6f",
                row["feature"],
                row["category"],
                row["real_frequency"],
                row["synthetic_frequency"],
                row["abs_frequency_diff"],
            )

    logger.info("Decoded synthetic validation passed for %s seed=%s", model_name, seed)
    return result


def normalize_real_and_synthetic_for_evaluation(
    preprocessor: Any,
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    model_name: str,
    seed: int,
    logger: Any,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Decode-then-reencode both sides so evaluation uses the same hard format."""

    X_real, y_real = preprocessor.transform(real_df)
    X_synthetic, y_synthetic = preprocessor.transform(synthetic_df)
    real_detection = make_detection_matrix(X_real, y_real, preprocessor.metadata)
    synthetic_detection = make_detection_matrix(
        X_synthetic,
        y_synthetic,
        preprocessor.metadata,
    )
    columns = detection_feature_names(preprocessor.metadata)
    if real_detection.shape[1] != len(columns):
        raise ValueError(
            f"Evaluation column count mismatch for {model_name} seed={seed}: "
            f"matrix width={real_detection.shape[1]}, names={len(columns)}"
        )
    real_eval = pd.DataFrame(real_detection, columns=columns)
    synthetic_eval = pd.DataFrame(synthetic_detection, columns=columns)
    logger.info(
        "Normalized evaluation rows for %s seed=%s: real=%s synthetic=%s dim=%s",
        model_name,
        seed,
        len(X_real),
        len(X_synthetic),
        real_detection.shape[1],
    )

    if output_dir is not None:
        assert_evaluation_frames_valid(
            real_eval,
            synthetic_eval,
            model_name,
            seed,
            output_dir,
            logger,
        )
        save_zero_variance_diagnostics(
            real_eval,
            synthetic_eval,
            model_name,
            seed,
            Path(output_dir) / f"zero_variance_columns_{model_name}_{seed}.csv",
            logger,
        )

    return {
        "X_real": X_real,
        "y_real": y_real,
        "X_synthetic": X_synthetic,
        "y_synthetic": y_synthetic,
        "real_detection": real_detection,
        "synthetic_detection": synthetic_detection,
        "real_eval": real_eval,
        "synthetic_eval": synthetic_eval,
    }


def summary_row_from_metrics(
    seed: int,
    model: str,
    categorical_strategy: str,
    detection_df: pd.DataFrame,
    efficacy_df: pd.DataFrame,
    diversity_metrics: dict[str, float],
    notes: str,
) -> dict[str, Any]:
    """Create one row for the final GAN/cGAN summary table."""

    return {
        "seed": seed,
        "model": model,
        "categorical_strategy": categorical_strategy,
        "detection_auc": float(detection_df["average_auc"].iloc[0]),
        "efficacy_auc_real": float(efficacy_df["auc_real_train"].iloc[0]),
        "efficacy_auc_synthetic": float(efficacy_df["auc_synthetic_train"].iloc[0]),
        "efficacy_ratio": float(efficacy_df["efficacy_ratio"].iloc[0]),
        "continuous_variance_ratio": diversity_metrics.get("continuous_variance_ratio", np.nan),
        "categorical_coverage_ratio": diversity_metrics.get("categorical_coverage_ratio", np.nan),
        "notes": notes,
    }
