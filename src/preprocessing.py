"""Train-only preprocessing and inverse decoding for Adult tabular data."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _make_one_hot_encoder(categories: list[list[str]] | None = None) -> OneHotEncoder:
    """Create a dense OneHotEncoder across scikit-learn versions."""

    kwargs = {"handle_unknown": "ignore"}
    if categories is not None:
        kwargs["categories"] = categories
    try:
        return OneHotEncoder(**kwargs, sparse_output=False)
    except TypeError:
        return OneHotEncoder(**kwargs, sparse=False)


def _clean_categorical_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replace assignment missing markers and normalize categorical strings."""

    clean = df.copy()
    for column in clean.columns:
        clean[column] = (
            clean[column]
            .astype(str)
            .str.strip()
            .replace({"?": "Unknown", "nan": "Unknown", "None": "Unknown"})
            .fillna("Unknown")
        )
    return clean


class AdultPreprocessor:
    """Fit preprocessing on train data and apply it consistently elsewhere."""

    def __init__(
        self,
        target_column: str = "income",
        fixed_categories: dict[str, list[str]] | None = None,
    ) -> None:
        self.target_column = target_column
        self.fixed_categories = fixed_categories or {}
        self.continuous_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self.feature_columns: list[str] = []
        self.encoder: OneHotEncoder | None = None
        self.scaler: StandardScaler | None = None
        self.medians: pd.Series | None = None
        self.label_mapping: dict[str, int] = {}
        self.inverse_label_mapping: dict[int, str] = {}
        self.metadata: dict[str, Any] = {}

    def fit(self, train_df: pd.DataFrame) -> "AdultPreprocessor":
        """Fit imputers, scaler, encoder, and label mapping on train only."""

        self.feature_columns = [c for c in train_df.columns if c != self.target_column]
        self.continuous_columns = [
            c for c in self.feature_columns if pd.api.types.is_numeric_dtype(train_df[c])
        ]
        self.categorical_columns = [c for c in self.feature_columns if c not in self.continuous_columns]

        continuous_train = train_df[self.continuous_columns].apply(pd.to_numeric, errors="coerce")
        self.medians = continuous_train.median()
        continuous_train = continuous_train.fillna(self.medians)
        self.scaler = StandardScaler()
        self.scaler.fit(continuous_train)

        categorical_train = _clean_categorical_frame(train_df[self.categorical_columns])
        encoder_categories = self._encoder_categories()
        self.encoder = _make_one_hot_encoder(encoder_categories)
        self.encoder.fit(categorical_train)

        labels = self.fixed_categories.get(
            self.target_column,
            train_df[self.target_column].astype(str).str.strip().unique().tolist(),
        )
        if {"<=50K", ">50K"}.issubset(set(labels)):
            ordered_labels = ["<=50K", ">50K"]
        else:
            ordered_labels = sorted(labels)
        self.label_mapping = {label: idx for idx, label in enumerate(ordered_labels)}
        self.inverse_label_mapping = {idx: label for label, idx in self.label_mapping.items()}

        self.metadata = self._build_metadata()
        return self

    def _encoder_categories(self) -> list[list[str]] | None:
        """Return fixed encoder categories in feature-column order if supplied."""

        if not self.fixed_categories:
            return None

        ordered_categories = []
        for column in self.categorical_columns:
            if column in self.fixed_categories:
                values = list(self.fixed_categories[column])
            else:
                values = []

            if "Unknown" not in values:
                values.append("Unknown")

            if not values:
                return None
            ordered_categories.append(values)

        return ordered_categories

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Transform a DataFrame into encoded features and integer labels."""

        if self.encoder is None or self.scaler is None or self.medians is None:
            raise RuntimeError("AdultPreprocessor must be fitted before transform().")

        continuous = df[self.continuous_columns].apply(pd.to_numeric, errors="coerce")
        continuous = continuous.fillna(self.medians)
        continuous_encoded = self.scaler.transform(continuous)

        categorical = _clean_categorical_frame(df[self.categorical_columns])
        categorical_encoded = self.encoder.transform(categorical)

        X = np.concatenate([continuous_encoded, categorical_encoded], axis=1).astype(np.float32)
        y = (
            df[self.target_column]
            .astype(str)
            .str.strip()
            .map(self.label_mapping)
            .astype(np.int64)
            .to_numpy()
        )
        return X, y

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Fit on train data and return encoded train arrays."""

        self.fit(train_df)
        return self.transform(train_df)

    def inverse_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> pd.DataFrame:
        """Decode encoded features back into human-readable Adult columns."""

        if self.encoder is None or self.scaler is None:
            raise RuntimeError("AdultPreprocessor must be fitted before inverse_transform().")

        X = np.asarray(X)
        n_continuous = len(self.continuous_columns)
        continuous_part = X[:, :n_continuous]
        categorical_part = X[:, n_continuous : self.metadata["input_dim"]]

        continuous_decoded = self.scaler.inverse_transform(continuous_part)
        result = pd.DataFrame(continuous_decoded, columns=self.continuous_columns)

        category_arrays = []
        categories = list(self.encoder.categories_)
        for feature_index, column in enumerate(self.categorical_columns):
            start, end = self.metadata["category_slices"][column]
            local_start = start - n_continuous
            local_end = end - n_continuous
            block = categorical_part[:, local_start:local_end]
            choices = np.argmax(block, axis=1)
            values = [categories[feature_index][choice] for choice in choices]
            category_arrays.append(pd.Series(values, name=column))

        for series in category_arrays:
            result[series.name] = series.to_numpy()

        result = result[self.feature_columns]
        if y is not None:
            labels = [self.inverse_label_mapping[int(value)] for value in np.asarray(y)]
            result[self.target_column] = labels
        return result

    def transform_decoded_features(self, df: pd.DataFrame) -> np.ndarray:
        """Encode a decoded feature DataFrame without requiring labels."""

        placeholder = df.copy()
        if self.target_column not in placeholder.columns:
            first_label = self.inverse_label_mapping[0]
            placeholder[self.target_column] = first_label
        X, _ = self.transform(placeholder)
        return X

    def _build_metadata(self) -> dict[str, Any]:
        """Build slice metadata used by generators and decoding."""

        if self.encoder is None:
            raise RuntimeError("Encoder is not fitted.")

        continuous_slices = {}
        index = 0
        encoded_feature_names: list[str] = []
        for column in self.continuous_columns:
            continuous_slices[column] = (index, index + 1)
            encoded_feature_names.append(column)
            index += 1

        category_slices = {}
        for column, categories in zip(self.categorical_columns, self.encoder.categories_):
            start = index
            end = start + len(categories)
            category_slices[column] = (start, end)
            encoded_feature_names.extend([f"{column}={category}" for category in categories])
            index = end

        return {
            "continuous_columns": list(self.continuous_columns),
            "categorical_columns": list(self.categorical_columns),
            "target_column": self.target_column,
            "category_slices": category_slices,
            "continuous_slices": continuous_slices,
            "encoder": self.encoder,
            "scaler": self.scaler,
            "medians": self.medians,
            "label_mapping": dict(self.label_mapping),
            "inverse_label_mapping": dict(self.inverse_label_mapping),
            "input_dim": index,
            "num_classes": len(self.label_mapping),
            "feature_columns": list(self.feature_columns),
            "encoded_feature_names": encoded_feature_names,
            "fixed_categories": {
                column: list(values) for column, values in self.fixed_categories.items()
            },
        }


def one_hot_labels(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels to dense one-hot vectors."""

    y = np.asarray(y, dtype=np.int64)
    output = np.zeros((len(y), num_classes), dtype=np.float32)
    output[np.arange(len(y)), y] = 1.0
    return output


def append_label_one_hot(X: np.ndarray, y: np.ndarray, metadata: dict[str, Any]) -> np.ndarray:
    """Append income one-hot labels so the unconditional GAN models full rows."""

    label_one_hot = one_hot_labels(y, metadata["num_classes"])
    return np.concatenate([X.astype(np.float32), label_one_hot], axis=1).astype(np.float32)


def make_joint_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Create metadata for feature vectors with the target label appended.

    The cGAN treats income as a condition. The unconditional GAN has no condition,
    so it needs a differentiable income block in its generated vector.
    """

    joint = copy.copy(metadata)
    joint["category_slices"] = dict(metadata["category_slices"])
    joint["continuous_slices"] = dict(metadata["continuous_slices"])
    joint["categorical_columns"] = list(metadata["categorical_columns"]) + [
        metadata["target_column"]
    ]
    start = metadata["input_dim"]
    end = start + metadata["num_classes"]
    joint["category_slices"][metadata["target_column"]] = (start, end)
    joint["joint_label_slice"] = (start, end)
    joint["input_dim"] = end
    joint["encoded_feature_names"] = list(metadata["encoded_feature_names"]) + [
        f"{metadata['target_column']}={metadata['inverse_label_mapping'][idx]}"
        for idx in range(metadata["num_classes"])
    ]
    return joint


def split_joint_features_labels(
    joint_samples: np.ndarray,
    metadata: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Split generated joint GAN rows into feature matrix and income labels."""

    feature_dim = metadata["input_dim"]
    label_start = feature_dim
    label_end = feature_dim + metadata["num_classes"]
    if "joint_label_slice" in metadata:
        label_start, label_end = metadata["joint_label_slice"]
        feature_dim = label_start
    X = joint_samples[:, :feature_dim].astype(np.float32)
    label_probs = joint_samples[:, label_start:label_end]
    y = np.argmax(label_probs, axis=1).astype(np.int64)
    return X, y


def save_metadata_readme(metadata: dict[str, Any], path: str | Path) -> None:
    """Save human-readable metadata that is useful in the final report."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        "continuous_columns": metadata["continuous_columns"],
        "categorical_columns": metadata["categorical_columns"],
        "target_column": metadata["target_column"],
        "category_slices": metadata["category_slices"],
        "continuous_slices": metadata["continuous_slices"],
        "label_mapping": metadata["label_mapping"],
        "input_dim": metadata["input_dim"],
        "num_classes": metadata["num_classes"],
        "fixed_categories": metadata.get("fixed_categories", {}),
    }
    pd.Series(serializable, dtype=object).to_json(path, indent=2)
