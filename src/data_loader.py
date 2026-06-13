"""Dataset loading and split utilities for the Adult ARFF file."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split


def _decode_if_bytes(value):
    """Decode byte values produced by scipy's ARFF reader."""

    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def load_adult_arff(data_path: str | Path) -> pd.DataFrame:
    """Load ``adult.arff`` into a clean pandas DataFrame.

    The ARFF reader returns byte strings for nominal attributes in many scipy
    versions, so object columns are decoded and stripped.
    """

    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find dataset at {data_path}")

    data, _ = arff.loadarff(data_path)
    df = pd.DataFrame(data)

    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].map(_decode_if_bytes).astype(str).str.strip()

    return df


def parse_arff_header_categories(data_path: str | Path) -> dict[str, list[str]]:
    """Extract nominal attribute categories from the ARFF header.

    The fitted train split may not contain every rare category. Using the ARFF
    header categories keeps one-hot dimensions identical across random seeds.
    """

    data_path = Path(data_path)
    categories: dict[str, list[str]] = {}
    attribute_pattern = re.compile(r"^@attribute\s+([^\s]+)\s+(.+)$", re.IGNORECASE)

    with data_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@data"):
                break

            match = attribute_pattern.match(line)
            if match is None:
                continue

            column = match.group(1).strip("'\"")
            type_or_values = match.group(2).strip()
            if type_or_values.startswith("{") and type_or_values.endswith("}"):
                values = type_or_values[1:-1]
                categories[column] = [value.strip().strip("'\"") for value in values.split(",")]

    return categories


def make_train_test_split(
    df: pd.DataFrame,
    target_column: str,
    seed: int,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified train-test split using the target label."""

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_column],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_smoke_subset(
    df: pd.DataFrame,
    target_column: str,
    max_rows: int,
    seed: int,
) -> pd.DataFrame:
    """Take a small stratified subset for quick end-to-end checks."""

    if len(df) <= max_rows:
        return df.reset_index(drop=True)

    subset, _ = train_test_split(
        df,
        train_size=max_rows,
        random_state=seed,
        stratify=df[target_column],
    )
    return subset.reset_index(drop=True)


def split_summary(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str,
    seed: int,
) -> pd.DataFrame:
    """Return a compact table with split sizes and label distributions."""

    rows = []
    for split_name, split_df in (
        ("full", full_df),
        ("train", train_df),
        ("test", test_df),
    ):
        counts = split_df[target_column].value_counts().sort_index()
        ratios = split_df[target_column].value_counts(normalize=True).sort_index()
        for label in counts.index:
            rows.append(
                {
                    "seed": seed,
                    "split": split_name,
                    "total_rows": len(split_df),
                    "label": label,
                    "count": int(counts[label]),
                    "ratio": float(ratios[label]),
                }
            )
    return pd.DataFrame(rows)
