"""Small shared utilities for logging, reproducibility, and file output."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np


OUTPUT_SUBDIRS = ("logs", "plots", "metrics", "synthetic_data", "checkpoints")


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder that understands common numpy scalar and array values."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def ensure_output_dirs(output_dir: str | Path) -> dict[str, Path]:
    """Create the standard output directory tree and return useful paths."""

    root = Path(output_dir)
    paths = {"root": root}
    root.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_SUBDIRS:
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        paths[name] = path
    return paths


def set_seed(seed: int) -> None:
    """Set Python, numpy, and PyTorch seeds when PyTorch is available."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # The project can still be imported in environments before torch exists.
        pass


def get_device(requested: str = "auto") -> str:
    """Resolve a device string for PyTorch training."""

    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def configure_logger(name: str, log_path: str | Path | None = None) -> logging.Logger:
    """Create a logger with consistent console and optional file output."""

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_path is not None:
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Write a dictionary as pretty JSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, cls=NumpyJSONEncoder)


def log_dict(logger: logging.Logger, title: str, data: dict[str, Any]) -> None:
    """Log a small dictionary in a readable multi-line format."""

    logger.info(title)
    for key, value in data.items():
        logger.info("  %s: %s", key, value)


def count_parameters(model: Any) -> int:
    """Count trainable parameters for a PyTorch model."""

    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def elapsed_seconds(start_time: float) -> float:
    """Return seconds elapsed since ``start_time``."""

    return round(time.time() - start_time, 4)

