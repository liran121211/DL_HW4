"""Configuration values for the Adult GAN assignment.

The defaults favor readability and reproducibility. They can be overridden from
the command line in ``src.run_all``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "adult.arff"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

SEEDS = [42, 123, 2026]
TARGET_COLUMN = "income"


@dataclass
class ExperimentConfig:
    """All tunable settings used by the training and experiment runner."""

    data_path: Path = DEFAULT_DATA_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    seeds: list[int] = field(default_factory=lambda: list(SEEDS))
    target_column: str = TARGET_COLUMN

    noise_dim: int = 64
    batch_size: int = 256
    epochs: int = 100
    learning_rate: float = 2e-4
    learning_rate_g: float = 2e-4
    learning_rate_d: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.999
    categorical_strategy: str = "gumbel_softmax"
    gumbel_tau: float = 0.5
    gumbel_tau_start: float = 1.5
    gumbel_tau_end: float = 0.5
    gumbel_hard: bool = True
    device: str = "auto"

    generator_hidden_dims: tuple[int, ...] = (128, 256, 128)
    discriminator_hidden_dims: tuple[int, ...] = (256, 128)
    discriminator_dropout: float = 0.2
    real_label_smoothing: float = 0.9
    instance_noise_initial_std: float = 0.08
    instance_noise_final_std: float = 0.0
    checkpoint_interval: int = 10

    detection_folds: int = 4
    random_forest_estimators: int = 120

    categorical_epochs: int = 40
    mode_collapse_epochs: int = 40
    open_ended_epochs: int = 40
    feature_matching_lambda: float = 1.0
    instance_noise_std: float = 0.05

    smoke_test: bool = False
    smoke_rows: int = 1200
    smoke_epochs: int = 3
    smoke_auxiliary_epochs: int = 2

    def effective_epochs(self, requested_epochs: int | None = None) -> int:
        """Return the number of epochs to use for a run."""

        if self.smoke_test:
            return self.smoke_epochs
        if requested_epochs is not None:
            return requested_epochs
        return self.epochs

    def effective_auxiliary_epochs(self, requested_epochs: int | None = None) -> int:
        """Return epochs for shorter supplementary experiments."""

        if self.smoke_test:
            return self.smoke_auxiliary_epochs
        if requested_epochs is not None:
            return requested_epochs
        return self.categorical_epochs
