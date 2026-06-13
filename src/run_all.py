"""Main command-line runner for Assignment 4."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# Allow both:
#   python -m src.run_all
# and direct execution, for example:
#   python /home/user/DL/HW4/src/run_all.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.categorical_experiments import run_categorical_strategy_experiment
from src.config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, ExperimentConfig
from src.data_loader import (
    load_adult_arff,
    make_smoke_subset,
    make_train_test_split,
    parse_arff_header_categories,
    split_summary,
)
from src.evaluation import (
    DETECTION_TOL,
    detection_feature_names,
    evaluate_detection,
    evaluate_efficacy,
    normalize_real_and_synthetic_for_evaluation,
    summary_row_from_metrics,
    validate_decoded_synthetic_data,
)
from src.generation import (
    generate_cgan_encoded,
    generate_gan_features_and_labels,
    labels_matching_distribution,
    save_synthetic_outputs,
)
from src.mode_collapse import compute_collapse_indicators, run_mode_collapse_experiment
from src.open_ended import run_open_ended_experiment
from src.preprocessing import (
    AdultPreprocessor,
    append_label_one_hot,
    make_joint_metadata,
    save_metadata_readme,
)
from src.train_cgan import train_cgan
from src.train_gan import train_gan
from src.utils import configure_logger, ensure_output_dirs, log_dict, save_json, set_seed
from src.visualization import save_distribution_outputs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Run Adult GAN assignment experiments.")
    parser.add_argument("--data_path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--rf_estimators", type=int, default=None)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument(
        "--debug_eval",
        action="store_true",
        help="Run seed 42 GAN-only evaluation diagnostics, then stop before cGAN and auxiliary experiments.",
    )
    parser.add_argument(
        "--skip_auxiliary",
        action="store_true",
        help="Run only the main GAN/cGAN experiments, skipping categorical, collapse, and open-ended sections.",
    )
    return parser.parse_args()


def _update_config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    """Create a config object using command-line overrides."""

    config = ExperimentConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        smoke_test=args.smoke_test,
    )
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.rf_estimators is not None:
        config.random_forest_estimators = args.rf_estimators
    if config.smoke_test:
        config.random_forest_estimators = min(config.random_forest_estimators, 40)
    if getattr(args, "debug_eval", False):
        config.seeds = [42]
        if args.epochs is None:
            config.epochs = 20
    return config


def _save_final_summaries(
    summary_rows: list[dict[str, Any]],
    output_paths: dict[str, Path],
    categorical_summaries: list[pd.DataFrame],
    mode_summaries: list[pd.DataFrame],
    open_ended_summaries: list[pd.DataFrame],
) -> None:
    """Write all consolidated result tables required by the assignment."""

    summary = pd.DataFrame(summary_rows)
    if summary.empty:
        return

    summary.to_csv(output_paths["metrics"] / "final_gan_cgan_summary.csv", index=False)
    summary[["seed", "model", "detection_auc"]].to_csv(
        output_paths["metrics"] / "final_detection_summary.csv",
        index=False,
    )
    summary[
        [
            "seed",
            "model",
            "efficacy_auc_real",
            "efficacy_auc_synthetic",
            "efficacy_ratio",
        ]
    ].to_csv(output_paths["metrics"] / "final_efficacy_summary.csv", index=False)

    average = (
        summary.groupby("model")
        .agg(
            mean_detection_auc=("detection_auc", "mean"),
            std_detection_auc=("detection_auc", "std"),
            mean_efficacy_ratio=("efficacy_ratio", "mean"),
            std_efficacy_ratio=("efficacy_ratio", "std"),
            mean_auc_real=("efficacy_auc_real", "mean"),
            mean_auc_synthetic=("efficacy_auc_synthetic", "mean"),
            std_auc_real=("efficacy_auc_real", "std"),
            std_auc_synthetic=("efficacy_auc_synthetic", "std"),
        )
        .reset_index()
    )
    average.to_csv(output_paths["metrics"] / "final_average_over_seeds.csv", index=False)

    if categorical_summaries:
        pd.concat(categorical_summaries, ignore_index=True).to_csv(
            output_paths["metrics"] / "final_categorical_strategy_summary.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(
            output_paths["metrics"] / "final_categorical_strategy_summary.csv",
            index=False,
        )

    if mode_summaries:
        pd.concat(mode_summaries, ignore_index=True).to_csv(
            output_paths["metrics"] / "final_mode_collapse_summary.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(
            output_paths["metrics"] / "final_mode_collapse_summary.csv",
            index=False,
        )

    if open_ended_summaries:
        pd.concat(open_ended_summaries, ignore_index=True).to_csv(
            output_paths["metrics"] / "final_open_ended_summary.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(
            output_paths["metrics"] / "final_open_ended_summary.csv",
            index=False,
        )


def _run_main_model_evaluation(
    model_name: str,
    preprocessor: AdultPreprocessor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_synthetic: np.ndarray,
    y_synthetic: np.ndarray,
    real_train_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    metadata: dict[str, Any],
    config: ExperimentConfig,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
) -> dict[str, Any]:
    """Run detection, efficacy, diversity, and visual outputs for one model."""

    validate_decoded_synthetic_data(
        synthetic_df=synthetic_df,
        metadata=metadata,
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
        feature_names=detection_feature_names(metadata),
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
        metadata,
        seed,
        model_name,
        output_paths["metrics"] / f"diversity_seed_{seed}_{model_name}.csv",
    )
    save_distribution_outputs(
        real_train_df,
        synthetic_df,
        normalized["real_detection"],
        normalized["synthetic_detection"],
        metadata,
        output_paths,
        model_name,
        seed,
        logger,
    )
    return summary_row_from_metrics(
        seed,
        model_name,
        config.categorical_strategy,
        detection,
        efficacy,
        diversity,
        notes="main experiment",
    )


def _checkpoint_epoch(checkpoint_path: Path) -> int:
    """Extract an epoch number from a saved checkpoint."""

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        return int(checkpoint.get("epoch", -1))
    except Exception:
        return -1


def _select_best_checkpoint(
    trained: dict[str, Any],
    model_name: str,
    preprocessor: AdultPreprocessor,
    real_train_df: pd.DataFrame,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    metadata: dict[str, Any],
    joint_metadata: dict[str, Any],
    config: ExperimentConfig,
    seed: int,
    output_paths: dict[str, Path],
    logger: Any,
    requested_labels: np.ndarray | None = None,
) -> Path | None:
    """Evaluate saved checkpoints and reload the best generator."""

    checkpoint_paths = [Path(path) for path in trained.get("checkpoint_paths", [])]
    checkpoint_paths = [path for path in checkpoint_paths if path.exists()]
    if not checkpoint_paths:
        logger.warning("No checkpoints available for %s seed=%s", model_name, seed)
        return None

    rows = []
    generator = trained["generator"]
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location=next(generator.parameters()).device)
        generator.load_state_dict(checkpoint["generator_state_dict"])
        epoch = int(checkpoint.get("epoch", _checkpoint_epoch(checkpoint_path)))

        if requested_labels is None:
            X_candidate, y_candidate, _ = generate_gan_features_and_labels(
                generator,
                len(X_train),
                joint_metadata,
                metadata,
                config,
                seed + epoch + 1000,
            )
        else:
            X_candidate, y_candidate = generate_cgan_encoded(
                generator,
                requested_labels,
                config,
                metadata,
                seed + epoch + 1000,
                hard=True,
            )

        candidate_df = preprocessor.inverse_transform(X_candidate, y_candidate)
        validate_decoded_synthetic_data(
            synthetic_df=candidate_df,
            metadata=metadata,
            model_name=f"{model_name}_checkpoint_epoch_{epoch}",
            seed=seed,
            logger=logger,
            output_dir=output_paths["metrics"],
            real_df=real_train_df,
        )
        normalized = normalize_real_and_synthetic_for_evaluation(
            preprocessor,
            real_train_df,
            candidate_df,
            f"{model_name}_checkpoint_epoch_{epoch}",
            seed,
            logger,
            output_paths["metrics"],
        )
        detection = evaluate_detection(
            normalized["real_detection"],
            normalized["synthetic_detection"],
            seed,
            f"{model_name}_checkpoint_epoch_{epoch}",
            output_paths["metrics"]
            / f"checkpoint_detection_{model_name}_{seed}_epoch_{epoch:04d}.csv",
            logger,
            folds=config.detection_folds,
            n_estimators=config.random_forest_estimators,
            feature_names=detection_feature_names(metadata),
            diagnostics_output_path=(
                output_paths["metrics"]
                / f"detection_feature_importance_{model_name}_checkpoint_epoch_{epoch}_{seed}.csv"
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
            f"{model_name}_checkpoint_epoch_{epoch}",
            output_paths["metrics"]
            / f"checkpoint_efficacy_{model_name}_{seed}_epoch_{epoch:04d}.csv",
            logger,
            n_estimators=config.random_forest_estimators,
        )
        rows.append(
            {
                "seed": seed,
                "model": model_name,
                "epoch": epoch,
                "checkpoint_path": str(checkpoint_path),
                "detection_auc": float(detection["average_auc"].iloc[0]),
                "real_auc": float(efficacy["auc_real_train"].iloc[0]),
                "synthetic_auc": float(efficacy["auc_synthetic_train"].iloc[0]),
                "efficacy_ratio": float(efficacy["efficacy_ratio"].iloc[0]),
            }
        )

    selection = pd.DataFrame(rows)
    min_detection = selection["detection_auc"].min()
    tied_mask = (selection["detection_auc"] - min_detection).abs() <= DETECTION_TOL
    if tied_mask.all():
        logger.info(
            "All checkpoint detection AUC values are identical within %.1e; selected checkpoint by highest efficacy.",
            DETECTION_TOL,
        )
        selection_reason = "all_detection_tied_selected_highest_efficacy"
    else:
        selection_reason = "lowest_detection_auc_then_highest_efficacy_with_tolerance"

    eligible = selection.loc[tied_mask].copy()
    eligible["_efficacy_sort"] = eligible["efficacy_ratio"].fillna(float("-inf"))
    best_index = eligible.sort_values("_efficacy_sort", ascending=False).index[0]
    selection["selected"] = False
    selection.loc[best_index, "selected"] = True
    selection["selection_reason"] = ""
    selection.loc[best_index, "selection_reason"] = selection_reason

    selection = selection.sort_values(
        ["selected", "detection_auc", "efficacy_ratio"],
        ascending=[False, True, False],
    ).reset_index(drop=True)
    selection_path = output_paths["metrics"] / f"checkpoint_selection_{model_name}_{seed}.csv"
    selection.to_csv(selection_path, index=False)
    logger.info("Checkpoint selection table for %s seed=%s", model_name, seed)
    for _, row in selection.iterrows():
        logger.info(
            "  epoch=%s detection=%.6f efficacy=%.6f real_auc=%.6f synthetic_auc=%.6f selected=%s",
            int(row["epoch"]),
            row["detection_auc"],
            row["efficacy_ratio"],
            row["real_auc"],
            row["synthetic_auc"],
            row["selected"],
        )

    best_path = Path(selection.loc[selection["selected"], "checkpoint_path"].iloc[0])
    best_checkpoint = torch.load(best_path, map_location=next(generator.parameters()).device)
    generator.load_state_dict(best_checkpoint["generator_state_dict"])
    trained["best_checkpoint_path"] = best_path
    selected_row = selection.loc[selection["selected"]].iloc[0]
    logger.info(
        "Selected best %s checkpoint for seed=%s: epoch=%s detection_auc=%.4f efficacy=%.4f",
        model_name,
        seed,
        int(selected_row["epoch"]),
        float(selected_row["detection_auc"]),
        float(selected_row["efficacy_ratio"]),
    )
    return best_path


def main() -> None:
    """Run the full assignment pipeline."""

    args = parse_args()
    config = _update_config_from_args(args)
    output_paths = ensure_output_dirs(config.output_dir)
    logger = configure_logger("run_all", output_paths["logs"] / "run_all.log")

    logger.info("Assignment 4 Adult GAN pipeline starting")
    if config.smoke_test:
        logger.info("SMOKE TEST MODE ENABLED")
    if args.debug_eval:
        logger.info("DEBUG EVAL MODE ENABLED: seed 42, GAN-only diagnostics")

    log_dict(
        logger,
        "Configuration",
        {
            "data_path": config.data_path,
            "output_dir": config.output_dir,
            "seeds": config.seeds,
            "epochs": config.effective_epochs(),
            "batch_size": config.batch_size,
            "categorical_strategy": config.categorical_strategy,
        },
    )

    df = load_adult_arff(config.data_path)
    fixed_categories = parse_arff_header_categories(config.data_path)
    logger.info("Loaded dataset with %s rows and %s columns", len(df), len(df.columns))
    logger.info(
        "Loaded fixed ARFF categories for %s nominal attributes",
        len(fixed_categories),
    )
    if config.smoke_test:
        df = make_smoke_subset(df, config.target_column, config.smoke_rows, config.seeds[0])
        logger.info("Smoke subset has %s rows", len(df))

    seeds = config.seeds[:1] if config.smoke_test else config.seeds
    summary_rows: list[dict[str, Any]] = []
    categorical_summaries: list[pd.DataFrame] = []
    mode_summaries: list[pd.DataFrame] = []
    open_ended_summaries: list[pd.DataFrame] = []
    input_dim_rows: list[dict[str, Any]] = []

    for seed in seeds:
        set_seed(seed)
        seed_logger = configure_logger(
            f"run_seed_{seed}",
            output_paths["logs"] / f"run_seed_{seed}.log",
        )
        seed_logger.info("Starting seed %s", seed)

        train_df, test_df = make_train_test_split(df, config.target_column, seed)
        split_df = split_summary(df, train_df, test_df, config.target_column, seed)
        split_path = output_paths["metrics"] / f"split_summary_seed_{seed}.csv"
        split_df.to_csv(split_path, index=False)
        seed_logger.info("Saved split summary to %s", split_path)

        preprocessor = AdultPreprocessor(config.target_column, fixed_categories=fixed_categories)
        X_train, y_train = preprocessor.fit_transform(train_df)
        X_test, y_test = preprocessor.transform(test_df)
        metadata = preprocessor.metadata
        save_metadata_readme(metadata, output_paths["metrics"] / f"metadata_seed_{seed}.json")
        input_dim_rows.append({"seed": seed, "input_dim": metadata["input_dim"]})

        joint_metadata = make_joint_metadata(metadata)
        X_joint_train = append_label_one_hot(X_train, y_train, metadata)
        real_train_df = preprocessor.inverse_transform(X_train, y_train)

        seed_logger.info("Train rows=%s Test rows=%s Input dim=%s", len(X_train), len(X_test), metadata["input_dim"])
        seed_logger.info("Label distribution train=%s", dict(pd.Series(y_train).value_counts(normalize=True)))

        gan_result = train_gan(
            X_joint_train,
            joint_metadata,
            config,
            seed,
            output_paths,
            seed_logger,
            model_name="gan",
            categorical_strategy=config.categorical_strategy,
        )
        _select_best_checkpoint(
            gan_result,
            "gan",
            preprocessor,
            real_train_df,
            X_train,
            y_train,
            X_test,
            y_test,
            metadata,
            joint_metadata,
            config,
            seed,
            output_paths,
            seed_logger,
        )
        X_gan, y_gan, _ = generate_gan_features_and_labels(
            gan_result["generator"],
            len(X_train),
            joint_metadata,
            metadata,
            config,
            seed + 11,
        )
        gan_df = preprocessor.inverse_transform(X_gan, y_gan)
        X_gan_norm, y_gan_norm = preprocessor.transform(gan_df)
        save_synthetic_outputs(
            gan_df,
            X_gan_norm,
            y_gan_norm,
            output_paths["synthetic_data"],
            "gan",
            seed,
        )
        gan_summary = _run_main_model_evaluation(
            "gan",
            preprocessor,
            X_train,
            y_train,
            X_test,
            y_test,
            X_gan_norm,
            y_gan_norm,
            real_train_df,
            gan_df,
            metadata,
            config,
            seed,
            output_paths,
            seed_logger,
        )
        summary_rows.append(gan_summary)

        if args.debug_eval:
            run_summary = {
                "seed": seed,
                "mode": "debug_eval",
                "train_size": len(X_train),
                "test_size": len(X_test),
                "input_dim": metadata["input_dim"],
                "gan_synthetic_rows": len(X_gan_norm),
                "cgan_synthetic_rows": 0,
            }
            save_json(run_summary, output_paths["logs"] / f"run_seed_{seed}.json")
            seed_logger.info(
                "DEBUG EVAL MODE complete for seed=%s; stopping before cGAN and auxiliary experiments.",
                seed,
            )
            continue

        cgan_result = train_cgan(
            X_train,
            y_train,
            metadata,
            config,
            seed,
            output_paths,
            seed_logger,
            model_name="cgan",
            categorical_strategy=config.categorical_strategy,
        )
        requested_labels = labels_matching_distribution(
            y_train,
            len(y_train),
            metadata["num_classes"],
            seed + 22,
        )
        _select_best_checkpoint(
            cgan_result,
            "cgan",
            preprocessor,
            real_train_df,
            X_train,
            y_train,
            X_test,
            y_test,
            metadata,
            joint_metadata,
            config,
            seed,
            output_paths,
            seed_logger,
            requested_labels=requested_labels,
        )
        X_cgan, y_cgan = generate_cgan_encoded(
            cgan_result["generator"],
            requested_labels,
            config,
            metadata,
            seed + 33,
            hard=True,
        )
        cgan_df = preprocessor.inverse_transform(X_cgan, y_cgan)
        X_cgan_norm, y_cgan_norm = preprocessor.transform(cgan_df)
        save_synthetic_outputs(
            cgan_df,
            X_cgan_norm,
            y_cgan_norm,
            output_paths["synthetic_data"],
            "cgan",
            seed,
        )
        cgan_summary = _run_main_model_evaluation(
            "cgan",
            preprocessor,
            X_train,
            y_train,
            X_test,
            y_test,
            X_cgan_norm,
            y_cgan_norm,
            real_train_df,
            cgan_df,
            metadata,
            config,
            seed,
            output_paths,
            seed_logger,
        )
        summary_rows.append(cgan_summary)

        run_summary = {
            "seed": seed,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "input_dim": metadata["input_dim"],
            "gan_synthetic_rows": len(X_gan_norm),
            "cgan_synthetic_rows": len(X_cgan_norm),
        }
        save_json(run_summary, output_paths["logs"] / f"run_seed_{seed}.json")

        if seed == seeds[0] and not args.skip_auxiliary:
            categorical_summaries.append(
                run_categorical_strategy_experiment(
                    X_joint_train,
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    real_train_df,
                    preprocessor,
                    metadata,
                    joint_metadata,
                    config,
                    seed,
                    output_paths,
                    seed_logger,
                )
            )
            mode_summaries.append(
                run_mode_collapse_experiment(
                    X_joint_train,
                    real_train_df,
                    preprocessor,
                    metadata,
                    joint_metadata,
                    config,
                    seed,
                    output_paths,
                    seed_logger,
                )
            )
            open_ended_summaries.append(
                run_open_ended_experiment(
                    X_joint_train,
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    real_train_df,
                    preprocessor,
                    metadata,
                    joint_metadata,
                    config,
                    seed,
                    output_paths,
                    seed_logger,
                )
            )

    _save_final_summaries(
        summary_rows,
        output_paths,
        categorical_summaries,
        mode_summaries,
        open_ended_summaries,
    )
    input_dim_df = pd.DataFrame(input_dim_rows)
    input_dim_df.to_csv(output_paths["metrics"] / "input_dim_by_seed.csv", index=False)
    if not input_dim_df.empty and input_dim_df["input_dim"].nunique() != 1:
        raise RuntimeError(
            "Fixed ARFF categories failed: input_dim differs across seeds. "
            f"Observed: {input_dim_rows}"
        )
    logger.info("Pipeline complete. Outputs saved under %s", config.output_dir)


if __name__ == "__main__":
    main()
