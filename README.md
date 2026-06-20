# GAN & Conditional GAN on the Adult Census Dataset

A PyTorch pipeline that trains a standard GAN and a class-conditional GAN
(cGAN) to synthesize tabular records from the UCI **Adult** ("Census Income")
dataset, then puts the synthetic data through a full evaluation suite:
real-vs-synthetic detection, downstream classification efficacy, marginal and
correlation fidelity, categorical-encoding strategy comparison, mode-collapse
induction/diagnosis/mitigation, and an open-ended feature-matching
modification.

Everything runs from a single entry point, `python -m src.run_all`, and
produces CSV metrics, PNG plots, model checkpoints, and synthetic datasets
under `outputs/`.

## Contents

- [Project Layout](#project-layout)
- [Setup](#setup)
- [Dataset](#dataset)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [What the Pipeline Does](#what-the-pipeline-does)
- [Experiments](#experiments)
- [Output Reference](#output-reference)
- [Notes for the Report](#notes-for-the-report)

## Project Layout

```text
DL_HW4/
  data/
    adult.arff              # input dataset (ARFF format)
  src/
    config.py               # ExperimentConfig dataclass: all tunable defaults
    data_loader.py           # ARFF loading, stratified splits, smoke subsets
    preprocessing.py         # AdultPreprocessor: scaling, one-hot, decode/encode
    models.py                 # Generator/Discriminator MLPs, categorical head
    losses.py                  # BCE, label smoothing, feature-matching loss
    train_gan.py                # unconditional GAN training loop
    train_cgan.py                 # conditional GAN training loop
    generation.py                  # sampling from a trained generator
    evaluation.py                   # detection AUC, efficacy, validation checks
    visualization.py                 # loss curves, histograms, bars, correlations
    categorical_experiments.py        # softmax vs. Gumbel-Softmax comparison
    mode_collapse.py                   # induce / diagnose / mitigate experiment
    open_ended.py                       # baseline vs. feature-matching GAN
    utils.py                              # logging, seeding, device selection
    run_all.py                             # CLI entry point / orchestrator
  outputs/
    logs/ plots/ metrics/ synthetic_data/ checkpoints/
  README.md
  requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`,
`torch`, `tqdm`.

## Dataset

Place the dataset at:

```text
data/adult.arff
```

`data_loader.py` reads the ARFF header directly to fix the one-hot category
set for every nominal attribute, so encoded dimensionality stays identical
across random seeds even if a rare category is absent from a given split.

## Quick Start

Run the full experiment suite (three seeds, GAN + cGAN + all auxiliary
experiments):

```bash
python -m src.run_all --data_path data/adult.arff --epochs 100
```

Fast end-to-end smoke test (small stratified subset, one seed, few epochs):

```bash
python -m src.run_all --data_path data/adult.arff --epochs 5 --smoke_test
```

Logs clearly mark this mode:

```text
SMOKE TEST MODE ENABLED
```

Run only the main GAN/cGAN training and evaluation, skipping the categorical,
mode-collapse, and open-ended experiments:

```bash
python -m src.run_all --data_path data/adult.arff --epochs 20 --skip_auxiliary
```

Debug the evaluation path in isolation (seed 42, GAN only, stops before cGAN
and auxiliary experiments — useful when detection AUC looks suspicious):

```bash
python -m src.run_all --data_path data/adult.arff --debug_eval --epochs 20
```

## CLI Reference

| Flag | Default | Description |
| --- | --- | --- |
| `--data_path` | `data/adult.arff` | Path to the ARFF dataset. |
| `--output_dir` | `outputs/` | Root directory for logs, metrics, plots, checkpoints, synthetic data. |
| `--epochs` | config default (`100`) | Epochs for the main GAN/cGAN training. |
| `--batch_size` | config default (`256`) | Training batch size. |
| `--rf_estimators` | config default (`120`) | Trees in the Random Forest used for detection/efficacy. |
| `--smoke_test` | off | Small stratified subset, one seed, fewer epochs/trees, for a fast sanity run. |
| `--debug_eval` | off | Seed 42, GAN-only, stops before cGAN/auxiliary experiments. |
| `--skip_auxiliary` | off | Skip the categorical, mode-collapse, and open-ended experiments. |

Seeds (`42, 123, 2026`), hidden-layer sizes, learning rates, Gumbel-Softmax
temperature schedule, label smoothing, instance noise, and per-experiment
epoch counts are all set in `ExperimentConfig` (`src/config.py`) and can be
edited there for finer control than the CLI exposes.

## What the Pipeline Does

For each seed in `config.seeds`:

1. **Load & split** — read the ARFF file, take a stratified train/test split
   on `income`, optionally subsample for smoke tests.
2. **Preprocess** — `AdultPreprocessor` standardizes continuous columns and
   one-hot encodes categorical columns using the fixed ARFF-header category
   set; it also exposes an `inverse_transform` to decode generated rows back
   to human-readable tabular form.
3. **Train the GAN** — an MLP generator produces encoded rows from noise; a
   matching MLP discriminator scores real vs. fake. Categorical blocks of the
   generator output go through Gumbel-Softmax (default) or plain softmax
   instead of argmax, since argmax has no gradient back to the generator.
4. **Train the cGAN** — the same architecture, conditioned on a one-hot
   `income` label fed to both generator and discriminator.
5. **Generate & decode** — sample encoded rows, decode them to hard tabular
   values with the fitted preprocessor, then re-encode with the same pipeline
   used for real data, so evaluation never compares real one-hot vectors
   against synthetic soft probabilities.
6. **Evaluate** — Random Forest detection AUC (can a classifier tell real from
   synthetic apart?), downstream classification efficacy ratio, marginal
   distribution and correlation-matrix comparisons, and diagnostic checks for
   zero-variance columns and category-frequency drift.
7. **Run auxiliary experiments** (first seed only, unless `--skip_auxiliary`):
   categorical strategy comparison, mode-collapse induction/mitigation, and
   the open-ended feature-matching modification.
8. **Aggregate** — consolidated CSVs across all seeds/models for the final
   report.

## Experiments

### Categorical encoding strategy (`categorical_experiments.py`)

Compares **softmax** vs. **straight-through Gumbel-Softmax** as the
generator's categorical output head, measuring per-feature entropy
(real vs. generated), detection AUC, and efficacy for each strategy.

### Mode collapse: induce, diagnose, mitigate (`mode_collapse.py`)

Three controlled runs on the same data/seed, compared head-to-head:

- **Baseline** — default generator/discriminator capacity.
- **Induced collapse** — a deliberately under-capacity generator
  (`hidden_dims=(16,)`) against an over-capacity discriminator
  (`hidden_dims=(256, 256)`) trained `d_steps=5` times per generator step,
  which starves the generator and drives down output diversity.
- **Mitigated** — the same induced-collapse architecture plus a
  feature-matching loss term (`feature_matching=True`), which trains the
  generator to match the discriminator's hidden-feature statistics instead of
  only chasing the decision boundary.

Diagnosis is quantitative, via `compute_collapse_indicators`:
continuous-variance ratio (synthetic/real variance per numeric column),
categorical coverage ratio (unique category combinations across
`workclass`, `education`, `occupation`, `marital-status`, `sex`, `income`),
and synthetic duplicate-row ratio. Results and loss curves for all three
settings are saved for direct comparison.

Run it as part of the full pipeline (it executes automatically on the first
seed unless `--skip_auxiliary` is passed):

```bash
python -m src.run_all --data_path data/adult.arff --epochs 100
```

or with the smoke test for a quick look:

```bash
python -m src.run_all --data_path data/adult.arff --epochs 5 --smoke_test
```

### Open-ended modification: feature matching (`open_ended.py`)

A second, independently-evaluated comparison of a baseline GAN against a
feature-matching GAN, scored with the same detection AUC, efficacy ratio,
continuous variance ratio, and categorical coverage ratio used elsewhere, to
test whether feature matching trades off detectability against diversity.

## Output Reference

All paths are relative to `outputs/`.

**Per-seed core results**

```text
metrics/split_summary_seed_<seed>.csv
metrics/detection_seed_<seed>_<model>.csv
metrics/efficacy_seed_<seed>_<model>.csv
metrics/detection_feature_importance_<model>_<seed>.csv
metrics/checkpoint_selection_<model>_<seed>.csv
metrics/zero_variance_columns_<model>_<seed>.csv
metrics/category_frequency_comparison_<model>_<seed>.csv
synthetic_data/<model>_synthetic_seed_<seed>.csv
synthetic_data/<model>_synthetic_encoded_seed_<seed>.npy
```

**Distribution and correlation plots**

```text
plots/hist_<feature>_<model>_seed_<seed>.png
plots/bar_<feature>_<model>_seed_<seed>.png
plots/corr_real_<model>_seed_<seed>.png
plots/corr_synthetic_<model>_seed_<seed>.png
plots/corr_diff_<model>_seed_<seed>.png
```

**Categorical strategy experiment**

```text
metrics/categorical_entropy_softmax_seed_<seed>.csv
metrics/categorical_entropy_gumbel_seed_<seed>.csv
metrics/final_categorical_strategy_summary.csv
```

**Mode collapse experiment**

```text
metrics/mode_collapse_baseline_seed_<seed>.csv
metrics/mode_collapse_induced_seed_<seed>.csv
metrics/mode_collapse_mitigated_seed_<seed>.csv
metrics/mode_collapse_comparison_seed_<seed>.csv
metrics/final_mode_collapse_summary.csv
plots/mode_collapse_losses_seed_<seed>.png
plots/mode_collapse_mitigation_losses_seed_<seed>.png
```

**Open-ended experiment**

```text
metrics/open_ended_comparison_seed_<seed>.csv
metrics/final_open_ended_summary.csv
```

**Final consolidated tables (across all seeds/models)**

```text
metrics/final_detection_summary.csv
metrics/final_efficacy_summary.csv
metrics/final_gan_cgan_summary.csv
metrics/final_average_over_seeds.csv
```

**Logs and checkpoints**

```text
logs/run_all.log
logs/run_seed_<seed>.log
logs/gan_seed_<seed>.json
logs/cgan_seed_<seed>.json
checkpoints/<model>_seed_<seed>.pt
checkpoints/<model>_seed_<seed>_epoch_<NNNN>.pt
```

## Notes for the Report

- **Detection AUC** is better when closer to `0.5`: the Random Forest
  struggles to tell real and synthetic rows apart.
- **Efficacy ratio** is
  `AUC(Random Forest trained on synthetic) / AUC(Random Forest trained on real)`,
  evaluated on a held-out real test set. A value close to `1.0` means the
  synthetic data preserves the downstream classification signal.
- Categorical generator outputs intentionally avoid argmax in the training
  path (softmax or straight-through Gumbel-Softmax instead), because argmax
  blocks gradients from the discriminator back to the generator.
- Generated samples are decoded to hard tabular values and re-encoded with the
  same fitted preprocessing pipeline as real data before evaluation, to avoid
  comparing real hard one-hot vectors against synthetic soft probabilities.
