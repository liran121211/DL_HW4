# Assignment 4: GANs on Adult Tabular Data

This project implements a full PyTorch pipeline for Deep Learning Assignment 4:
training a standard GAN and a conditional GAN on the Adult ARFF dataset, then
evaluating synthetic tabular data with detection, efficacy, distribution,
correlation, categorical entropy, mode-collapse, and open-ended modification
experiments.

## Project Layout

```text
assignment4_gan_adult/
  data/adult.arff
  src/
  outputs/
    logs/
    plots/
    metrics/
    synthetic_data/
    checkpoints/
  Assignment4_GAN_Adult.ipynb
  README.md
  requirements.txt
```

## Install Dependencies

Create or activate a Python environment, then run:

```bash
pip install -r requirements.txt
```

The required packages are `numpy`, `pandas`, `scipy`, `scikit-learn`,
`matplotlib`, `torch`, and `tqdm`.

## Dataset

The Adult dataset should be placed at:

```text
data/adult.arff
```

This repository already includes a copy from the workspace root.

## Run the Full Pipeline

From inside `assignment4_gan_adult/`:

```bash
python -m src.run_all --data_path data/adult.arff --epochs 100
```

The full run uses three stratified seeds by default:

```text
42, 123, 2026
```

It trains the main GAN and cGAN on each seed, then runs the categorical,
mode-collapse, and open-ended experiments on the first seed.

## Quick Smoke Test

Use this to confirm that the full pipeline works without waiting for the full
experiment:

```bash
python -m src.run_all --data_path data/adult.arff --epochs 5 --smoke_test
```

Smoke test mode uses a small stratified subset, one seed, fewer epochs, and
fewer Random Forest trees. The logs clearly include:

```text
SMOKE TEST MODE ENABLED
```

## Evaluation Debug Mode

Use this when detection AUC is suspicious or when you want to test the
decode/re-encode evaluation path quickly:

```bash
python -m src.run_all --data_path data/adult.arff --debug_eval --epochs 20
```

This runs seed 42, trains/evaluates only the GAN, writes the detection,
zero-variance, category-frequency, and plot diagnostics, then stops before cGAN
and auxiliary experiments.

## Optional Main-Only Run

To skip the auxiliary categorical, mode-collapse, and open-ended sections:

```bash
python -m src.run_all --data_path data/adult.arff --epochs 20 --skip_auxiliary
```

## Important Output Files

Split summaries:

```text
outputs/metrics/split_summary_seed_<seed>.csv
```

Synthetic datasets:

```text
outputs/synthetic_data/gan_synthetic_seed_<seed>.csv
outputs/synthetic_data/cgan_synthetic_seed_<seed>.csv
outputs/synthetic_data/*_synthetic_encoded_seed_<seed>.npy
```

Detection and efficacy metrics:

```text
outputs/metrics/detection_seed_<seed>_<model>.csv
outputs/metrics/efficacy_seed_<seed>_<model>.csv
outputs/metrics/detection_feature_importance_<model>_<seed>.csv
outputs/metrics/checkpoint_selection_<model>_<seed>.csv
outputs/metrics/zero_variance_columns_<model>_<seed>.csv
outputs/metrics/category_frequency_comparison_<model>_<seed>.csv
```

Distribution and correlation plots:

```text
outputs/plots/hist_<feature>_<model>_seed_<seed>.png
outputs/plots/bar_<feature>_<model>_seed_<seed>.png
outputs/plots/corr_real_<model>_seed_<seed>.png
outputs/plots/corr_synthetic_<model>_seed_<seed>.png
outputs/plots/corr_diff_<model>_seed_<seed>.png
```

Categorical strategy experiment:

```text
outputs/metrics/categorical_entropy_softmax_seed_<seed>.csv
outputs/metrics/categorical_entropy_gumbel_seed_<seed>.csv
outputs/metrics/final_categorical_strategy_summary.csv
```

Mode collapse experiment:

```text
outputs/metrics/mode_collapse_baseline_seed_<seed>.csv
outputs/metrics/mode_collapse_induced_seed_<seed>.csv
outputs/metrics/mode_collapse_mitigated_seed_<seed>.csv
outputs/metrics/mode_collapse_comparison_seed_<seed>.csv
outputs/metrics/final_mode_collapse_summary.csv
```

Open-ended experiment:

```text
outputs/metrics/open_ended_comparison_seed_<seed>.csv
outputs/metrics/final_open_ended_summary.csv
```

This compares a baseline GAN with a feature-matching GAN using detection AUC,
efficacy ratio, continuous variance ratio, and categorical coverage ratio.

Final consolidated tables:

```text
outputs/metrics/final_detection_summary.csv
outputs/metrics/final_efficacy_summary.csv
outputs/metrics/final_gan_cgan_summary.csv
outputs/metrics/final_average_over_seeds.csv
```

Logs:

```text
outputs/logs/run_all.log
outputs/logs/run_seed_<seed>.log
outputs/logs/gan_seed_<seed>.json
outputs/logs/cgan_seed_<seed>.json
```

## Notes for the Report

Detection AUC is better when it is closer to `0.5`, because the Random Forest
has trouble distinguishing real from synthetic data.

Efficacy is the ratio:

```text
AUC(Random Forest trained on synthetic) / AUC(Random Forest trained on real)
```

A value close to `1.0` means the synthetic data preserves useful downstream
classification signal.

Categorical generator outputs are handled with differentiable softmax or
straight-through Gumbel-Softmax. The code intentionally does not use argmax in
the training path because argmax blocks gradients from the discriminator back to
the generator.

For evaluation, generated samples are decoded to hard tabular values and then
re-encoded with the same fitted preprocessing pipeline as real data. This avoids
comparing real hard one-hot vectors against synthetic soft probabilities.
