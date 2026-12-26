# Variable-Time-Step GRU for Transient Magnetic Hysteresis Modeling

> Reproducibility package for the manuscript *Variable-Time-Step GRU for Transient Magnetic Hysteresis Modeling*.

## Overview

This repository provides the model implementations, the released five-seed model weights, archived hyperparameter-search logs, multi-backend evaluation and single-core latency benchmarking scripts, and generators for all ten manuscript figures. Raw measurement data and external third-party baseline weights are not redistributed.

| Manuscript name | Variant tag | Parameters | Dot-product MACs / point |
| --- | --- | ---: | ---: |
| `RateGRU-HC` | `hardcut` | 15,873 | 15,632 |
| `RateGRU-GE` | `globalexp` | 15,873 | 15,632 |
| `RateGRU-EC` | `expcap` | 15,873 | 15,632 |
| `DtScaledGRU` | `dtscaled` | 15,873 | 15,632 |
| `DtInputGRU` | `dtinput` | 16,065 | 15,824 |
| `ODE-RNN` | `ode` | 15,873 | 9,223 + 6,392 × NFE |
| `FixedGRU` | `fixed` | 15,873 | 15,632 |
| `FixedGRU-Dur` | `duration` | 15,873 | 15,632 |
| `RateGRU-HC-32` | `hc32` | 5,153 | 5,008 |
| `RateGRU-HC-NF` | `hc_nf` | 15,681 | 15,440 |
| `RateGRU-HC-Orig` | `hc_original` | 15,873 | 15,632 |

Version 2.0.0 expands the released weights, evaluation entry points, figure generators, and supplementary analysis scripts to cover five independent training seeds across N87, ten MagNetX soft ferrites, and official MagNet Challenge 2 test materials B-E (plus five Stage-3 fine-tuning seeds on small-sample Material A), together with the matched-duration `FixedGRU-Dur` and continuous-time `ODE-RNN` comparisons.

## Repository layout

```text
rategru/          portable inference models, physical cache loader, features, and metrics
training/         CUDA-only FP32 fused recurrent training kernels and three-stage trainer
benchmarks/       optional single-core FP32 JAX CPU latency benchmarks (Tables III, VII, VIII)
scripts/          command entry points: data preparation, checkpoint verification, Tables II-VII, training
figures/          generators for all ten manuscript figures (8 pt native print dimensions)
checkpoints/      released five-seed pure state_dict weights, run configurations, and SHA-256 manifest
sweep_logs/       archived per-branch training and validation-selection logs across the 13-point lr3 grid
review_response/  supplementary analysis scripts (Tables R1-R3, R5, and warmup sensitivity)
data/             expected raw MagNetX and MagNet Challenge 2 file layout documentation
tests/            automated verification tests (checksums, strict loading, forward parity, log hygiene)
```

## Execution backends: inference vs. training

- **Inference, evaluation, and plotting (`rategru/`, `scripts/`, `figures/`, `benchmarks/`)**:
  All accuracy evaluations and figure generators run out of the box in standard PyTorch (`--backend pytorch`) on **CPU or CUDA GPU** across Windows, Linux, and macOS without compiling custom C++/CUDA extensions. On machines with an NVIDIA GPU, passing `--backend cuda_fused` optionally accelerates large batch rollouts using the fused CUDA rollout kernels, and `benchmarks/` provides the single-core FP32 JAX/XLA latency harness used for Tables III, VII, and VIII.
- **Training (`training/`, `scripts/train_experiment.py`)**:
  Retraining uses custom FP32 fused CUDA kernels (`cell.cu`, `ode_flow.cu`, `ode_reverse.cu`, `ode_euler.cu`) to accelerate multi-seed recurrent backpropagation while implementing the same FP32 recurrent equations. Retraining therefore requires an **NVIDIA CUDA GPU** (compiled automatically via PyTorch's bundled NVRTC on Windows or `nvcc` on Linux).

## Quick verification (no dataset required)

```powershell
python -m pip install -r requirements.txt
python -m scripts.verify_checkpoints
python -m pytest -q
```

These commands verify the SHA-256 checksums, `run_config.json` metadata, parameter counts, and strict PyTorch `state_dict` loading of all 269 released checkpoints (245 manuscript checkpoints across five seeds plus 24 supplementary checkpoints), and check the sweep manifest and branch counts in `sweep_logs/`.

## Prepare physical data caches

Download the public MagNetX and MagNet Challenge 2 CSV/HDF5 releases via the official benchmark repository (<https://github.com/minjiechen/magnetchallenge-2>; MagNetX dataset paper: `doi:10.1109/APEC48143.2025.10977252`); see `data/README.md` for directory layout details. Build an immutable physical cache once per material:

```powershell
python -m scripts.prepare_data --material N87 --input-dir data/raw/N87 --output-dir data/caches/N87
```

## Recompute manuscript tables

Every command below evaluates the released five-seed checkpoints without retraining (`--backend auto` selects fused CUDA when available on a GPU and portable PyTorch otherwise; pass `--backend pytorch --device cpu` to force pure CPU execution):

```powershell
# Table II: N87 Validation, 16 MHz Test, and Resampled Test errors (RMS-slope and Max-step)
python -m scripts.reproduce_table2 --cache-dir data/caches/N87

# Table III (errors): N87 80 and 50 kHz uniform downsampling (1x to 32x)
python -m scripts.reproduce_table3 --cache-dir data/caches/N87

# Table IV: N87 per-frequency 1x, resampled rx, and 1-r random nonuniform grids
python -m scripts.reproduce_table4 --cache-dir data/caches/N87

# Table V: Ten MagNetX soft ferrites x three RateGRU limiters (five seeds each)
python -m scripts.reproduce_table5 --cache-root data/caches

# Table VI: N87 training-grid, physical-duration, and structural ablations
python -m scripts.reproduce_table6 --cache-dir data/caches/N87

# Table VII (RateGRU-HC errors): Official MagNet Challenge 2 Materials A-E (SRE and NERE)
python -m scripts.reproduce_table7 --official-data-root data/raw/mc2
```

For the single-core FP32 CPU latency columns in Tables III, VII (`RateGRU-HC`), and VIII, see `benchmarks/README.md`. For the supplementary tables and diagnostics (Tables R1, R2, R3, R5, and warmup sensitivity), see `review_response/README.md`.

## Generate manuscript figures

Five figures require no dataset:

```powershell
# Figs. 2, 3, 4, 5, and 6
python -m figures.generate_schematics
```

The remaining five figures read the N87 physical cache and released checkpoints:

```powershell
# Fig. 1: Transient B-H prediction task overview
python -m figures.plot_fig1_task_overview --cache-dir data/caches/N87

# Figs. 7, 8, and 10: Representative uniform (16x/32x), random nonuniform (1-9), and initial-sync waveforms
python -m figures.plot_fig7_8_10_waveforms --cache-dir data/caches/N87

# Fig. 9: Five-seed N87 50 kHz update-coefficient diagnostics across 1..30x downsampling
python -m figures.plot_fig9_update_diagnostics --cache-dir data/caches/N87
```

All generated vector PDFs are written to `figures/output/`.

## Retrain a configuration (CUDA GPU required)

```powershell
python -m scripts.train_experiment `
  --cache-dir data/caches/N87 `
  --output-dir runs/n87_rategru_hc_seed42 `
  --variant hardcut `
  --scheme SS `
  --seed 42
```

See `training/README.md` for single-`lr3` and Stage-3 transfer options.

## Statistical conventions

- On the ten MagNetX materials and official Materials B-E, sequence-level splits use `numpy.random.default_rng(42)` (80% train / 10% validation / 10% held-out test), decoupled from training seeds `{42, 43, 44, 45, 46}`; small-sample Material A holds out 2 validation sequences per frequency group (91 train / 14 validation).
- Held-out test sequence error is the relative RMS error of physical $H(t)$ in A/m over the unknown suffix ($c_k \ge 100$ in Tables II-VI, or following the official prefix lengths in Table VII); 95th percentiles (`P95`) use the Hazen quantile convention (`method="hazen"`), and five-seed `mean ± SD` entries use the unbiased sample standard deviation (`ddof=1`).
- Small numerical differences may occur across hardware platforms and inference backends due to floating-point arithmetic order. These differences can be amplified during long closed-loop autoregressive rollouts, particularly under coarse-grid ($16\times$/$32\times$) extrapolation.

## License and contact

Released under the MIT License (`LICENSE`).

Corresponding author: Yenan Chen (`yenanc@zju.edu.cn`), College of Electrical Engineering, Zhejiang University, Hangzhou 310027, China.
