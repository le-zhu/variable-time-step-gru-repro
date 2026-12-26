# Expected Raw Data Layout

No measurement data is redistributed in this repository. All experiments use the public MagNetX transient hysteresis dataset (dataset paper: Kwon et al., IEEE APEC 2025, `doi:10.1109/APEC48143.2025.10977252`) and the official MagNet Challenge 2 final test suite (public data entry point: <https://github.com/minjiechen/magnetchallenge-2>).

## 1. Ten MagNetX Soft Ferrites (`N87`, `N49`, `3C94`, `3E6`, `78`, `3F4`, `77`, `N30`, `N27`, `3C90`)

Place the raw CSV triples of each material in one directory:

```text
data/raw/N87/
  N87_1_B.csv
  N87_1_H.csv
  N87_1_T.csv
  N87_2_B.csv
  ...
```

Each row of `*_B.csv` and `*_H.csv` is one 16 MHz waveform (`B` in T, `H` in A/m); the matching row of `*_T.csv` gives the constant temperature in °C. Build the immutable physical cache (`bh.f32`, `index.npz`, `manifest.json`) with:

```powershell
python -m scripts.prepare_data --material N87 --input-dir data/raw/N87 --output-dir data/caches/N87
```

`prepare_data` partitions sequences at the sequence level into 80% training, 10% validation, and 10% held-out testing using fixed split seed `42` (decoupled from the five training seeds `42`-`46`) and computes normalization statistics exclusively from the training split.

## 2. Official MagNet Challenge 2 Test Materials (`A`-`E`)

For each anonymized official material (`A` = `3C92`, `B` = `3C95`, `C` = `FEC007`, `D` = `FEC014`, `E` = `T37`):

- **Training waveforms** (`<Material>_*_B/H/T.csv`): converted with `python -m scripts.prepare_data --material B --input-dir "data/raw/Material B" --output-dir data/caches/B`. On Materials `B`-`E`, `prepare_data` automatically scans all 1000-point official test flux windows (`4e-6 T` tolerance and matching temperature) and excludes any overlapping parent sequence from the train/validation/test splits. On Material `A` (105 sequences across 7 frequency groups), `prepare_data` holds out 2 sequences per frequency group for validation (91 training / 14 validation).
- **Official test evaluation** (`scripts/reproduce_table7.py`): accepts either the official HDF5 files (`<Material>_Testing_Padded.h5` and `<Material>_Testing_True.h5`) or the CSV equivalents (`<Material>_True_B_seq.csv`, `<Material>_Padded_H_seq.csv`, `<Material>_True_T.csv`, `H_A_per_m.csv` / `<Material>_True_H_seq.csv`, and `True_Loss.csv`). Use the updated Material `C` final test files from the official `magnetchallenge-2` repository. If padded test inputs and ground-truth target files are stored in separate directories, pass `--ground-truth-root` explicitly:

```powershell
python -m scripts.reproduce_table7 `
  --official-data-root data/raw/mc2_inputs `
  --ground-truth-root data/raw/mc2_ground_truth
```
