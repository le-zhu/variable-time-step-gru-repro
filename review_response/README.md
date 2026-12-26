# Supplementary Analyses

This folder contains the scripts that recompute the supplementary tables and diagnostic checks (using the same physical N87 cache and released checkpoints):

- **Table R1** (fixed seed-42 `lr3` vs. per-seed validation-selected `lr3` across five training seeds):
  ```powershell
  python -m review_response.reproduce_table_r1_fixed_lr3 --cache-dir data/caches/N87
  ```
- **Table R2** (five-seed N87 complete-sequence Training [10,095 sequences] vs. Held-out Test [1,261 sequences] unknown-suffix errors across all 11 model variants):
  ```powershell
  python -m review_response.reproduce_table_r2_train_test --cache-dir data/caches/N87
  ```
- **Table R3** (five-seed attribution across all 1,261 N87 sequences and the 80 kHz and 50 kHz subsets):
  ```powershell
  python -m review_response.reproduce_table_r3_lowfreq --cache-dir data/caches/N87
  ```
- **Table R5 and ODE-RNN solver checks** (`RateGRU-HC` vs. adaptive Dopri5 `ODE-RNN` vs. 1-step explicit Euler `ODE-RNN`, plus Dopri5 tight-tolerance and common-instant validation diagnostics):
  ```powershell
  python -m review_response.reproduce_table_r5_ode_checks --cache-dir data/caches/N87 --run-validation-checks
  ```
- **Warmup-length sensitivity** (Section VI-B; warmup lengths `{0, 1, 10, 50, 100, 500, 1000}` scored over the common 16 MHz suffix starting at `H[1000]`):
  ```powershell
  python -m review_response.reproduce_warmup_sensitivity --cache-dir data/caches/N87
  ```
