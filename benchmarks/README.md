# Single-Core CPU Latency Benchmarks

These optional scripts reproduce the single-core FP32 CPU inference latency measurements reported in Tables III, VII (`RateGRU-HC`), and VIII of the manuscript (and supplementary Table R5).

## Additional dependency

Install JAX on CPU (`jax` and `jaxlib`):

```powershell
python -m pip install jax jaxlib
```

Each script pins execution to a single performance core (`cpu_affinity.py`), sets `JAX_PLATFORMS=cpu` and `intra_op_parallelism_threads=1`, pre-compiles both prefix preparation and forecast rollout functions, excludes JIT compilation and measured-$H$ warmup from the timed region, and measures batch-size-1 unknown-suffix inference. Numerical agreement against the PyTorch reference rollout is verified before timing (`< 1e-4` on Tables VII and VIII; `< 1e-3` across $1\times$--$9\times$ in Table III, `< 2e-3` / `< 0.10` at $16\times$, and `< 0.50` on bounded models at $32\times$); for the unstable $32\times$ extrapolation cases (`DtScaledGRU` and `ODE-RNN`), the script verifies finite outputs and records the observed cross-backend relative differences separately.

- **Runtime versions used in the manuscript**: all single-core timings in the manuscript were measured on an Intel Core Ultra 7 255HX (logical performance core 8), using `jax==0.12.1` for the N87 benchmarks (Tables III, VIII, and R5) and `jax==0.5.3` for the multi-package official MagNet Challenge 2 benchmark (Table VII; where external baseline `RHINO-MAG` was timed using its released 325-parameter competition checkpoint).
- **Table VII window sampling**: 9 shared official test windows per material (`100`-point prefix / `900`-point forecast on Materials `A`, `B`, `D`, and `E`; zero initial value $H_0=0$ / `999`-point forecast on Material `C`, sampled with fixed seed `20261203`) repeated `11` times (`99` timed runs per material, reporting the overall median runtime per predicted point).

## Commands

```powershell
# Table VIII: 11 N87 model variants on nine shared 320 kHz held-out windows (seed 42)
# Add --include-euler to also measure 1-step Euler ODE-RNN (Table R5)
python -m benchmarks.benchmark_n87_320khz --cache-dir data/caches/N87

# Table III: N87 80 and 50 kHz uniform downsampling sequence latencies (five seeds)
python -m benchmarks.benchmark_n87_downsample --cache-dir data/caches/N87

# Table VII: RateGRU-HC single-core per-point latency across official MC2 Materials A-E
python -m benchmarks.benchmark_mc2_materials --official-data-root data/raw/mc2
```
