# CUDA Training Subsystem

The released training implementation uses custom FP32 fused CUDA recurrent kernels (`cell.cu` for the GRU models, `ode_flow.cu` and `ode_reverse.cu` for adaptive Dopri5 `ODE-RNN`, and `ode_euler.cu` for 1-step Euler `ODE-RNN`) and requires an **NVIDIA CUDA GPU** (compiled automatically via PyTorch's bundled NVRTC on Windows or `nvcc` on Linux).

Inference, evaluation, checkpoint verification, and figure generation in `scripts/` and `figures/` also support standard PyTorch on CPU without compiling these CUDA extensions.

## CLI entry point

```powershell
# Retrain a single Stage-3 learning rate on a prepared physical cache
python -m scripts.train_experiment `
  --cache-dir data/caches/N87 `
  --output-dir runs/n87_rategru_hc_seed42 `
  --variant hardcut `
  --scheme SS `
  --seed 42 `
  --lr3 0.015

# Run the full 13-point Stage-3 lr3 search and validation selection for one seed
python -m scripts.train_experiment `
  --cache-dir data/caches/N87 `
  --output-dir runs/n87_rategru_hc_seed42_sweep `
  --variant hardcut `
  --scheme SS `
  --seed 42

# Material A (3C92) Stage-3 transfer fine-tuning from validation-best Fair-Rite 77 (seed 44) with 10x Stage-3 budget
python -m scripts.train_experiment `
  --cache-dir data/caches/A `
  --output-dir runs/mat_a_rategru_hc_seed46_transfer `
  --variant hardcut `
  --scheme SS `
  --seed 46 `
  --pretrained-checkpoint checkpoints/magnetx_materials/77/hardcut_SS/seed44/model.pt `
  --transfer-10x
```

## Notes

- Pretrained runs archived in `sweep_logs/` were executed on NVIDIA CUDA GPUs under PyTorch `2.8.0+cu128` / `2.10.0+cu130` with TF32 disabled (`allow_tf32 = False`).
- Each output directory records `run_meta.json` (`material`, `cache_digest`, `variant`, `scheme`, `seed`, `transfer_10x`, and `schedule`) so resuming a sweep never mixes checkpoints from different configurations.
