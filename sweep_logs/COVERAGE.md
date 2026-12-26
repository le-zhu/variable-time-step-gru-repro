# Hyperparameter Search Logs

This archive contains the per-branch training and validation-selection records for all 255 per-seed selection sweeps (51 model-material configurations x 5 seeds = 245 manuscript sweeps plus 10 supplementary 1-step Euler ODE-RNN sweeps).

- Every sweep searches the shared 13-point Stage-3 learning-rate grid `lr3 in {0.001, 0.0015, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1}` from a shared Stage-1/2 checkpoint (or from the validation-best Fair-Rite 77 checkpoint on Material A).
- Within each seed, `selection/result.json` selects the completed branch with the lowest mean validation error (breaking ties toward smaller `lr3`).
- Auxiliary `p95` fields logged during training inside `result.json` use NumPy's default linear quantile interpolation for progress monitoring only (never used for early stopping or model selection); all formal evaluation scripts and tables compute 95th percentiles with the Hazen quantile convention (`rategru.metrics.hazen_p95`).
- Machine-specific file paths and hardware identifiers have been omitted. The archive retains the validation scores, branch completion statuses, and checkpoint selection records.
- `manifest.csv` summarizes all 255 sweeps in a single table.
