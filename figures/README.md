# Manuscript Figure Generators

Every figure is drawn directly at its printed IEEE single-column or double-column size with 8 pt Times New Roman typography (`figures/style.py`), so `\includegraphics` applies zero scaling. Outputs are written to `figures/output/`.

| Figure | File name | Generator script | Inputs required |
| --- | --- | --- | --- |
| Fig. 1 | `transient_prediction_task.pdf` | `python -m figures.plot_fig1_task_overview --cache-dir data/caches/N87` | N87 physical cache |
| Fig. 2 | `model_overview.pdf` | `python -m figures.generate_schematics` | None |
| Fig. 3 | `update_regimes.pdf` | `python -m figures.generate_schematics` | None |
| Fig. 4 | `limiter_function_comparison.pdf` | `python -m figures.generate_schematics` | None |
| Fig. 5 | `data_processing_pipeline.pdf` | `python -m figures.generate_schematics` | None |
| Fig. 6 | `three_stage_training.pdf` | `python -m figures.generate_schematics` | None |
| Fig. 7 | `uniform_waveforms_16_32.pdf` | `python -m figures.plot_fig7_8_10_waveforms --cache-dir data/caches/N87` | N87 cache + released weights |
| Fig. 8 | `random_interval_representative_zoom_points_1to9_window750_meanlike.pdf` | `python -m figures.plot_fig7_8_10_waveforms --cache-dir data/caches/N87` | N87 cache + released weights |
| Fig. 9 | `update_coeff_downsampling_diagnostics.pdf` | `python -m figures.plot_fig9_update_diagnostics --cache-dir data/caches/N87` | N87 cache + released weights |
| Fig. 10 | `no_h_initial_sync_comparison.pdf` | `python -m figures.plot_fig7_8_10_waveforms --cache-dir data/caches/N87` | N87 cache + released weights |
