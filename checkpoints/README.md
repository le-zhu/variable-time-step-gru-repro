# Released Model Checkpoints

Every checkpoint folder holds a pure FP32 PyTorch `state_dict` (`model.pt`) and its resolved configuration (`run_config.json`). `manifest.json` lists all SHA-256 checksums, normalization constants, selected Stage-3 learning rates (`lr3`), and parameter counts.

## Collections

- `n87/` (85 checkpoints): five seeds (42-46) across 17 N87 configurations: nine RMS-slope (`SS`), six Max-step (`MM`), and two fixed-step (`fixed`) configurations.
- `magnetx_materials/` (135 checkpoints): five seeds (42-46) for `RateGRU-HC`, `RateGRU-GE`, and `RateGRU-EC` across the remaining nine MagNetX soft ferrites (`N49`, `3C94`, `3E6`, `78`, `3F4`, `77`, `N30`, `N27`, `3C90`; `N87` reuses `n87/`).
- `mc2_official/` (25 checkpoints): five seeds (42-46) of `RateGRU-HC` on the five MagNet Challenge 2 test materials (`A`-`E`; five Stage-3 fine-tuning seeds on Material `A` and five full three-stage seeds on Materials `B`-`E`), with `is_material_validation_best` flagging the validation-selected checkpoint per material reported in Table VII.
- `review_response/` (24 checkpoints): supplementary checkpoints comprising five seeds of 1-step explicit Euler `ODE-RNN` (`SS` and `MM`, Table R5) and the 14 non-overlapping fixed-`lr3` candidate checkpoints needed to recompute Table R1 directly from weights.
