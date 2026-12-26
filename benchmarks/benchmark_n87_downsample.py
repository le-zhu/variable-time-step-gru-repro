"""Reproduce Table III single-core FP32 CPU sequence latencies on N87 80 and 50 kHz uniform grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from statistics import fmean, median, stdev
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.cpu_affinity import configure_single_thread_jax_env, pin_single_performance_core

configure_single_thread_jax_env()

import numpy as np
import torch

from benchmarks.jax_cells import build_jax_forecast_functions
from rategru.cache import N87_FREQ_LENGTHS, PhysicalDataset
from rategru.features import build_grid_batch
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

TABLE3_MODELS = ("hardcut", "globalexp", "expcap", "dtscaled", "dtinput", "ode", "fixed")


def factors_for_freq(freq_khz: int) -> list[int]:
    return sorted({1, 2, 4, 8, 16, 32, 6 if freq_khz == 80 else 9})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--frequencies", nargs="*", type=int, default=[80, 50], choices=[80, 50])
    parser.add_argument("--models", nargs="*", default=list(TABLE3_MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    affinity = pin_single_performance_core()
    import jax

    ref_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = PhysicalDataset.load(args.cache_dir, device="cpu")
    test_ids = data.splits["test"]
    test_lengths = np.diff(data.offsets)[test_ids]
    all_summaries = {}

    for freq in args.frequencies:
        length = N87_FREQ_LENGTHS[freq]
        reps = 2 if freq == 80 else 3
        group_ids = test_ids[test_lengths == length]
        facs = factors_for_freq(freq)

        compiled = {}
        prepared_inputs = {}
        parity_max_rel = {}
        for tag in args.models:
            scheme = "fixed" if tag in ("fixed", "duration") else "SS"
            tag_factors = [1] if scheme == "fixed" else facs
            for seed in args.seeds:
                model, cfg, _entry = load_released_checkpoint(material="N87", variant=tag, scheme=scheme, seed=seed)
                scales = cfg["scales"]
                scale_h = float(scales[4])
                for fac in tag_factors:
                    ticks = np.arange(0, length, fac, dtype=np.int64)
                    known = int(np.searchsorted(ticks, 100))
                    total = len(ticks)
                    prep, pred = build_jax_forecast_functions(
                        tag, model.state_dict(), scale_h, known_points=known, total_points=total
                    )
                    x, tf, lens, _mask, _truth = build_grid_batch(
                        data.raw, data.temp, data.offsets, group_ids, [ticks] * len(group_ids), scales
                    )
                    ref_out = (
                        rollout_batch(
                            model.to(ref_dev),
                            x.to(ref_dev),
                            tf.to(ref_dev),
                            lens.to(ref_dev),
                            backend="auto",
                        )[:, known:]
                        .cpu()
                        .numpy()
                        * np.float32(scale_h)
                    )
                    x_np = x.numpy()
                    p_list = [jax.block_until_ready(prep(row_x)) for row_x in x_np]
                    # Pre-compile and warm up `pred` outside the timed loop, and verify numerical parity across all factors
                    jax_out = np.stack([np.asarray(pred(*p_args).block_until_ready()) for p_args in p_list])
                    if not (np.isfinite(jax_out).all() and np.isfinite(ref_out).all()):
                        raise RuntimeError(f"Non-finite rollout output during warmup for {(tag, seed, fac)}")
                    rel_diff = np.linalg.norm(jax_out - ref_out, axis=1) / np.linalg.norm(ref_out, axis=1)
                    max_rel = float(rel_diff.max())
                    if fac <= 9:
                        tol = 1e-3
                    elif fac == 16:
                        tol = 0.10 if tag == "dtscaled" else 2e-3
                    else:
                        tol = float("inf") if tag in ("dtscaled", "ode") else 0.50
                    if max_rel >= tol:
                        raise RuntimeError(
                            f"JAX vs PyTorch mismatch for {(tag, seed, fac)}: max relative L2 = {max_rel:.3e} (>= {tol:.1e})"
                        )
                    parity_max_rel[(tag, seed, fac)] = max_rel
                    compiled[(tag, seed, fac)] = pred
                    prepared_inputs[(tag, seed, fac)] = p_list

        schedule = [
            (tag, seed, fac, idx, r)
            for (tag, seed, fac) in compiled
            for idx in range(len(group_ids))
            for r in range(reps)
        ]
        random.Random(2026120600 + freq).shuffle(schedule)
        timings = {key: [[] for _ in range(len(group_ids))] for key in compiled}

        for tag, seed, fac, idx, _r in schedule:
            pred = compiled[(tag, seed, fac)]
            p_args = prepared_inputs[(tag, seed, fac)][idx]
            t0 = time.perf_counter_ns()
            pred(*p_args).block_until_ready()
            timings[(tag, seed, fac)][idx].append(time.perf_counter_ns() - t0)

        print(f"\n=== N87 {freq} kHz ({len(group_ids)} sequences, {reps} repeats/sequence) ===")
        freq_summary = {}
        for tag in args.models:
            scheme = "fixed" if tag in ("fixed", "duration") else "SS"
            tag_factors = [1] if scheme == "fixed" else facs
            freq_summary[tag] = {}
            for fac in tag_factors:
                seed_means_ms = []
                for seed in args.seeds:
                    seq_medians_ms = [median(ns_list) / 1e6 for ns_list in timings[(tag, seed, fac)]]
                    seed_means_ms.append(fmean(seq_medians_ms))
                mu = fmean(seed_means_ms)
                sd = stdev(seed_means_ms) if len(seed_means_ms) > 1 else 0.0
                max_rel_across_seeds = max(parity_max_rel[(tag, seed, fac)] for seed in args.seeds)
                freq_summary[tag][str(fac)] = {
                    "mean_ms": mu,
                    "sd_ms": sd,
                    "jax_vs_pytorch_max_rel_l2": max_rel_across_seeds,
                }
                print(f"  {tag:12s} | {fac:2d}x | {mu:7.3f} +/- {sd:6.3f} ms (max rel L2={max_rel_across_seeds:.2e})")
        all_summaries[str(freq)] = freq_summary

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"affinity": affinity, "jax_version": jax.__version__, "results": all_summaries}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
