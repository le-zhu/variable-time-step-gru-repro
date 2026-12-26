"""Reproduce Table VII single-core FP32 CPU per-point latency of RateGRU-HC across MC2 Materials A-E."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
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
from rategru.cache import MC2_MATERIALS
from rategru.features import irregular_features
from rategru.metrics import load_official_mc2_benchmark
from rategru.registry import load_manifest, load_released_checkpoint
from rategru.rollout import rollout_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--official-data-root",
        type=Path,
        required=True,
        help="Directory containing Material A .. Material E (or A .. E) official test files",
    )
    parser.add_argument("--windows", type=int, default=9, help="Sampled official windows per material (Table VII uses 9)")
    parser.add_argument("--repeats", type=int, default=11, help="Repeats per sampled window (Table VII uses 11 -> 99 runs)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    affinity = pin_single_performance_core()
    import jax

    manifest = load_manifest()
    times_1000 = np.arange(1000, dtype=np.float64) / 16e6
    per_material_us = {}

    for mat in MC2_MATERIALS:
        mat_dir = args.official_data_root / f"Material {mat}"
        if not mat_dir.is_dir():
            mat_dir = args.official_data_root / mat
        gt = load_official_mc2_benchmark(mat_dir, mat)

        # Pick the validation-best checkpoint reported in Table VII
        candidates = [
            e
            for e in manifest["checkpoints"]
            if e["collection"] == "mc2_official" and e["material"] == mat and e.get("is_material_validation_best")
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected 1 validation-best checkpoint for Material {mat}, found {len(candidates)}")
        entry = candidates[0]
        model, cfg, _ = load_released_checkpoint(entry_id=entry["id"])
        scales = cfg["scales"]
        scale_h = float(scales[4])

        prefix = 1 if mat == "C" else 100
        total_points = int(gt.b_seq.shape[1])
        suffix = total_points - prefix
        rng = random.Random(20261203)
        rows = np.flatnonzero(gt.known_lengths == prefix).tolist()
        if len(rows) < args.windows:
            raise RuntimeError(f"Material {mat} has only {len(rows)} windows with prefix={prefix} (< {args.windows})")
        picked = rng.sample(rows, args.windows)

        prep, pred = build_jax_forecast_functions(
            "hardcut", model.state_dict(), scale_h, known_points=prefix, total_points=total_points
        )

        xs = []
        p_args_list = []
        for r_idx in picked:
            x = irregular_features(
                gt.b_seq[r_idx],
                np.nan_to_num(gt.h_padded[r_idx], nan=0.0),
                float(gt.temperature[r_idx]),
                times_1000,
                scales,
            )
            xs.append(x)
            p_args_list.append(jax.block_until_ready(prep(x)))

        # Pre-compile `pred` outside the timed loop and verify numerical equivalence against PyTorch rollout
        tensor = torch.from_numpy(np.stack(xs))
        tensor[:, prefix:, 4] = 0.0
        tf = torch.full((len(picked),), prefix, dtype=torch.int32)
        ref_out = rollout_batch(model, tensor, tf, backend="pytorch")[:, prefix:].numpy() * np.float32(scale_h)
        jax_out = np.stack([np.asarray(pred(*p_args).block_until_ready()) for p_args in p_args_list])
        rel_diff = np.linalg.norm(jax_out - ref_out, axis=1) / np.linalg.norm(ref_out, axis=1)
        if not np.isfinite(rel_diff).all() or float(rel_diff.max()) >= 1e-4:
            raise RuntimeError(f"JAX vs PyTorch mismatch on Material {mat}: max relative L2 = {rel_diff.max():.3e}")

        schedule = [idx for idx in range(len(picked)) for _ in range(args.repeats)]
        rng.shuffle(schedule)
        all_times_ns = []
        for idx in schedule:
            p_args = p_args_list[idx]
            t0 = time.perf_counter_ns()
            pred(*p_args).block_until_ready()
            all_times_ns.append(time.perf_counter_ns() - t0)

        mat_median_us = float(np.median(all_times_ns) / (1000.0 * suffix))
        per_material_us[mat] = mat_median_us
        print(f"Material {mat} (seed {entry['seed']}, prefix={prefix}, 9x{args.repeats} runs): {mat_median_us:.3f} us/pt")

    avg_us = float(np.mean(list(per_material_us.values())))
    print(f"Average across A-E: {avg_us:.3f} us/pt")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "affinity": affinity,
                    "jax_version": jax.__version__,
                    "per_material_us_per_point": per_material_us,
                    "average_us_per_point": avg_us,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
