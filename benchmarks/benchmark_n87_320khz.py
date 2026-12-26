"""Reproduce Table VIII (and Table R5) single-core FP32 CPU per-point latencies on N87 320 kHz windows."""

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
from rategru.cache import PhysicalDataset
from rategru.features import irregular_features
from rategru.metrics import count_parameters_and_macs
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

TABLE8_VARIANTS = (
    "hardcut",
    "globalexp",
    "expcap",
    "dtscaled",
    "dtinput",
    "ode",
    "fixed",
    "duration",
    "hc32",
    "hc_nf",
    "hc_original",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--variants", nargs="*", default=list(TABLE8_VARIANTS), help="Variants to benchmark")
    parser.add_argument("--include-euler", action="store_true", help="Also include ODE-RNN (Euler-1) from Table R5")
    parser.add_argument("--seed", type=int, default=42, help="Training seed checkpoint (Table VIII uses seed 42)")
    parser.add_argument("--repeats", type=int, default=11, help="Repeats per window (9 windows x 11 = 99 runs)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    affinity = pin_single_performance_core()
    import jax

    variants = list(args.variants)
    if args.include_euler and "ode_euler" not in variants:
        variants.append("ode_euler")

    data = PhysicalDataset.load(args.cache_dir, device="cpu")
    ids = data.splits["test"]
    lengths = np.diff(data.offsets)[ids]
    rng = random.Random(20261203)
    chosen = rng.sample(ids[lengths == 5008].tolist(), 9)
    raw_np = data.raw.numpy()
    temps_np = data.temp.numpy()
    times_1000 = np.arange(1000, dtype=np.float64) / 16e6

    jobs = {}
    records = {}
    for tag in variants:
        scheme = "fixed" if tag in ("fixed", "duration") else "SS"
        model, cfg, entry = load_released_checkpoint(material="N87", variant=tag, scheme=scheme, seed=args.seed)
        scales = cfg["scales"]
        scale_h = float(scales[4])
        prep, predict = build_jax_forecast_functions(tag, model.state_dict(), scale_h, known_points=100, total_points=1000)

        xs = []
        for row_id in chosen:
            seg = raw_np[data.offsets[row_id] : data.offsets[row_id] + 1000]
            xs.append(irregular_features(seg[:, 0], seg[:, 1], float(temps_np[row_id]), times_1000, scales))
        tensor = torch.from_numpy(np.stack(xs))
        tensor[:, 100:, 4] = 0.0
        tf = torch.zeros(9, dtype=torch.int32) if tag == "hc_nf" else torch.full((9,), 100, dtype=torch.int32)
        ref_out = rollout_batch(model, tensor, tf, backend="pytorch")[:, 100:].numpy() * np.float32(scale_h)

        prepared = [jax.block_until_ready(prep(x)) for x in tensor.numpy()]
        jax_out = np.stack([np.asarray(predict(*p_args)) for p_args in prepared])
        rel_diff = np.linalg.norm(jax_out - ref_out, axis=1) / np.linalg.norm(ref_out, axis=1)
        if float(rel_diff.max()) >= 1e-4:
            raise RuntimeError(f"JAX vs PyTorch mismatch for {tag}: max relative L2 = {rel_diff.max():.3e}")

        mean_nfe = None
        if tag == "ode":
            _, diag_fn = build_jax_forecast_functions(
                tag, model.state_dict(), scale_h, known_points=100, total_points=1000, diagnostics=True
            )
            counts = np.stack([np.asarray(diag_fn(*p_args)) for p_args in prepared])
            if counts[:, :, 2].any():
                raise RuntimeError("Dopri5 solver overflow during 320 kHz benchmark")
            mean_nfe = float((2 + 6 * counts[:, :, :2].sum(axis=2)).mean())

        complexity = count_parameters_and_macs(model, tag, mean_nfe=mean_nfe)
        jobs[tag] = (predict, prepared)
        records[tag] = {
            "paper_name": complexity["paper_name"],
            "parameters": complexity["parameters"],
            "macs_per_point": complexity["macs_per_point"],
            "mean_nfe": mean_nfe,
            "checkpoint_sha256": entry["sha256"],
            "max_jax_vs_pytorch_rel_l2": float(rel_diff.max()),
            "times_ns": [],
        }

    schedule = [(tag, win_idx) for tag in variants for win_idx in range(9) for _ in range(args.repeats)]
    rng.shuffle(schedule)
    for tag, win_idx in schedule:
        predict, prepared = jobs[tag]
        t0 = time.perf_counter_ns()
        predict(*prepared[win_idx]).block_until_ready()
        records[tag]["times_ns"].append(time.perf_counter_ns() - t0)

    print(f"{'Model':18s} | {'Params':>7s} | {'MACs/pt':>9s} | {'Median us/pt':>12s}")
    print("-" * 56)
    for tag in variants:
        rec = records[tag]
        rec["median_us_per_point"] = float(np.median(rec["times_ns"]) / 900_000.0)
        print(
            f"{rec['paper_name']:18s} | {rec['parameters']:7d} | "
            f"{int(round(rec['macs_per_point'])):9d} | {rec['median_us_per_point']:12.3f}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "affinity": affinity,
            "jax_version": jax.__version__,
            "seed": args.seed,
            "window_ids": chosen,
            "prefix_points": 100,
            "predicted_points": 900,
            "repeats_per_window": args.repeats,
            "models": {k: {kk: vv for kk, vv in v.items() if kk != "times_ns"} for k, v in records.items()},
        }
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
