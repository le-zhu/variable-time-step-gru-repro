"""Reproduce Table II: N87 Validation, 16 MHz Test, and Resampled Test errors across models and normalizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from rategru.cache import N87_FREQ_LENGTHS, PhysicalDataset
from rategru.features import build_grid_batch
from rategru.metrics import hazen_p95, sequence_relative_errors_pct, summarize_five_seeds
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

TABLE2_MODELS = ("hardcut", "globalexp", "expcap", "dtscaled", "dtinput", "ode", "fixed", "duration")
SEEDS = (42, 43, 44, 45, 46)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.inference_mode()
def evaluate_split_errors(
    data: PhysicalDataset,
    model: torch.nn.Module,
    scales: list[float],
    split: str,
    *,
    resampled: bool,
    backend: str,
    batch_size: int = 64,
) -> np.ndarray:
    split_key = "val" if split == "val_full" else split
    ids = data.splits[split_key]
    lengths = np.diff(data.offsets)[ids]
    errs = np.full(len(ids), np.nan, dtype=np.float64)

    for _freq, length in N87_FREQ_LENGTHS.items():
        pos = np.flatnonzero(lengths == length)
        factor = (length + 3999) // 4000 if resampled else 1
        ticks = np.arange(0, length, factor, dtype=np.int64)
        for start in range(0, len(pos), batch_size):
            sl = pos[start : start + batch_size]
            if split == "val_full":
                x, _tf, lens, _m, truth = build_grid_batch(
                    data.raw,
                    data.temp,
                    data.offsets,
                    ids[sl],
                    [ticks] * len(sl),
                    scales,
                    warmup_original_steps=100,
                    zero_unknown_h=True,
                )
                tf = torch.full((len(sl),), 100, dtype=torch.int32, device=x.device)
                full_mask = torch.arange(length, device=x.device)[None, :] > 0
                y = rollout_batch(model, x, tf, lens, backend=backend)
                errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], full_mask)
            else:
                x, tf, lens, mask, truth = build_grid_batch(
                    data.raw,
                    data.temp,
                    data.offsets,
                    ids[sl],
                    [ticks] * len(sl),
                    scales,
                    warmup_original_steps=100,
                    zero_unknown_h=True,
                )
                y = rollout_batch(model, x, tf, lens, backend=backend)
                errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)

    if not np.isfinite(errs).all():
        raise FloatingPointError(f"Non-finite errors in split={split}, resampled={resampled}")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--models", nargs="*", default=list(TABLE2_MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = resolve_device(args.device)
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    report = {}

    print(f"Running Table II evaluation on device={dev.type}, backend={args.backend}")
    print(
        f"{'Model':14s} | {'Scheme':6s} | {'Val Full Mean+/-SD / P95+/-SD':>35s} | "
        f"{'Test 16MHz Mean+/-SD / P95+/-SD':>35s} | {'ResTest Mean+/-SD / P95+/-SD':>35s}"
    )
    print("-" * 136)

    for tag in args.models:
        schemes = ("fixed",) if tag in ("fixed", "duration") else ("SS", "MM")
        report[tag] = {}
        for scheme in schemes:
            val_means, val_p95s = [], []
            test_means, test_p95s = [], []
            res_means, res_p95s = [], []
            paper_name = tag
            for seed in args.seeds:
                model, cfg, _ = load_released_checkpoint(
                    material="N87", variant=tag, scheme=scheme, seed=seed, device=dev
                )
                paper_name = cfg["paper_name"]
                scales = cfg["scales"]

                v_err = evaluate_split_errors(data, model, scales, "val_full", resampled=False, backend=args.backend)
                t_err = evaluate_split_errors(data, model, scales, "test", resampled=False, backend=args.backend)
                val_means.append(float(v_err.mean()))
                val_p95s.append(hazen_p95(v_err))
                test_means.append(float(t_err.mean()))
                test_p95s.append(hazen_p95(t_err))

                if scheme != "fixed":
                    r_err = evaluate_split_errors(data, model, scales, "test", resampled=True, backend=args.backend)
                    res_means.append(float(r_err.mean()))
                    res_p95s.append(hazen_p95(r_err))

            v_sum = summarize_five_seeds(val_means, val_p95s)
            t_sum = summarize_five_seeds(test_means, test_p95s)
            r_sum = summarize_five_seeds(res_means, res_p95s) if res_means else None
            report[tag][scheme] = {"paper_name": paper_name, "validation_full": v_sum, "test_16mhz": t_sum, "resampled_test": r_sum}

            def _fmt(s: dict) -> str:
                return f"{s['mean_pct']:.3f}+/-{s['mean_sd_pp']:.3f} / {s['p95_pct']:.3f}+/-{s['p95_sd_pp']:.3f}"

            v_str = _fmt(v_sum)
            t_str = _fmt(t_sum)
            r_str = _fmt(r_sum) if r_sum is not None else "---"
            print(f"{paper_name:14s} | {scheme:6s} | {v_str:>35s} | {t_str:>35s} | {r_str:>35s}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
