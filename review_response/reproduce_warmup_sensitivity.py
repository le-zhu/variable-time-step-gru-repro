"""Reproduce warmup-length sensitivity of RateGRU-HC over the common N87 16 MHz suffix H[1000:] (Section VI-B)."""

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
from rategru.metrics import sequence_relative_errors_pct
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

WARMUPS = (0, 1, 10, 50, 100, 500, 1000)
SEEDS = (42, 43, 44, 45, 46)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    ids = data.splits["test"]
    lengths = np.diff(data.offsets)[ids]
    errors = np.full((len(SEEDS), len(WARMUPS), len(ids)), np.nan, dtype=np.float64)

    for s_idx, seed in enumerate(SEEDS):
        model, cfg, _ = load_released_checkpoint(material="N87", variant="hardcut", scheme="SS", seed=seed, device=dev)
        scales = cfg["scales"]

        for _freq, length in N87_FREQ_LENGTHS.items():
            pos = np.flatnonzero(lengths == length)
            ticks = np.arange(0, length, 1, dtype=np.int64)
            for start in range(0, len(pos), 64):
                sl = pos[start : start + 64]
                x_full, _tf, lens, _m, truth = build_grid_batch(
                    data.raw, data.temp, data.offsets, ids[sl], [ticks] * len(sl), scales, zero_unknown_h=False
                )
                common_mask = torch.arange(length, device=dev)[None, :] >= 1000
                for w_idx, known in enumerate(WARMUPS):
                    x_w = x_full.clone()
                    x_w[:, known:, 4] = 0.0
                    tf_w = torch.full((len(sl),), known, dtype=torch.int32, device=dev)
                    y = rollout_batch(model, x_w, tf_w, lens, backend=args.backend)
                    errors[s_idx, w_idx, sl] = sequence_relative_errors_pct(y, truth, scales[4], common_mask)

    if not np.isfinite(errors).all():
        raise RuntimeError("Unpopulated or non-finite sequence errors in warmup sensitivity evaluation")

    seed_means = errors.mean(axis=2)
    report = {}
    print(f"{'Known H samples':>16s} | {'Five-seed Mean (%)':>18s} | {'Sample SD (pp)':>14s}")
    print("-" * 56)
    for w_idx, known in enumerate(WARMUPS):
        vals = seed_means[:, w_idx]
        mu = float(vals.mean())
        sd = float(vals.std(ddof=1))
        report[str(known)] = {"mean_pct": mu, "sd_pp": sd, "per_seed_mean_pct": vals.tolist()}
        print(f"{known:16d} | {mu:18.4f} | {sd:14.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
