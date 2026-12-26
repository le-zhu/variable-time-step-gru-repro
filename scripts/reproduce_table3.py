"""Reproduce Table III prediction errors (%): N87 80 and 50 kHz uniform downsampling (1x to 32x)."""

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

TABLE3_MODELS = ("hardcut", "globalexp", "expcap", "dtscaled", "dtinput", "ode", "fixed")
FACTORS = (1, 2, 4, 8, 16, 32)
SEEDS = (42, 43, 44, 45, 46)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--models", nargs="*", default=list(TABLE3_MODELS))
    parser.add_argument("--factors", nargs="*", type=int, default=list(FACTORS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    test_ids = data.splits["test"]
    test_lengths = np.diff(data.offsets)[test_ids]
    results = {}

    for freq in (80, 50):
        length = N87_FREQ_LENGTHS[freq]
        group_ids = test_ids[test_lengths == length]
        results[str(freq)] = {}
        print(f"\n=== Table III: N87 {freq} kHz ({len(group_ids)} sequences) ===")
        header = f"{'Model':14s} | " + " | ".join(f"{f:2d}x Mean+/-SD / P95+/-SD".rjust(29) for f in args.factors)
        print(header)
        print("-" * len(header))

        for tag in args.models:
            scheme = "fixed" if tag in ("fixed", "duration") else "SS"
            tag_factors = [1] if scheme == "fixed" else list(args.factors)
            results[str(freq)][tag] = {}
            cells = []
            paper_name = tag

            for fac in args.factors:
                if fac not in tag_factors:
                    cells.append("---".rjust(29))
                    continue
                ticks = np.arange(0, length, fac, dtype=np.int64)
                means, p95s = [], []
                for seed in args.seeds:
                    model, cfg, _ = load_released_checkpoint(
                        material="N87", variant=tag, scheme=scheme, seed=seed, device=dev
                    )
                    paper_name = cfg["paper_name"]
                    scales = cfg["scales"]
                    x, tf, lens, mask, truth = build_grid_batch(
                        data.raw, data.temp, data.offsets, group_ids, [ticks] * len(group_ids), scales
                    )
                    y = rollout_batch(model, x, tf, lens, backend=args.backend)
                    err = sequence_relative_errors_pct(y, truth, scales[4], mask)
                    means.append(float(err.mean()))
                    p95s.append(hazen_p95(err))
                summary = summarize_five_seeds(means, p95s)
                results[str(freq)][tag][str(fac)] = summary
                cells.append(
                    f"{summary['mean_pct']:.3f}+/-{summary['mean_sd_pp']:.3f} / {summary['p95_pct']:.3f}+/-{summary['p95_sd_pp']:.3f}".rjust(29)
                )
            print(f"{paper_name:14s} | " + " | ".join(cells))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
