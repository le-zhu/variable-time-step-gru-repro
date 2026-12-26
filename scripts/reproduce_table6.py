"""Reproduce Table VI: Training-grid, physical-duration, and structural ablations on the N87 16 MHz test set."""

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

TABLE6_MODELS = ("fixed", "hc_original", "duration", "hardcut", "hc32", "hc_nf")
SEEDS = (42, 43, 44, 45, 46)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--models", nargs="*", default=list(TABLE6_MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    ids = data.splits["test"]
    lengths = np.diff(data.offsets)[ids]
    report = {}

    print(f"{'Model':18s} | {'Params':>7s} | {'Test Mean +/- SD (%)':>22s} | {'Test P95 +/- SD (%)':>22s}")
    print("-" * 78)

    for tag in args.models:
        scheme = "fixed" if tag in ("fixed", "duration") else "SS"
        means, p95s = [], []
        paper_name = tag
        params = 0
        for seed in args.seeds:
            model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme=scheme, seed=seed, device=dev)
            paper_name = cfg["paper_name"]
            params = cfg["parameters"]
            scales = cfg["scales"]

            errs = np.full(len(ids), np.nan, dtype=np.float64)
            for _freq, length in N87_FREQ_LENGTHS.items():
                pos = np.flatnonzero(lengths == length)
                ticks = np.arange(0, length, 1, dtype=np.int64)
                for start in range(0, len(pos), 64):
                    sl = pos[start : start + 64]
                    x, tf, lens, mask, truth = build_grid_batch(
                        data.raw, data.temp, data.offsets, ids[sl], [ticks] * len(sl), scales
                    )
                    if tag == "hc_nf":
                        tf = torch.zeros_like(tf)
                    y = rollout_batch(model, x, tf, lens, backend=args.backend)
                    errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)
            if not np.isfinite(errs).all():
                raise RuntimeError(f"Unpopulated or non-finite sequence errors in Table VI evaluation ({tag}, seed={seed})")
            means.append(float(errs.mean()))
            p95s.append(hazen_p95(errs))

        summary = summarize_five_seeds(means, p95s)
        report[tag] = {"paper_name": paper_name, "parameters": params, "test_16mhz": summary}
        m_str = f"{summary['mean_pct']:.3f} +/- {summary['mean_sd_pp']:.3f}"
        p_str = f"{summary['p95_pct']:.3f} +/- {summary['p95_sd_pp']:.3f}"
        print(f"{paper_name:18s} | {params:7d} | {m_str:>22s} | {p_str:>22s}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
