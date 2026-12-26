"""Reproduce Table V: Five-seed held-out test errors (%) of the three RateGRU limiters across ten MagNetX ferrites."""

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

from rategru.cache import MAGNETX_MATERIALS, PhysicalDataset
from rategru.features import build_grid_batch
from rategru.metrics import hazen_p95, sequence_relative_errors_pct, summarize_five_seeds
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

LIMITERS = ("hardcut", "globalexp", "expcap")
SEEDS = (42, 43, 44, 45, 46)


@torch.inference_mode()
def evaluate_material_test(data: PhysicalDataset, model, scales: list[float], backend: str) -> np.ndarray:
    ids = data.splits["test"]
    lengths = np.diff(data.offsets)[ids]
    errs = np.full(len(ids), np.nan, dtype=np.float64)
    for length in np.unique(lengths):
        pos = np.flatnonzero(lengths == length)
        ticks = np.arange(0, int(length), 1, dtype=np.int64)
        for start in range(0, len(pos), 64):
            sl = pos[start : start + 64]
            x, tf, lens, mask, truth = build_grid_batch(
                data.raw, data.temp, data.offsets, ids[sl], [ticks] * len(sl), scales
            )
            y = rollout_batch(model, x, tf, lens, backend=backend)
            errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)
    if not np.isfinite(errs).all():
        raise RuntimeError("Non-finite or unpopulated sequence errors encountered during material test evaluation")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-root",
        type=Path,
        required=True,
        help="Directory containing physical cache folders <cache-root>/<Material>/",
    )
    parser.add_argument("--materials", nargs="*", default=list(MAGNETX_MATERIALS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    report = {"materials": {}, "macro_average": {}}
    seed_matrices = {tag: ([], []) for tag in LIMITERS}

    print(f"{'Material':10s} | {'RateGRU-HC Mean+/-SD / P95+/-SD':>34s} | {'RateGRU-GE Mean+/-SD / P95+/-SD':>34s} | {'RateGRU-EC Mean+/-SD / P95+/-SD':>34s}")
    print("-" * 122)

    for mat in args.materials:
        data = PhysicalDataset.load(args.cache_root / mat, device=dev)
        report["materials"][mat] = {}
        cells = []
        for tag in LIMITERS:
            means, p95s = [], []
            for seed in args.seeds:
                model, cfg, _ = load_released_checkpoint(material=mat, variant=tag, scheme="SS", seed=seed, device=dev)
                errs = evaluate_material_test(data, model, cfg["scales"], args.backend)
                means.append(float(errs.mean()))
                p95s.append(hazen_p95(errs))
            summary = summarize_five_seeds(means, p95s)
            report["materials"][mat][tag] = summary
            seed_matrices[tag][0].append(means)
            seed_matrices[tag][1].append(p95s)
            cells.append(
                f"{summary['mean_pct']:.3f}+/-{summary['mean_sd_pp']:.3f} / {summary['p95_pct']:.3f}+/-{summary['p95_sd_pp']:.3f}".rjust(34)
            )
        print(f"{mat:10s} | " + " | ".join(cells))

    if len(args.materials) > 1:
        macro_cells = []
        for tag in LIMITERS:
            macro_seed_means = np.mean(np.asarray(seed_matrices[tag][0], dtype=np.float64), axis=0)
            macro_seed_p95s = np.mean(np.asarray(seed_matrices[tag][1], dtype=np.float64), axis=0)
            m_sum = summarize_five_seeds(macro_seed_means, macro_seed_p95s)
            report["macro_average"][tag] = m_sum
            macro_cells.append(
                f"{m_sum['mean_pct']:.3f}+/-{m_sum['mean_sd_pp']:.3f} / {m_sum['p95_pct']:.3f}+/-{m_sum['p95_sd_pp']:.3f}".rjust(34)
            )
        print("-" * 122)
        print(f"{'Macro avg':10s} | " + " | ".join(macro_cells))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
