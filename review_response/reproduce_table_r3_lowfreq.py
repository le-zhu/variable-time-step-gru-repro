"""Reproduce Supplementary Table R3: Attribution across all N87 test sequences and the 80 and 50 kHz subsets."""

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

TABLE_R3_MODELS = ("fixed", "hc_original", "duration", "hardcut")
SEEDS = (42, 43, 44, 45, 46)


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
    report = {}

    print(
        f"{'Model':18s} | {'All Mean +/- SD':>19s} | {'All P95 +/- SD':>19s} | "
        f"{'80 kHz Mean +/- SD':>20s} | {'50 kHz Mean +/- SD':>20s}"
    )
    print("-" * 108)

    for tag in TABLE_R3_MODELS:
        scheme = "fixed" if tag in ("fixed", "duration") else "SS"
        all_m, all_p, m80, p80, m50, p50 = [], [], [], [], [], []
        paper_name = tag

        for seed in SEEDS:
            model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme=scheme, seed=seed, device=dev)
            paper_name = cfg["paper_name"]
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
                    y = rollout_batch(model, x, tf, lens, backend=args.backend)
                    errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)
            if not np.isfinite(errs).all():
                raise RuntimeError(f"Unpopulated or non-finite sequence errors in Table R3 ({tag}, seed={seed})")

            all_m.append(float(errs.mean()))
            all_p.append(hazen_p95(errs))
            e80 = errs[lengths == 20016]
            e50 = errs[lengths == 32016]
            m80.append(float(e80.mean()))
            p80.append(hazen_p95(e80))
            m50.append(float(e50.mean()))
            p50.append(hazen_p95(e50))

        s_all = summarize_five_seeds(all_m, all_p)
        s_80 = summarize_five_seeds(m80, p80)
        s_50 = summarize_five_seeds(m50, p50)
        report[tag] = {"paper_name": paper_name, "all_1261": s_all, "subset_80khz_57": s_80, "subset_50khz_23": s_50}

        print(
            f"{paper_name:18s} | {s_all['mean_pct']:8.4f} +/- {s_all['mean_sd_pp']:6.4f} | "
            f"{s_all['p95_pct']:8.4f} +/- {s_all['p95_sd_pp']:6.4f} | "
            f"{s_80['mean_pct']:9.4f} +/- {s_80['mean_sd_pp']:6.4f} | "
            f"{s_50['mean_pct']:9.4f} +/- {s_50['mean_sd_pp']:6.4f}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
