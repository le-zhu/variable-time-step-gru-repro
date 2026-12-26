"""Reproduce Supplementary Table R2: Five-seed N87 complete-sequence Training (10,095) and Test (1,261) errors on 16 MHz."""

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
from rategru.metrics import count_parameters_and_macs, hazen_p95, sequence_relative_errors_pct, summarize_five_seeds
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

ALL_11_VARIANTS = (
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
SEEDS = (42, 43, 44, 45, 46)


@torch.inference_mode()
def _score_split(data: PhysicalDataset, split: str, model, tag: str, scales: list[float], backend: str) -> np.ndarray:
    ids = data.splits[split]
    lengths = np.diff(data.offsets)[ids]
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
            y = rollout_batch(model, x, tf, lens, backend=backend)
            errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)
    if not np.isfinite(errs).all():
        raise RuntimeError(f"Unpopulated or non-finite sequence errors in Table R2 evaluation ({split}, {tag})")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--variants", nargs="*", default=list(ALL_11_VARIANTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    report = {}

    print(
        f"{'Model':18s} | {'Params':>6s} | {'MACs/pt':>7s} | "
        f"{'Train Mean+/-SD / P95+/-SD':>35s} | {'Test Mean+/-SD / P95+/-SD':>35s}"
    )
    print("-" * 114)

    for tag in args.variants:
        scheme = "fixed" if tag in ("fixed", "duration") else "SS"
        tr_means, tr_p95s = [], []
        te_means, te_p95s = [], []
        comp = None
        for seed in args.seeds:
            model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme=scheme, seed=seed, device=dev)
            comp = count_parameters_and_macs(model, tag)
            tr_err = _score_split(data, "train", model, tag, cfg["scales"], args.backend)
            te_err = _score_split(data, "test", model, tag, cfg["scales"], args.backend)
            tr_means.append(float(tr_err.mean()))
            tr_p95s.append(hazen_p95(tr_err))
            te_means.append(float(te_err.mean()))
            te_p95s.append(hazen_p95(te_err))

        tr_sum = summarize_five_seeds(tr_means, tr_p95s)
        te_sum = summarize_five_seeds(te_means, te_p95s)
        report[tag] = {**comp, "train_16mhz": tr_sum, "test_16mhz": te_sum}

        tr_s = f"{tr_sum['mean_pct']:.4f}+/-{tr_sum['mean_sd_pp']:.4f} / {tr_sum['p95_pct']:.4f}+/-{tr_sum['p95_sd_pp']:.4f}"
        te_s = f"{te_sum['mean_pct']:.4f}+/-{te_sum['mean_sd_pp']:.4f} / {te_sum['p95_pct']:.4f}+/-{te_sum['p95_sd_pp']:.4f}"
        print(f"{comp['paper_name']:18s} | {comp['parameters']:6d} | {int(round(comp['macs_per_point'])):7d} | {tr_s:>35s} | {te_s:>35s}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
