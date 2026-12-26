"""Reproduce Supplementary Table R1: Fixed seed-42 Stage-3 lr3 vs. per-seed validation-selected lr3 across 5 seeds on N87."""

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

FIXED_LR3_SPECS = (
    ("hardcut", 0.015),
    ("globalexp", 0.020),
    ("expcap", 0.015),
    ("dtscaled", 0.030),
    ("dtinput", 0.015),
)
SEEDS = (42, 43, 44, 45, 46)


@torch.inference_mode()
def _score_test(data: PhysicalDataset, model, scales: list[float], backend: str) -> np.ndarray:
    ids = data.splits["test"]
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
            y = rollout_batch(model, x, tf, lens, backend=backend)
            errs[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)
    if not np.isfinite(errs).all():
        raise RuntimeError("Unpopulated or non-finite sequence errors in Table R1 evaluation")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    report = {}

    print(
        f"{'Model':14s} | {'Fixed lr3':>9s} | {'Done':>4s} | {'Fixed lr3 Mean +/- SD':>23s} | "
        f"{'Fixed lr3 P95 +/- SD':>22s} | {'Selected Mean +/- SD':>22s} | {'Selected P95 +/- SD':>21s}"
    )
    print("-" * 132)

    for tag, fixed_lr in FIXED_LR3_SPECS:
        fix_means, fix_p95s = [], []
        sel_means, sel_p95s = [], []
        paper_name = tag

        for seed in SEEDS:
            sel_model, sel_cfg, _ = load_released_checkpoint(
                material="N87", variant=tag, scheme="SS", seed=seed, device=dev
            )
            paper_name = sel_cfg["paper_name"]
            sel_err = _score_test(data, sel_model, sel_cfg["scales"], args.backend)
            sel_means.append(float(sel_err.mean()))
            sel_p95s.append(hazen_p95(sel_err))

            if abs(float(sel_cfg["lr3"]) - fixed_lr) < 1e-9:
                fix_means.append(float(sel_err.mean()))
                fix_p95s.append(hazen_p95(sel_err))
            else:
                branch_log = (
                    REPO_ROOT / "sweep_logs" / "n87" / f"{tag}_SS" / f"seed{seed}" / f"p3_{fixed_lr:g}" / "result.json"
                )
                if not branch_log.is_file():
                    raise FileNotFoundError(f"Expected archived sweep log not found: {branch_log}")
                if json.loads(branch_log.read_text(encoding="utf-8")).get("status") == "failed":
                    # Candidate branch failed under zero-update safeguard (e.g. RateGRU-EC seed 44 at lr3=0.015)
                    continue
                fix_model, fix_cfg, _ = load_released_checkpoint(
                    material="N87", variant=tag, scheme="SS", seed=seed, fixed_lr3=fixed_lr, device=dev
                )
                fix_err = _score_test(data, fix_model, fix_cfg["scales"], args.backend)
                fix_means.append(float(fix_err.mean()))
                fix_p95s.append(hazen_p95(fix_err))

        f_sum = summarize_five_seeds(fix_means, fix_p95s)
        s_sum = summarize_five_seeds(sel_means, sel_p95s)
        report[tag] = {"paper_name": paper_name, "fixed_lr3": fixed_lr, "fixed": f_sum, "per_seed_selected": s_sum}

        done = f"{f_sum['seeds']}/{len(SEEDS)}"
        fm = f"{f_sum['mean_pct']:.4f} +/- {f_sum['mean_sd_pp']:.4f}"
        fp = f"{f_sum['p95_pct']:.4f} +/- {f_sum['p95_sd_pp']:.4f}"
        sm = f"{s_sum['mean_pct']:.4f} +/- {s_sum['mean_sd_pp']:.4f}"
        sp = f"{s_sum['p95_pct']:.4f} +/- {s_sum['p95_sd_pp']:.4f}"
        print(f"{paper_name:14s} | {fixed_lr:9.3f} | {done:>4s} | {fm:>23s} | {fp:>22s} | {sm:>22s} | {sp:>21s}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
