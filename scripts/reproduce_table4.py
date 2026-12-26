"""Reproduce Table IV: N87 per-frequency held-out test errors on 1x, resampled rx, and 1-r random nonuniform grids."""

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
from rategru.features import build_grid_batch, random_positions
from rategru.metrics import hazen_p95, sequence_relative_errors_pct, summarize_five_seeds
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

TABLE4_MODELS = ("hardcut", "globalexp", "expcap", "dtscaled", "dtinput", "ode")
SEEDS = (42, 43, 44, 45, 46)
GRID_SEEDS = (42, 43, 44, 45)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--models", nargs="*", default=list(TABLE4_MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    test_ids = data.splits["test"]
    test_lengths = np.diff(data.offsets)[test_ids]

    # Pre-build deterministic random grids for the five resampled frequency groups (320..50 kHz)
    rand_coords = {}
    for freq, length in N87_FREQ_LENGTHS.items():
        stride = (length + 3999) // 4000
        count = int((test_lengths == length).sum())
        if stride > 1:
            rand_coords[freq] = {g: random_positions(length, stride, g, count) for g in GRID_SEEDS}

    report = {}
    for tag in args.models:
        per_freq_orig = {f: ([], []) for f in N87_FREQ_LENGTHS}
        per_freq_res = {f: ([], []) for f in N87_FREQ_LENGTHS if (N87_FREQ_LENGTHS[f] + 3999) // 4000 > 1}
        per_freq_rand = {f: ([], []) for f in per_freq_res}
        pooled_orig, pooled_res, pooled_rand = ([], []), ([], []), ([], [])
        across_grid_sds = []
        paper_name = tag

        for seed in args.seeds:
            model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme="SS", seed=seed, device=dev)
            paper_name = cfg["paper_name"]
            scales = cfg["scales"]

            seed_pool_1x = []
            seed_pool_rx = []
            seed_pool_rand = {g: [] for g in GRID_SEEDS}

            for freq, length in N87_FREQ_LENGTHS.items():
                stride = (length + 3999) // 4000
                g_ids = test_ids[test_lengths == length]

                # 1x original grid
                ticks_1x = [np.arange(0, length, 1, dtype=np.int64)] * len(g_ids)
                x, tf, lens, mask, truth = build_grid_batch(data.raw, data.temp, data.offsets, g_ids, ticks_1x, scales)
                err_1x = sequence_relative_errors_pct(rollout_batch(model, x, tf, lens, backend=args.backend), truth, scales[4], mask)
                per_freq_orig[freq][0].append(float(err_1x.mean()))
                per_freq_orig[freq][1].append(hazen_p95(err_1x))

                if stride > 1:
                    seed_pool_1x.append(err_1x)
                    # rx resampled grid
                    ticks_rx = [np.arange(0, length, stride, dtype=np.int64)] * len(g_ids)
                    xr, tfr, lensr, maskr, truthr = build_grid_batch(data.raw, data.temp, data.offsets, g_ids, ticks_rx, scales)
                    err_rx = sequence_relative_errors_pct(
                        rollout_batch(model, xr, tfr, lensr, backend=args.backend), truthr, scales[4], maskr
                    )
                    per_freq_res[freq][0].append(float(err_rx.mean()))
                    per_freq_res[freq][1].append(hazen_p95(err_rx))
                    seed_pool_rx.append(err_rx)

                    # 4 random nonuniform grids (1..r)
                    g_means, g_p95s = [], []
                    for g in GRID_SEEDS:
                        coords_g = rand_coords[freq][g]
                        xg, tfg, lensg, maskg, truthg = build_grid_batch(data.raw, data.temp, data.offsets, g_ids, coords_g, scales)
                        err_g = sequence_relative_errors_pct(
                            rollout_batch(model, xg, tfg, lensg, backend=args.backend), truthg, scales[4], maskg
                        )
                        g_means.append(float(err_g.mean()))
                        g_p95s.append(hazen_p95(err_g))
                        seed_pool_rand[g].append(err_g)
                    per_freq_rand[freq][0].append(float(np.mean(g_means)))
                    per_freq_rand[freq][1].append(float(np.mean(g_p95s)))

            p1 = np.concatenate(seed_pool_1x)
            pr = np.concatenate(seed_pool_rx)
            pg = [np.concatenate(seed_pool_rand[g]) for g in GRID_SEEDS]
            pooled_orig[0].append(float(p1.mean()))
            pooled_orig[1].append(hazen_p95(p1))
            pooled_res[0].append(float(pr.mean()))
            pooled_res[1].append(hazen_p95(pr))
            pg_means = [float(arr.mean()) for arr in pg]
            pooled_rand[0].append(float(np.mean(pg_means)))
            pooled_rand[1].append(float(np.mean([hazen_p95(arr) for arr in pg])))
            across_grid_sds.append(float(np.std(pg_means, ddof=1)))

        report[tag] = {
            "paper_name": paper_name,
            "per_frequency": {
                str(f): {
                    "original_1x": summarize_five_seeds(*per_freq_orig[f]),
                    **(
                        {
                            "resampled_rx": summarize_five_seeds(*per_freq_res[f]),
                            "random_1_to_r": summarize_five_seeds(*per_freq_rand[f]),
                        }
                        if f in per_freq_res
                        else {}
                    ),
                }
                for f in N87_FREQ_LENGTHS
            },
            "pooled_320_to_50khz": {
                "original_1x": summarize_five_seeds(*pooled_orig),
                "resampled_rx": summarize_five_seeds(*pooled_res),
                "random_1_to_r": summarize_five_seeds(*pooled_rand),
                "mean_across_grid_sd_pp": float(np.mean(across_grid_sds)),
            },
        }

    def _fmt_cell(s: dict) -> str:
        return f"{s['mean_pct']:.3f}+/-{s['mean_sd_pp']:.3f} ({s['p95_pct']:.3f}+/-{s['p95_sd_pp']:.3f})"

    print("\n=== Table IV Per-Frequency Results (Mean+/-SD (P95+/-SD), %) ===")
    print(f"{'Freq (kHz)':10s} | {'Model':14s} | {'1x':>31s} | {'rx':>31s} | {'1-r':>31s}")
    print("-" * 128)
    for freq in N87_FREQ_LENGTHS:
        f_key = str(freq)
        for tag in args.models:
            pf = report[tag]["per_frequency"][f_key]
            c1 = _fmt_cell(pf["original_1x"])
            cr = _fmt_cell(pf["resampled_rx"]) if "resampled_rx" in pf else "---"
            cg = _fmt_cell(pf["random_1_to_r"]) if "random_1_to_r" in pf else "---"
            print(f"{f_key:10s} | {report[tag]['paper_name']:14s} | {c1:>31s} | {cr:>31s} | {cg:>31s}")

    print(f"\n=== Table IV Pooled 320-50 kHz (682 sequences) ===")
    print(f"{'Model':14s} | {'1x Mean+/-SD (P95+/-SD)':>31s} | {'rx Mean+/-SD (P95+/-SD)':>31s} | {'1-r Mean+/-SD (P95+/-SD)':>31s} | {'Grid SD (pp)':>12s}")
    print("-" * 131)
    for tag in args.models:
        p = report[tag]["pooled_320_to_50khz"]
        s1 = _fmt_cell(p["original_1x"])
        sr = _fmt_cell(p["resampled_rx"])
        sg = _fmt_cell(p["random_1_to_r"])
        print(f"{report[tag]['paper_name']:14s} | {s1:>31s} | {sr:>31s} | {sg:>31s} | {p['mean_across_grid_sd_pp']:12.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
