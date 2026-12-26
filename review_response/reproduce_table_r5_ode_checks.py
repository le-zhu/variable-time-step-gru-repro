"""Reproduce Supplementary Table R5 (RateGRU-HC vs. Dopri5 ODE-RNN vs. 1-step Euler ODE-RNN) and ODE-RNN validation diagnostics."""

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

COMPARE_MODELS = ("hardcut", "ode", "ode_euler")
SEEDS = (42, 43, 44, 45, 46)
GRID_SEEDS = (42, 43, 44, 45)


@torch.inference_mode()
def evaluate_table_r5(data: PhysicalDataset, dev: torch.device, backend: str) -> dict:
    test_ids = data.splits["test"]
    test_lengths = np.diff(data.offsets)[test_ids]
    rand_coords = {
        freq: {g: random_positions(length, (length + 3999) // 4000, g, int((test_lengths == length).sum())) for g in GRID_SEEDS}
        for freq, length in N87_FREQ_LENGTHS.items()
        if (length + 3999) // 4000 > 1
    }

    report = {}
    for tag in COMPARE_MODELS:
        report[tag] = {}
        for scheme in ("SS", "MM"):
            orig_m, orig_p, res_m, res_p = [], [], [], []
            for seed in SEEDS:
                model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme=scheme, seed=seed, device=dev)
                scales = cfg["scales"]
                e1 = np.full(len(test_ids), np.nan, dtype=np.float64)
                er = np.full(len(test_ids), np.nan, dtype=np.float64)
                for _freq, length in N87_FREQ_LENGTHS.items():
                    pos = np.flatnonzero(test_lengths == length)
                    stride = (length + 3999) // 4000
                    for fac, arr in ((1, e1), (stride, er)):
                        if fac == 1 or stride > 1:
                            ticks = np.arange(0, length, fac, dtype=np.int64)
                            for start in range(0, len(pos), 64):
                                sl = pos[start : start + 64]
                                x, tf, lens, mask, truth = build_grid_batch(
                                    data.raw, data.temp, data.offsets, test_ids[sl], [ticks] * len(sl), scales
                                )
                                y = rollout_batch(model, x, tf, lens, backend=backend)
                                arr[sl] = sequence_relative_errors_pct(y, truth, scales[4], mask)
                        else:
                            arr[pos] = e1[pos]
                if not (np.isfinite(e1).all() and np.isfinite(er).all()):
                    raise RuntimeError(f"Unpopulated or non-finite sequence errors in Table R5 ({tag}, {scheme}, seed={seed})")
                orig_m.append(float(e1.mean()))
                orig_p.append(hazen_p95(e1))
                res_m.append(float(er.mean()))
                res_p.append(hazen_p95(er))
            report[tag][f"overall_{scheme}_16mhz"] = summarize_five_seeds(orig_m, orig_p)
            report[tag][f"overall_{scheme}_resampled"] = summarize_five_seeds(res_m, res_p)

        # Grid generalization under RMS-slope (SS)
        p1_m, p1_p, pr_m, pr_p, pg_m, pg_p = [], [], [], [], [], []
        coarse = {(80, 16): [], (80, 32): [], (50, 16): [], (50, 32): []}
        for seed in SEEDS:
            model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme="SS", seed=seed, device=dev)
            scales = cfg["scales"]
            s1, sr = [], []
            sg = {g: [] for g in GRID_SEEDS}
            for freq, length in N87_FREQ_LENGTHS.items():
                stride = (length + 3999) // 4000
                if stride <= 1:
                    continue
                g_ids = test_ids[test_lengths == length]
                for fac, dest in ((1, s1), (stride, sr)):
                    ticks = [np.arange(0, length, fac, dtype=np.int64)] * len(g_ids)
                    x, tf, lens, mask, truth = build_grid_batch(data.raw, data.temp, data.offsets, g_ids, ticks, scales)
                    dest.append(sequence_relative_errors_pct(rollout_batch(model, x, tf, lens, backend=backend), truth, scales[4], mask))
                for g in GRID_SEEDS:
                    xg, tfg, lensg, maskg, truthg = build_grid_batch(
                        data.raw, data.temp, data.offsets, g_ids, rand_coords[freq][g], scales
                    )
                    sg[g].append(sequence_relative_errors_pct(rollout_batch(model, xg, tfg, lensg, backend=backend), truthg, scales[4], maskg))
                if freq in (80, 50):
                    for c_fac in (16, 32):
                        tc = [np.arange(0, length, c_fac, dtype=np.int64)] * len(g_ids)
                        xc, tfc, lensc, maskc, truthc = build_grid_batch(data.raw, data.temp, data.offsets, g_ids, tc, scales)
                        ec = sequence_relative_errors_pct(rollout_batch(model, xc, tfc, lensc, backend=backend), truthc, scales[4], maskc)
                        coarse[(freq, c_fac)].append(float(ec.mean()))

            c1, cr = np.concatenate(s1), np.concatenate(sr)
            cg = [np.concatenate(sg[g]) for g in GRID_SEEDS]
            p1_m.append(float(c1.mean()))
            p1_p.append(hazen_p95(c1))
            pr_m.append(float(cr.mean()))
            pr_p.append(hazen_p95(cr))
            pg_m.append(float(np.mean([a.mean() for a in cg])))
            pg_p.append(float(np.mean([hazen_p95(a) for a in cg])))

        report[tag]["pooled_320_50_1x"] = summarize_five_seeds(p1_m, p1_p)
        report[tag]["pooled_320_50_rx"] = summarize_five_seeds(pr_m, pr_p)
        report[tag]["pooled_320_50_rand"] = summarize_five_seeds(pg_m, pg_p)
        report[tag]["coarse_means_pct"] = {f"{f}kHz_{c}x": float(np.mean(vals)) for (f, c), vals in coarse.items()}
    return report


@torch.inference_mode()
def run_ode_validation_diagnostics(data: PhysicalDataset, dev: torch.device, backend: str) -> dict:
    """Reproduce the common-instant (99 + j*r) and tight Dopri5 tolerance (1e-5/1e-6) validation diagnostics."""
    val_ids = data.splits["val"]
    val_lengths = np.diff(data.offsets)[val_ids]

    common_penalties = {}
    for tag in ("hardcut", "ode"):
        penalties = []
        for seed in SEEDS:
            model, cfg, _ = load_released_checkpoint(material="N87", variant=tag, scheme="SS", seed=seed, device=dev)
            scales = cfg["scales"]
            dense_errs, stride_errs = [], []
            for _freq, length in N87_FREQ_LENGTHS.items():
                stride = (length + 3999) // 4000
                if stride <= 1:
                    continue
                g_ids = val_ids[val_lengths == length]
                common_ticks = np.arange(99 + stride, length, stride, dtype=np.int64)

                # Dense 1x rollout from identical 100-pt prefix 0..99, scored only at 99 + j*r
                dense_coords = [np.arange(0, length, 1, dtype=np.int64)] * len(g_ids)
                xd, tfd, lensd, _md, truthd = build_grid_batch(data.raw, data.temp, data.offsets, g_ids, dense_coords, scales)
                yd = rollout_batch(model, xd, tfd, lensd, backend=backend)
                mask_d = torch.zeros((len(g_ids), length), dtype=torch.bool, device=dev)
                mask_d[:, common_ticks] = True
                dense_errs.append(sequence_relative_errors_pct(yd, truthd, scales[4], mask_d))

                # Stride-r suffix rollout from identical 100-pt prefix 0..99, scored at 99 + j*r
                stride_grid = np.r_[np.arange(0, 99, dtype=np.int64), np.arange(99, length, stride, dtype=np.int64)]
                xs, tfs, lenss, masks, truths = build_grid_batch(
                    data.raw, data.temp, data.offsets, g_ids, [stride_grid] * len(g_ids), scales
                )
                ys = rollout_batch(model, xs, tfs, lenss, backend=backend)
                stride_errs.append(sequence_relative_errors_pct(ys, truths, scales[4], masks))

            d_all = np.concatenate(dense_errs)
            s_all = np.concatenate(stride_errs)
            penalties.append(float(d_all.mean() - s_all.mean()))
        arr = np.asarray(penalties, dtype=np.float64)
        common_penalties[tag] = {"mean_penalty_pp": float(arr.mean()), "sd_penalty_pp": float(arr.std(ddof=1))}

    # Tight Dopri5 tolerance check (rtol=1e-5, atol=1e-6 vs default 1e-3/1e-4) across native & resampled validation grids
    orig_full_def, orig_full_tgt = [], []
    orig_suf_def, orig_suf_tgt = [], []
    res_suf_def, res_suf_tgt = [], []
    for seed in SEEDS:
        model, cfg, _ = load_released_checkpoint(material="N87", variant="ode", scheme="SS", seed=seed, device=dev)
        scales = cfg["scales"]
        ef_d = np.full(len(val_ids), np.nan, dtype=np.float64)
        ef_t = np.full(len(val_ids), np.nan, dtype=np.float64)
        es_d = np.full(len(val_ids), np.nan, dtype=np.float64)
        es_t = np.full(len(val_ids), np.nan, dtype=np.float64)
        er_d = np.full(len(val_ids), np.nan, dtype=np.float64)
        er_t = np.full(len(val_ids), np.nan, dtype=np.float64)
        for _freq, length in N87_FREQ_LENGTHS.items():
            pos = np.flatnonzero(val_lengths == length)
            stride = (length + 3999) // 4000
            ticks_1x = [np.arange(0, length, 1, dtype=np.int64)] * len(pos)
            x1, tf1, lens1, mask1, truth1 = build_grid_batch(data.raw, data.temp, data.offsets, val_ids[pos], ticks_1x, scales)
            full_mask = torch.arange(length, device=dev)[None, :] > 0
            yd1 = rollout_batch(model, x1, tf1, lens1, backend=backend, rtol=1e-3, atol=1e-4)
            yt1 = rollout_batch(model, x1, tf1, lens1, backend=backend, rtol=1e-5, atol=1e-6)
            ef_d[pos] = sequence_relative_errors_pct(yd1, truth1, scales[4], full_mask)
            ef_t[pos] = sequence_relative_errors_pct(yt1, truth1, scales[4], full_mask)
            es_d[pos] = sequence_relative_errors_pct(yd1, truth1, scales[4], mask1)
            es_t[pos] = sequence_relative_errors_pct(yt1, truth1, scales[4], mask1)

            if stride > 1:
                ticks_rx = [np.arange(0, length, stride, dtype=np.int64)] * len(pos)
                xr, tfr, lensr, maskr, truthr = build_grid_batch(data.raw, data.temp, data.offsets, val_ids[pos], ticks_rx, scales)
                ydr = rollout_batch(model, xr, tfr, lensr, backend=backend, rtol=1e-3, atol=1e-4)
                ytr = rollout_batch(model, xr, tfr, lensr, backend=backend, rtol=1e-5, atol=1e-6)
                er_d[pos] = sequence_relative_errors_pct(ydr, truthr, scales[4], maskr)
                er_t[pos] = sequence_relative_errors_pct(ytr, truthr, scales[4], maskr)
            else:
                er_d[pos] = es_d[pos]
                er_t[pos] = es_t[pos]

        for arr in (ef_d, ef_t, es_d, es_t, er_d, er_t):
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite or unpopulated validation diagnostic errors (seed={seed})")
        orig_full_def.append(float(ef_d.mean()))
        orig_full_tgt.append(float(ef_t.mean()))
        orig_suf_def.append(float(es_d.mean()))
        orig_suf_tgt.append(float(es_t.mean()))
        res_suf_def.append(float(er_d.mean()))
        res_suf_tgt.append(float(er_t.mean()))

    shifts = {
        "native_full_sequence_shift_pp": abs(float(np.mean(orig_full_tgt) - np.mean(orig_full_def))),
        "native_unknown_suffix_shift_pp": abs(float(np.mean(orig_suf_tgt) - np.mean(orig_suf_def))),
        "resampled_unknown_suffix_shift_pp": abs(float(np.mean(res_suf_tgt) - np.mean(res_suf_def))),
    }
    shifts["max_mean_shift_pp"] = max(shifts.values())
    return {
        "common_target_instants_654_val_rows": common_penalties,
        "dopri5_tight_tolerance_shifts_pp": shifts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--run-validation-checks", action="store_true", help="Also run ODE-RNN tolerance and common-instant validation diagnostics")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    payload = {"table_r5": evaluate_table_r5(data, dev, args.backend)}

    for key in ("overall_SS_16mhz", "overall_SS_resampled", "overall_MM_16mhz", "overall_MM_resampled", "pooled_320_50_1x", "pooled_320_50_rx", "pooled_320_50_rand"):
        cells = []
        for tag in COMPARE_MODELS:
            s = payload["table_r5"][tag][key]
            cells.append(f"{s['mean_pct']:.3f} +/- {s['mean_sd_pp']:.3f} / {s['p95_pct']:.3f}".rjust(26))
        print(f"{key:24s} | " + " | ".join(cells))
    for freq in (80, 50):
        cells = []
        for tag in COMPARE_MODELS:
            cm = payload["table_r5"][tag]["coarse_means_pct"]
            cells.append(f"{cm[f'{freq}kHz_16x']:.3f} / {cm[f'{freq}kHz_32x']:.3f}".rjust(26))
        print(f"{f'{freq}kHz_coarse_16x_32x':24s} | " + " | ".join(cells))

    if args.run_validation_checks:
        checks = run_ode_validation_diagnostics(data, dev, args.backend)
        payload["ode_validation_checks"] = checks
        print("\nODE-RNN Validation Diagnostics:", json.dumps(checks, indent=2))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
