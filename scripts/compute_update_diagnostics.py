"""Compute five-seed N87 50 kHz update-coefficient diagnostics across 1..30x downsampling (Section V-D, Fig. 9)."""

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

from rategru.cache import PhysicalDataset
from rategru.features import build_grid_batch
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

DIAG_MODELS = ("hardcut", "globalexp", "expcap", "dtscaled")
DEFAULT_FACTORS = (1, 5, 10, 15, 20, 25, 30)
SEEDS = (42, 43, 44, 45, 46)


@torch.inference_mode()
def compute_update_diagnostics(
    cache_dir: Path,
    *,
    factors=DEFAULT_FACTORS,
    seeds=SEEDS,
    device: str = "auto",
    backend: str = "auto",
) -> dict:
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    data = PhysicalDataset.load(cache_dir, device=dev)
    test_ids = data.splits["test"]
    test_lengths = np.diff(data.offsets)[test_ids]
    ids_50 = test_ids[test_lengths == 32016]
    if len(ids_50) != 23:
        raise ValueError(f"Expected 23 N87 50 kHz test sequences, found {len(ids_50)}")

    records = []
    for tag in DIAG_MODELS:
        for seed in seeds:
            model, cfg, entry = load_released_checkpoint(material="N87", variant=tag, scheme="SS", seed=seed, device=dev)
            paper_name = cfg["paper_name"]
            scales = cfg["scales"]
            stats_by_factor = {}

            for fac in factors:
                ticks = np.arange(0, 32016, int(fac), dtype=np.int64)
                x, tf, lens, mask, _truth = build_grid_batch(
                    data.raw, data.temp, data.offsets, ids_50, [ticks] * len(ids_50), scales
                )
                _y, alpha_steps, prod_steps = rollout_batch(
                    model, x, tf, lens, backend=backend, return_diagnostics=True
                )
                active = mask[:, 1:]
                alpha_vals = alpha_steps[active].detach().cpu().numpy().reshape(-1)
                mean_a = float(alpha_vals.mean(dtype=np.float64))
                med_a = float(np.median(alpha_vals))

                if tag == "globalexp":
                    stats_by_factor[str(int(fac))] = [mean_a, med_a]
                else:
                    prod_vals = prod_steps[active]
                    threshold = 0.8 if tag == "expcap" else 1.0
                    ratio = float((prod_vals > threshold).sum().item() / alpha_vals.size)
                    stats_by_factor[str(int(fac))] = [mean_a, med_a, ratio]

            records.append(
                {
                    "model": paper_name,
                    "variant": tag,
                    "seed": int(seed),
                    "checkpoint_sha256": entry["sha256"],
                    "stats": stats_by_factor,
                }
            )
    return {"factors": [int(f) for f in factors], "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--factors", nargs="*", type=int, default=list(DEFAULT_FACTORS))
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "update_coeff_50khz_per_seed.json",
        help="Destination JSON path consumed by figures.plot_fig9_update_diagnostics",
    )
    args = parser.parse_args()

    payload = compute_update_diagnostics(args.cache_dir, factors=args.factors, device=args.device, backend=args.backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for model_name in ("RateGRU-HC", "RateGRU-GE", "RateGRU-EC", "DtScaledGRU"):
        recs = [r for r in payload["records"] if r["model"] == model_name]
        f1 = str(payload["factors"][0])
        f_end = str(payload["factors"][-1])
        m1 = np.mean([r["stats"][f1][0] for r in recs])
        m_end = np.mean([r["stats"][f_end][0] for r in recs])
        extra = ""
        if len(recs[0]["stats"][f1]) == 3:
            r1 = 100.0 * np.mean([r["stats"][f1][2] for r in recs])
            r_end = 100.0 * np.mean([r["stats"][f_end][2] for r in recs])
            extra = f" | Ratio {f1}x={r1:.2f}%, {f_end}x={r_end:.2f}%"
        print(f"{model_name:14s} | Mean {f1}x={m1:.4f}, {f_end}x={m_end:.4f}{extra}")
    print(f"Saved per-seed diagnostics to {args.output}")


if __name__ == "__main__":
    main()
