"""Reproduce Table VII: RateGRU-HC SRE and NERE (%) on the five official MagNet Challenge 2 test materials (A-E)."""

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

from rategru.cache import MC2_MATERIALS
from rategru.features import irregular_features
from rategru.metrics import load_official_mc2_benchmark, score_official_mc2_predictions
from rategru.registry import load_manifest, load_released_checkpoint
from rategru.rollout import rollout_batch


@torch.inference_mode()
def predict_mc2_windows(model, gt, scales: list[float], device: torch.device, backend: str) -> np.ndarray:
    times = np.arange(gt.b_seq.shape[1], dtype=np.float64) / 16e6
    xs = np.stack(
        [
            irregular_features(b_row, np.nan_to_num(h_row, nan=0.0), float(t_val), times, scales)
            for b_row, h_row, t_val in zip(gt.b_seq, gt.h_padded, gt.temperature)
        ]
    )
    pred = gt.h_padded.copy()
    scale_h = float(scales[4])
    for start in range(0, len(xs), 64):
        sl = slice(start, start + 64)
        tensor = torch.from_numpy(xs[sl]).to(device)
        teacher = torch.as_tensor(gt.known_lengths[sl], dtype=torch.int32, device=device)
        lengths = torch.full_like(teacher, gt.b_seq.shape[1])
        y = rollout_batch(model, tensor, teacher, lengths, backend=backend).cpu().numpy() * scale_h
        pred[sl] = np.where(np.isfinite(gt.h_padded[sl]), gt.h_padded[sl], y)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--official-data-root",
        type=Path,
        required=True,
        help="Directory containing Material A .. Material E (or A .. E) official test files",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=Path,
        default=None,
        help="Optional separate directory holding official ground-truth H_seq / Loss files",
    )
    parser.add_argument("--materials", nargs="*", default=list(MC2_MATERIALS))
    parser.add_argument("--all-seeds", action="store_true", help="Also evaluate and summarize all five training seeds")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    manifest = load_manifest()
    report = {"validation_selected": {}, "five_seeds": {}}

    print(f"{'Material':10s} | {'Seed':>4s} | {'Rows':>5s} | {'SRE Mean / P95 (%)':>22s} | {'NERE Mean / P95 (%)':>22s}")
    print("-" * 76)

    for mat in args.materials:
        mat_dir = args.official_data_root / f"Material {mat}"
        if not mat_dir.is_dir():
            mat_dir = args.official_data_root / mat
        gt_dir = None
        if args.ground_truth_root is not None:
            gt_dir = args.ground_truth_root / mat
            if not gt_dir.is_dir():
                gt_dir = args.ground_truth_root / f"Material {mat}"

        gt = load_official_mc2_benchmark(mat_dir, mat, ground_truth_dir=gt_dir)
        mat_entries = sorted(
            [e for e in manifest["checkpoints"] if e["collection"] == "mc2_official" and e["material"] == mat],
            key=lambda e: int(e["seed"]),
        )
        best_entry = next(e for e in mat_entries if e.get("is_material_validation_best"))

        entries_to_run = mat_entries if args.all_seeds else [best_entry]
        per_seed = {}
        for entry in entries_to_run:
            model, cfg, _ = load_released_checkpoint(entry_id=entry["id"], device=dev)
            pred = predict_mc2_windows(model, gt, cfg["scales"], dev, args.backend)
            scored = score_official_mc2_predictions(gt, pred)
            clean_scored = {k: v for k, v in scored.items() if not k.endswith("_per_window_pct")}
            per_seed[str(entry["seed"])] = clean_scored
            if entry["id"] == best_entry["id"]:
                report["validation_selected"][mat] = {"seed": entry["seed"], "lr3": entry["lr3"], **clean_scored}
                sre_s = f"{scored['sre_mean_pct']:.3f} / {scored['sre_prefix_macro_p95_pct']:.3f}"
                nere_s = f"{scored['nere_mean_pct']:.3f} / {scored['nere_prefix_macro_p95_pct']:.3f}"
                print(f"{mat:10s} | {entry['seed']:4d} | {scored['rows']:5d} | {sre_s:>22s} | {nere_s:>22s}")

        if args.all_seeds:
            report["five_seeds"][mat] = per_seed

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
