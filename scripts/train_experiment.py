"""CUDA-only CLI entry point for three-stage training and 13-point Stage-3 lr3 validation selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rategru.models import PAPER_MODEL_SPECS
from training import LR3_GRID, require_cuda_training_environment, run_three_stage_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Prepared physical cache directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Run output directory")
    parser.add_argument("--variant", required=True, choices=sorted(PAPER_MODEL_SPECS), help="Model variant tag")
    parser.add_argument("--scheme", default="SS", choices=["SS", "MM", "fixed"], help="Time-step normalization")
    parser.add_argument("--seed", type=int, default=42, help="Training random seed")
    parser.add_argument(
        "--lr3",
        nargs="*",
        type=float,
        default=None,
        help="Optional Stage-3 lr3 list (defaults to the full 13-point grid in Table I)",
    )
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=None,
        help="Optional Stage-1/2 (or source-material transfer) checkpoint to skip Stages 1-2",
    )
    parser.add_argument(
        "--transfer-10x",
        action="store_true",
        help="Scale Stage-3 epoch and patience limits tenfold (1500 / 40 / 120), as used for small-sample Material A fine-tuning",
    )
    args = parser.parse_args()

    require_cuda_training_environment()
    lr3_list = list(LR3_GRID) if not args.lr3 else list(args.lr3)
    result = run_three_stage_training(
        args.cache_dir,
        args.output_dir,
        args.variant,
        scheme=args.scheme,
        seed=args.seed,
        lr3_candidates=lr3_list,
        pretrained_checkpoint=args.pretrained_checkpoint,
        transfer_10x=args.transfer_10x,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
