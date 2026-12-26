"""Convert raw MagNetX or MagNet Challenge 2 CSV files into an immutable physical cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rategru.cache import MAGNETX_MATERIALS, MC2_MATERIALS, PhysicalDataset, prepare_material_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--material",
        required=True,
        choices=[*MAGNETX_MATERIALS, *MC2_MATERIALS],
        help="Material identifier (ten MagNetX ferrites or official MC2 A-E)",
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing <Material>_*_B/H/T.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for physical cache")
    parser.add_argument(
        "--official-test-dir",
        type=Path,
        default=None,
        help="Optional directory with official test windows (defaults to --input-dir for Materials A-E)",
    )
    args = parser.parse_args()

    out = prepare_material_cache(
        args.input_dir,
        args.output_dir,
        args.material,
        official_dir=args.official_test_dir,
    )
    ds = PhysicalDataset.load(out, device="cpu", verify_digest=True)
    print(f"Prepared physical cache for {args.material} at {out}")
    print(f"  total sequences : {ds.manifest['rows']}")
    print(f"  split sizes     : {ds.manifest['split_sizes']}")
    print(f"  excluded parents: {len(ds.manifest.get('excluded_parents', []))}")
    print(f"  sha256 digest   : {ds.manifest['digest']}")


if __name__ == "__main__":
    main()
