"""Verify SHA-256 checksums, strict state_dict loading, and parameter counts for all released checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from rategru.metrics import count_parameters_and_macs
from rategru.registry import load_manifest, load_released_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-forward", action="store_true", help="Also run a dummy 8-step PyTorch rollout per model")
    args = parser.parse_args()

    manifest = load_manifest()
    entries = manifest["checkpoints"]
    counts = Counter(e["collection"] for e in entries)

    dummy_x = torch.zeros((2, 8, 6), dtype=torch.float32)
    dummy_x[:, :-1, 5] = 0.05
    dummy_tf = torch.tensor([3, 3], dtype=torch.int32)

    seen_variants = set()
    for entry in entries:
        model, cfg, _ = load_released_checkpoint(entry_id=entry["id"], device="cpu", verify_sha256=True)
        comp = count_parameters_and_macs(model, entry["variant"])
        if comp["parameters"] != cfg["parameters"]:
            raise RuntimeError(f"Parameter count mismatch in {entry['id']}")
        if args.smoke_forward or entry["variant"] not in seen_variants:
            with torch.inference_mode():
                out = model.rollout_pytorch(dummy_x, dummy_tf)
            if out.shape != (2, 8) or not torch.isfinite(out).all():
                raise RuntimeError(f"Smoke rollout failed for {entry['id']}")
            seen_variants.add(entry["variant"])

    print(f"Verified all {len(entries)} released checkpoints (SHA-256 + strict PyTorch state_dict load):")
    for coll, cnt in sorted(counts.items()):
        print(f"  {coll:20s}: {cnt:3d} checkpoints")
    print(f"Smoke-tested {len(seen_variants)} distinct model variants in pure PyTorch.")


if __name__ == "__main__":
    main()
