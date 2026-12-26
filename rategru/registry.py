"""Checkpoint manifest lookup, SHA-256 verification, and strict model loading."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Optional, Union

import torch

from .models import instantiate_model, resolve_variant_tag

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
MANIFEST_PATH = CHECKPOINTS_DIR / "manifest.json"


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@lru_cache(maxsize=4)
def load_manifest(manifest_path: Optional[Union[str, Path]] = None) -> dict:
    path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def find_checkpoint_entry(
    *,
    entry_id: Optional[str] = None,
    material: Optional[str] = None,
    variant: Optional[str] = None,
    scheme: str = "SS",
    seed: Optional[int] = None,
    collection: Optional[str] = None,
    fixed_lr3: Optional[float] = None,
    manifest_path: Optional[Union[str, Path]] = None,
) -> dict:
    """Locate a checkpoint entry in checkpoints/manifest.json."""
    manifest = load_manifest(manifest_path)
    entries = manifest["checkpoints"]
    if entry_id is not None:
        for item in entries:
            if item["id"] == entry_id:
                return item
        raise KeyError(f"Checkpoint id '{entry_id}' not found in manifest")

    tag = resolve_variant_tag(variant) if variant is not None else None
    eff_scheme = "fixed" if tag in ("fixed", "duration") else scheme
    matches = []
    for item in entries:
        if collection is not None and item["collection"] != collection:
            continue
        if material is not None and item["material"] != material:
            continue
        if tag is not None and item["variant"] != tag:
            continue
        if item["scheme"] != eff_scheme:
            continue
        if seed is not None and int(item["seed"]) != int(seed):
            continue
        if fixed_lr3 is not None:
            if abs(float(item["lr3"]) - float(fixed_lr3)) > 1e-9:
                continue
        else:
            if not item.get("is_seed_selected", True):
                continue
        matches.append(item)

    if not matches:
        raise KeyError(
            f"No checkpoint matched material={material}, variant={variant}, "
            f"scheme={eff_scheme}, seed={seed}, collection={collection}, fixed_lr3={fixed_lr3}"
        )
    if len(matches) > 1 and seed is not None:
        # Prefer primary paper collections over review_response fixed-lr3 entries
        primary = [m for m in matches if m["collection"] != "review_response"]
        if len(primary) == 1:
            return primary[0]
    if len(matches) != 1:
        ids = [m["id"] for m in matches]
        raise KeyError(f"Ambiguous checkpoint query matched {len(matches)} entries: {ids}")
    return matches[0]


def load_released_checkpoint(
    *,
    entry_id: Optional[str] = None,
    material: Optional[str] = None,
    variant: Optional[str] = None,
    scheme: str = "SS",
    seed: Optional[int] = None,
    collection: Optional[str] = None,
    fixed_lr3: Optional[float] = None,
    device: Union[str, torch.device] = "cpu",
    verify_sha256: bool = True,
    manifest_path: Optional[Union[str, Path]] = None,
    **ode_kwargs,
):
    """Load a released checkpoint with strict state_dict verification."""
    root = Path(manifest_path).resolve().parent.parent if manifest_path is not None else REPO_ROOT
    entry = find_checkpoint_entry(
        entry_id=entry_id,
        material=material,
        variant=variant,
        scheme=scheme,
        seed=seed,
        collection=collection,
        fixed_lr3=fixed_lr3,
        manifest_path=manifest_path,
    )
    weight_path = root / entry["weights_path"]
    config_path = root / entry["config_path"]
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint weights: {weight_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint run_config.json: {config_path}")

    if verify_sha256:
        actual_sha = sha256_file(weight_path)
        if actual_sha != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {weight_path}: {actual_sha} != {entry['sha256']}")

    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    model, _case, _spec = instantiate_model(entry["variant"], entry["scheme"], **ode_kwargs)
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    return model, run_config, entry
