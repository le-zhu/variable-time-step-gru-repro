"""Verify manifest integrity, SHA-256 checksums, and strict loading across all released checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

from rategru.metrics import count_parameters_and_macs
from rategru.registry import MANIFEST_PATH, load_manifest, load_released_checkpoint, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_manifest_counts_and_collections():
    manifest = load_manifest()
    assert manifest["schema"] == 2
    entries = manifest["checkpoints"]
    assert len(entries) == manifest["counts"]["total_checkpoints"]

    n87 = [e for e in entries if e["collection"] == "n87"]
    mats = [e for e in entries if e["collection"] == "magnetx_materials"]
    mc2 = [e for e in entries if e["collection"] == "mc2_official"]
    rev = [e for e in entries if e["collection"] == "review_response"]

    assert len(n87) == 85
    assert len(mats) == 135
    assert len(mc2) == 25
    assert len(n87) + len(mats) + len(mc2) == 245
    assert len(rev) >= 10

    # Exactly one validation-best checkpoint flagged for each MC2 material A-E
    for mat in ("A", "B", "C", "D", "E"):
        flagged = [e for e in mc2 if e["material"] == mat and e.get("is_material_validation_best")]
        assert len(flagged) == 1


def test_all_checkpoints_sha256_and_strict_load():
    manifest = load_manifest(MANIFEST_PATH)
    for entry in manifest["checkpoints"]:
        w_path = REPO_ROOT / entry["weights_path"]
        c_path = REPO_ROOT / entry["config_path"]
        assert w_path.is_file(), f"Missing weight file: {w_path}"
        assert c_path.is_file(), f"Missing run_config: {c_path}"
        assert sha256_file(w_path) == entry["sha256"]

        cfg = json.loads(c_path.read_text(encoding="utf-8"))
        assert cfg["sha256"] == entry["sha256"]
        assert len(cfg["scales"]) == 8
        assert cfg["scales"][0] == 0.0 and cfg["scales"][1] == 0.0

        model, loaded_cfg, _ = load_released_checkpoint(entry_id=entry["id"], device="cpu", verify_sha256=False)
        comp = count_parameters_and_macs(model, entry["variant"])
        assert comp["parameters"] == loaded_cfg["parameters"]
