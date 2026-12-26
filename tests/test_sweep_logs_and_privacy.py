"""Verify sweep log completeness and absence of machine-specific paths or hardware UUIDs."""

from __future__ import annotations

import csv
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP_ROOT = REPO_ROOT / "sweep_logs"

LEAK_REGEX = re.compile(
    r"(/root/|/home/[A-Za-z0-9_.-]+/|[A-Za-z]:[/\\][Uu]sers[/\\]|/Users/[A-Za-z0-9_.-]+/|"
    r"GPU-[0-9a-fA-F]{8}|"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)


def test_sweep_manifest_completeness():
    csv_path = SWEEP_ROOT / "manifest.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 255
    for row in rows:
        done = int(row["completed_branches"])
        failed = int(row["failed_branches"])
        assert done + failed == 13
        assert done >= 1


def test_repository_zero_private_leaks():
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "output", "results", "runs", "caches", "raw"}
    text_exts = {".py", ".cu", ".md", ".json", ".csv", ".cff", ".txt", ".gitignore", ".gitattributes"}

    checked_files = 0
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        if path.suffix not in text_exts and path.name not in text_exts:
            continue
        # Do not trip on the regex literal inside this test file itself.
        if path.resolve() == Path(__file__).resolve():
            continue
        content = path.read_text(encoding="utf-8")
        m_leak = LEAK_REGEX.search(content)
        assert m_leak is None, f"Machine-specific path/UUID '{m_leak.group(0)}' found in {path.relative_to(REPO_ROOT)}"
        checked_files += 1

    assert checked_files > 3800
