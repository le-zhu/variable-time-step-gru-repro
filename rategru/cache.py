"""Immutable physical B/H cache builder, sequence splits, and training-only normalization."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from itertools import zip_longest
import json
from math import hypot
from pathlib import Path
import re
import tempfile
from typing import Optional, Union

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch

MAGNETX_EXPECTED_ROWS = {
    "3F4": 11100,
    "N87": 12617,
    "N27": 12844,
    "N49": 7190,
    "78": 10726,
    "77": 11909,
    "3C94": 10413,
    "3C90": 17269,
    "N30": 12105,
    "3E6": 10583,
}
MAGNETX_MATERIALS = ("N87", "N49", "3C94", "3E6", "78", "3F4", "77", "N30", "N27", "3C90")
MC2_MATERIALS = ("A", "B", "C", "D", "E")
MC2_PUBLIC_NAMES = {"A": "3C92", "B": "3C95", "C": "FEC007", "D": "FEC014", "E": "T37"}
N87_FREQ_LENGTHS = {800: 2016, 500: 3216, 320: 5008, 200: 8015, 125: 12816, 80: 20016, 50: 32016}


def read_csv_row(line: str) -> np.ndarray:
    """Parse one comma-separated numeric waveform row, dropping blank/NaN cells."""
    line = line.strip().rstrip(",")
    if not line:
        return np.empty(0, dtype=np.float32)
    if ",," in line:
        line = ",".join(token for token in line.split(",") if token.strip())
    arr = np.fromstring(line, sep=",", dtype=np.float32)
    if len(arr) != line.count(",") + 1 or np.isinf(arr).any():
        raise ValueError("Malformed or infinite sample in CSV waveform row")
    return arr[~np.isnan(arr)]


def split_indices(total_size: int, val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 42):
    """Sequence-level 80/10/10 partition with fixed split seed decoupled from training seeds."""
    if total_size < 3:
        raise ValueError("Dataset size must be >= 3 for train/validation/test split")
    val_size = max(1, int(total_size * val_ratio))
    test_size = max(1, int(total_size * test_ratio))
    train_size = total_size - val_size - test_size
    if train_size < 1:
        raise ValueError("Training split must contain at least one sequence")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_size)
    test_idx = perm[:test_size]
    val_idx = perm[test_size : test_size + val_size]
    train_idx = perm[test_size + val_size :]
    return train_idx, val_idx, test_idx


def fit_stats(raw: np.ndarray, offsets: np.ndarray, rows: np.ndarray, fixed: bool, temperatures: np.ndarray) -> dict:
    """Fit normalization statistics exclusively over the training sequences."""
    means, variances, slope_ms = [], [], []
    low, high, max_stride = np.inf, -np.inf, 0
    for row in rows:
        item = raw[offsets[row] : offsets[row + 1]]
        stride = 1 if fixed else (len(item) + 3999) // 4000
        b, h = item[::stride].astype(np.float64).T
        t = float(temperatures[row])
        features = np.stack((b[:-1], h[:-1]))
        means.append([*features.mean(1), t])
        variances.append([*features.var(1), 0.0])
        slope = np.diff(b) / stride
        slope3 = slope.copy()
        slope3[1:] = (slope[:-1] + slope[1:]) * 0.5
        slope_ms.append([np.mean(slope**2), np.mean(slope3**2)])
        max_stride = max(max_stride, stride)
        low, high = min(low, h.min()), max(high, h.max())
    mean = np.mean(means, axis=0)
    sd = np.sqrt(np.mean(variances, axis=0) + np.var(means, axis=0))
    if not np.all(sd > 0):
        raise ValueError("Training normalization has a zero or invalid scale")
    return {
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "h_peak": float(max(high - mean[1], mean[1] - low)),
        "slope": (np.sqrt(np.mean(slope_ms, axis=0)) / sd[0]).tolist(),
        "max_stride": int(max_stride),
    }


def rms_scales(stats: dict, scheme: str) -> tuple[float, ...]:
    """Return (mean_b, mean_h, mean_t, rms_b, rms_h, sd_t, c_in, c_up).

    B and H divide directly by their training-set RMS (preserving physical zero),
    and temperature T uses training-set z-score standardization.
    """
    if scheme not in ("SS", "MM", "fixed"):
        raise ValueError(f"Unsupported normalization scheme '{scheme}'")
    mean_b, mean_h, mean_t = stats["mean"]
    sd_b, sd_h, sd_t = stats["sd"]
    rms_b, rms_h = hypot(sd_b, mean_b), hypot(sd_h, mean_h)
    standard = stats["slope"][0] * sd_b / rms_b
    maximum = 1.0 / stats["max_stride"]
    if scheme == "fixed":
        cin, cup = 1.0, 1.0
    else:
        cin = maximum if scheme == "MM" else standard
        cup = standard if scheme == "SS" else maximum
    return (0.0, 0.0, float(mean_t), float(rms_b), float(rms_h), float(sd_t), float(cin), float(cup))


class OfficialParentMatcher:
    """Detect and exclude any parent training sequence overlapping official 1000-pt test windows."""

    def __init__(self, windows_b: np.ndarray, temperatures: np.ndarray, radius: float = 4e-6) -> None:
        self.windows = np.asarray(windows_b, dtype=np.float32)
        self.temperature = np.asarray(temperatures, dtype=np.float64).reshape(-1)
        if self.windows.ndim != 2 or self.windows.shape != (len(self.temperature), 1000):
            raise ValueError(f"Expected (N, 1000) official B windows, got {self.windows.shape}")
        if not np.isfinite(self.windows).all() or not np.isfinite(self.temperature).all():
            raise ValueError("Official test windows contain non-finite B or T values")
        self.matches: dict[int, list[tuple[int, int]]] = {}
        self.anchor = np.array([0, 37, 193, 611, 999])
        self.tree = cKDTree(self.windows[:, self.anchor])
        self.radius = float(radius)

    @classmethod
    def from_directory(cls, directory: Path, material: str) -> Optional["OfficialParentMatcher"]:
        csv_b = directory / f"{material}_True_B_seq.csv"
        csv_t = directory / f"{material}_True_T.csv"
        if csv_b.is_file() and csv_t.is_file():
            b = np.loadtxt(csv_b, delimiter=",", ndmin=2, dtype=np.float32)
            t = np.loadtxt(csv_t, delimiter=",", ndmin=1, dtype=np.float64)
            return cls(b, t)
        for h5_name in (f"{material}_Testing_Padded.h5", f"Material {material}_Testing_Padded.h5"):
            h5_p = directory / h5_name
            if h5_p.is_file():
                with h5py.File(h5_p, "r") as fp:
                    t = np.asarray(fp["T"][()], dtype=np.float64).reshape(-1)
                    b = np.asarray(fp["B_seq"][()], dtype=np.float32)
                    if b.shape[0] != len(t) and b.shape[1] == len(t):
                        b = b.T
                return cls(b, t)
        return None

    def scan(self, row: int, b: np.ndarray, temp: float) -> None:
        n = len(b) - 999
        for start in range(0, n, 32768):
            idx = np.arange(start, min(start + 32768, n))
            anchors = b[idx[:, None] + self.anchor]
            groups = self.tree.query_ball_point(anchors, self.radius, p=np.inf, return_length=True)
            for j in np.flatnonzero(groups):
                off = int(idx[j])
                for w in self.tree.query_ball_point(anchors[j], self.radius, p=np.inf):
                    if abs(self.temperature[w] - temp) < 1e-4 and np.max(np.abs(self.windows[w] - b[off : off + 1000])) <= self.radius:
                        self.matches.setdefault(int(w), []).append((int(row), off))


def prepare_material_cache(
    source_dir: Union[str, Path],
    dest_dir: Union[str, Path],
    material: str,
    *,
    official_dir: Optional[Union[str, Path]] = None,
    split_seed: int = 42,
) -> Path:
    """Build an immutable physical cache (bh.f32, index.npz, manifest.json) from raw CSV triples."""
    source = Path(source_dir)
    dest = Path(dest_dir)
    if dest.exists():
        raise FileExistsError(f"Destination cache already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    is_mat_a = material == "A"
    pattern = re.compile(re.escape(material) + r"_(\d+)_B\.csv")
    if is_mat_a:
        prefixes = sorted(
            (f.name[:-6] for f in source.iterdir() if pattern.fullmatch(f.name)),
            key=lambda s: int(s.split("_")[1]),
        )
        if len(prefixes) != 7:
            raise ValueError(f"Expected 7 frequency groups for Material A, found {prefixes}")
    else:
        prefixes = sorted(f.name[:-6] for f in source.iterdir() if pattern.fullmatch(f.name))
    if not prefixes:
        raise ValueError(f"No matched {material}_*_B/H/T.csv triples found in {source}")

    off_root = Path(official_dir) if official_dir is not None else source
    official = OfficialParentMatcher.from_directory(off_root, material) if material in MC2_MATERIALS else None
    if material in ("B", "C", "D", "E") and official is None:
        raise FileNotFoundError(
            f"Material {material} cache construction requires official test B/T windows "
            f"({material}_True_B_seq.csv / {material}_True_T.csv or {material}_Testing_Padded.h5) "
            "to enforce zero parent-sequence overlap."
        )

    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        out = Path(staging) / "cache"
        out.mkdir()
        offsets = [0]
        temperatures = []
        group_ids = []
        skipped = 0
        sha = hashlib.sha256()

        with (out / "bh.f32").open("wb") as stream:
            for g_idx, prefix in enumerate(prefixes, start=1):
                with ExitStack() as stack:
                    handles = [
                        stack.enter_context((source / f"{prefix}_{ch}.csv").open(encoding="utf-8-sig"))
                        for ch in ("B", "H", "T")
                    ]
                    for lines in zip_longest(*handles):
                        if any(line is None for line in lines):
                            raise ValueError(f"Unequal B/H/T row counts in {prefix}")
                        b, h, t = map(read_csv_row, lines)
                        if not len(b) or len(h) != len(b) or not len(t):
                            skipped += 1
                            continue
                        if not np.isfinite(b).all() or not np.isfinite(h).all() or not np.isfinite(t[0]) or len(b) < 1000:
                            raise ValueError(f"Invalid or short (<1000 samples) waveform row in {prefix}")
                        if official is not None:
                            official.scan(len(temperatures), b, float(t[0]))
                        bh = np.column_stack((b, h)).astype(np.float32)
                        stream.write(memoryview(bh))
                        sha.update(memoryview(bh))
                        offsets.append(offsets[-1] + len(b))
                        temperatures.append(float(t[0]))
                        group_ids.append(g_idx)

        n = len(temperatures)
        if material in MAGNETX_EXPECTED_ROWS and n != MAGNETX_EXPECTED_ROWS[material]:
            raise ValueError(f"{material}: expected {MAGNETX_EXPECTED_ROWS[material]} sequences, found {n}")
        if is_mat_a and n != 105:
            raise ValueError(f"Material A: expected 105 sequences, found {n}")

        offsets_arr = np.asarray(offsets, dtype=np.int64)
        temps_arr = np.asarray(temperatures, dtype=np.float32)
        excluded = sorted({r for hits in official.matches.values() for r, _ in hits}) if official is not None else []

        if is_mat_a:
            if excluded:
                raise ValueError(f"Unexpected official test overlap in Material A: {excluded}")
            g_arr = np.asarray(group_ids, dtype=np.int64)
            rng = np.random.default_rng(split_seed)
            train_parts, val_parts = [], []
            for g_idx in range(1, 8):
                rows = np.flatnonzero(g_arr == g_idx)
                if len(rows) != 15:
                    raise ValueError(f"Material A group {g_idx} has {len(rows)} rows (expected 15)")
                perm = rng.permutation(rows)
                val_parts.append(np.sort(perm[:2]))
                train_parts.append(np.sort(perm[2:]))
            splits = {
                "train": np.sort(np.concatenate(train_parts)).astype(np.int64),
                "val": np.sort(np.concatenate(val_parts)).astype(np.int64),
                "test": np.empty(0, dtype=np.int64),
            }
            np.savez(out / "index.npz", offsets=offsets_arr, temperatures=temps_arr, group_ids=g_arr, **splits)
        else:
            excluded_set = set(excluded)
            raw_splits = split_indices(n, 0.1, 0.1, split_seed)
            splits = {
                k: np.asarray([i for i in idx if i not in excluded_set], dtype=np.int64)
                for k, idx in zip(("train", "val", "test"), raw_splits)
            }
            np.savez(out / "index.npz", offsets=offsets_arr, temperatures=temps_arr, **splits)

        raw = np.memmap(out / "bh.f32", mode="r", dtype=np.float32, shape=(int(offsets_arr[-1]), 2))
        stats = {
            key: fit_stats(raw, offsets_arr, splits["train"], fixed, temps_arr)
            for key, fixed in (("fixed", True), ("resampled", False))
        }
        del raw

        sha.update((out / "index.npz").read_bytes())
        manifest = {
            "schema": 1,
            "material": material,
            "source": prefixes,
            "rows": n,
            "skipped": skipped,
            "digest": sha.hexdigest(),
            "stats": stats,
            "split_sizes": {k: int(len(v)) for k, v in splits.items()},
            "excluded_parents": excluded,
        }
        if material in MC2_PUBLIC_NAMES:
            manifest["public_material"] = MC2_PUBLIC_NAMES[material]
        if is_mat_a:
            manifest["rms_scales_ss"] = list(rms_scales(stats["resampled"], "SS"))
            manifest["split_rule"] = f"stratified_by_frequency_group_2_per_group_no_test_seed_{split_seed}"
        if official is not None:
            manifest["official_windows"] = int(len(official.windows))
            manifest["matched_windows"] = int(len(official.matches))
            manifest["absolute_B_tolerance_T"] = official.radius
            (out / "official_matches.json").write_text(json.dumps(official.matches, indent=2), encoding="utf-8")

        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        out.rename(dest)
    return dest


@dataclass
class PhysicalDataset:
    """In-memory or device-resident physical B/H/T dataset loaded from an immutable cache."""

    raw: torch.Tensor
    temp: torch.Tensor
    offsets: np.ndarray
    splits: dict[str, np.ndarray]
    manifest: dict

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
        *,
        verify_digest: bool = False,
    ) -> "PhysicalDataset":
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if verify_digest:
            with (path / "bh.f32").open("rb") as fh:
                digest = hashlib.file_digest(fh, "sha256")
            digest.update((path / "index.npz").read_bytes())
            if digest.hexdigest() != manifest["digest"]:
                raise ValueError(f"Cache digest mismatch in {path}")
        with np.load(path / "index.npz") as index:
            offsets = index["offsets"]
            splits = {s: index[s] for s in ("train", "val", "test")}
            temp = torch.from_numpy(index["temperatures"]).to(device=device, dtype=torch.float32)
        if manifest.get("schema") != 1 or (path / "bh.f32").stat().st_size != 8 * int(offsets[-1]):
            raise ValueError(f"Incomplete or incompatible cache in {path}")
        raw_np = np.memmap(path / "bh.f32", mode="r", dtype=np.float32, shape=(int(offsets[-1]), 2))
        raw = torch.from_numpy(np.array(raw_np, copy=True)).to(device=device)
        del raw_np
        return cls(raw=raw, temp=temp, offsets=offsets, splits=splits, manifest=manifest)

    def scales(self, grid_kind: str, scheme: str) -> tuple[float, ...]:
        if grid_kind not in ("fixed", "resampled"):
            raise ValueError(f"grid_kind must be 'fixed' or 'resampled', got '{grid_kind}'")
        return rms_scales(self.manifest["stats"][grid_kind], scheme)
