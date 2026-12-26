"""Tests for sequence-level data splitting, normalization statistics, and CUDA training guard."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rategru.cache import fit_stats, rms_scales, split_indices
from rategru.features import irregular_features, random_positions
from training.cuda_driver import require_cuda_training_environment


def test_sequence_split_disjoint_and_deterministic():
    tr1, va1, te1 = split_indices(12617, 0.1, 0.1, seed=42)
    tr2, va2, te2 = split_indices(12617, 0.1, 0.1, seed=42)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(va1, va2)
    np.testing.assert_array_equal(te1, te2)
    assert len(tr1) == 10095 and len(va1) == 1261 and len(te1) == 1261
    assert len(set(tr1) & set(va1)) == 0
    assert len(set(tr1) & set(te1)) == 0
    assert len(set(va1) & set(te1)) == 0


def test_uncentered_bh_rms_and_temperature_zscore():
    rng = np.random.default_rng(7)
    raw = rng.normal(loc=0.05, scale=0.1, size=(6000, 2)).astype(np.float32)
    offsets = np.array([0, 2000, 4000, 6000], dtype=np.int64)
    temps = np.array([25.0, 50.0, 70.0], dtype=np.float32)
    stats = fit_stats(raw, offsets, np.array([0, 1], dtype=np.int64), fixed=False, temperatures=temps)
    scales_ss = rms_scales(stats, "SS")
    scales_mm = rms_scales(stats, "MM")
    assert scales_ss[0] == 0.0 and scales_ss[1] == 0.0
    assert abs(scales_ss[2] - 37.5) < 1e-5
    assert scales_ss[6] == scales_ss[7]
    assert scales_mm[6] == scales_mm[7]

    feats = irregular_features(raw[:20, 0], raw[:20, 1], 50.0, np.arange(20) / 16e6, scales_ss)
    assert feats.shape == (20, 6)
    assert np.isfinite(feats).all()


def test_random_positions_bounds():
    rows = random_positions(5008, max_step=2, seed=42, count=5)
    assert len(rows) == 5
    for r in rows:
        assert r[0] == 0 and r[-1] < 5008
        steps = np.diff(r)
        assert (steps >= 1).all() and (steps <= 2).all()


def test_cuda_training_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU"):
        require_cuda_training_environment()
