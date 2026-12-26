"""Feature construction for uniform, resampled, and irregular/nonuniform time grids."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


def random_positions(length: int, max_step: int, seed: int, count: int) -> list[np.ndarray]:
    """Generate random nonuniform sample index arrays with step lengths in [1, max_step]."""
    rng = np.random.default_rng(seed)
    carry = np.empty(0, dtype=np.int64)
    rows: list[np.ndarray] = []
    for _ in range(count):
        if len(carry) < length:
            carry = np.concatenate([carry, rng.integers(1, max_step + 1, length)])
        ticks = np.cumsum(carry[:length])
        stop = int(np.searchsorted(ticks, length))
        rows.append(np.r_[0, ticks[:stop]])
        carry = carry[stop + 1 :]
    return rows


def irregular_features(
    b: np.ndarray,
    h: np.ndarray,
    temperature: float,
    times_seconds: np.ndarray,
    scales: Sequence[float],
    *,
    base_rate_hz: float = 16_000_000.0,
) -> np.ndarray:
    """Construct packed [B, dB/dt, T, 0, H, dt] features for one strictly increasing timestamp grid."""
    b_arr, h_arr, ts_arr = [np.asarray(v, dtype=np.float64) for v in (b, h, times_seconds)]
    if (
        b_arr.ndim != 1
        or len(b_arr) < 2
        or b_arr.shape != h_arr.shape
        or b_arr.shape != ts_arr.shape
        or not np.isfinite(b_arr).all()
        or not np.isfinite(h_arr).all()
        or not np.isfinite(ts_arr).all()
        or not np.isfinite(temperature)
    ):
        raise ValueError("Expected finite, paired 1D B/H/timestamp arrays")
    mb, mh, mt, sb, sh, st, cin, cup = scales
    ticks = np.diff(ts_arr) * base_rate_hz
    if not (ticks > 0).all():
        raise ValueError("Timestamps must increase strictly")
    intervals = ticks * cin
    x = np.zeros((len(b_arr), 6), dtype=np.float32)
    x[:, 0] = (b_arr - mb) / sb
    x[:, 2] = (float(temperature) - mt) / st
    x[:, 4] = (h_arr - mh) / sh
    x[:-1, 1] = np.diff(b_arr) / (sb * intervals)
    x[:-1, 5] = ticks * cup
    return x


def build_grid_batch(
    raw: torch.Tensor,
    temperatures: torch.Tensor,
    offsets: np.ndarray,
    ids: np.ndarray,
    coords: Sequence[np.ndarray],
    scales: Sequence[float],
    *,
    warmup_original_steps: Optional[int] = 100,
    zero_unknown_h: bool = True,
    device: Optional[torch.device] = None,
):
    """Gather and normalize a batch of sequences on uniform or nonuniform index coordinates.

    Returns:
      x:         FP32 tensor [batch, width, 6] ([B, dB/dt, T, 0, H, dt])
      teachers:  int32 tensor [batch] (number of valid retained points with position < warmup_original_steps)
      lengths:   int32 tensor [batch] (valid point count per row)
      eval_mask: bool tensor [batch, width] (valid points with position >= warmup_original_steps)
      truth_h:   FP32 tensor [batch, width] (unnormalized physical H in A/m)
    """
    dev = raw.device if device is None else torch.device(device)
    lengths_np = np.asarray([len(p) for p in coords], dtype=np.int32)
    width = int(lengths_np.max())
    ticks = np.stack([np.pad(p, (0, width - len(p)), mode="edge") for p in coords])
    positions = torch.as_tensor(ticks, device=dev, dtype=torch.long)
    row_offsets = torch.as_tensor(offsets[ids, None], device=dev, dtype=torch.long)
    bh = raw.to(dev)[row_offsets + positions]

    lengths_t = torch.as_tensor(lengths_np, device=dev, dtype=torch.int32)
    valid = torch.arange(width, device=dev)[None, :] < lengths_t[:, None]

    if warmup_original_steps is None:
        eval_mask = valid.clone()
        eval_mask[:, 0] = False
        teachers = lengths_t.clone()
    else:
        eval_mask = (positions >= int(warmup_original_steps)) & valid
        teachers = ((positions < int(warmup_original_steps)) & valid).sum(dim=1).to(torch.int32)

    mb, mh, mt, sb, sh, st, cin, cup = scales
    x = torch.zeros((*positions.shape, 6), dtype=torch.float32, device=dev)
    stride = torch.diff(positions, dim=1).clamp_min(1).to(torch.float32)
    x[:, :, 0] = (bh[:, :, 0] - mb) / sb
    x[:, :-1, 1] = torch.diff(bh[:, :, 0], dim=1) / (sb * (stride * cin))
    row_ids_t = torch.as_tensor(ids, device=temperatures.device, dtype=torch.long)
    temp_sel = temperatures[row_ids_t].to(dev, dtype=torch.float64)
    x[:, :, 2] = ((temp_sel - float(mt)) / float(st)).to(torch.float32).unsqueeze(1)
    h_norm = (bh[:, :, 1] - mh) / sh
    if zero_unknown_h and warmup_original_steps is not None:
        x[:, :, 4] = torch.where(positions < int(warmup_original_steps), h_norm, 0.0)
    else:
        x[:, :, 4] = h_norm
    x[:, :-1, 5] = stride * cup
    return x, teachers, lengths_t, eval_mask, bh[:, :, 1]
