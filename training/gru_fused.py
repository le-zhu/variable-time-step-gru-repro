"""Fused FP32 CUDA rollout, backward pass, GPU feature gather, and FP64 norm recovery for GRU variants."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.nn.functional import softplus

from rategru.cache import PhysicalDataset
from rategru.models import GRU_MODELS, Case
from .cuda_driver import GradientList, cell_module


class CudaGrid:
    """GPU feature gatherer reading directly from a resident PhysicalDataset."""

    def __init__(
        self,
        data: PhysicalDataset,
        case: Case,
        split: str,
        *,
        original_training_grid: bool = False,
        scales_override: Optional[tuple[float, ...]] = None,
    ) -> None:
        self.data = data
        self.case = case
        ids = data.splits[split]
        raw_lengths = np.diff(data.offsets)[ids]
        use_fixed_grid = case.model == "fixed" or original_training_grid
        strides = (
            (raw_lengths + 3999) // 4000
            if split == "train" and not use_fixed_grid
            else np.ones_like(ids)
        )
        self.lengths = (raw_lengths - 1) // strides + 1
        self.rows = np.column_stack((data.offsets[ids], raw_lengths, strides, np.zeros_like(ids), ids))
        scales = (
            scales_override
            if scales_override is not None
            else data.scales("fixed" if use_fixed_grid else "resampled", case.scheme)
        )
        self.scales = torch.tensor(scales, dtype=torch.float32, device=data.raw.device)

    def layout(self, order: np.ndarray, starts: Optional[np.ndarray] = None) -> torch.Tensor:
        rows = self.rows[order].copy()
        if starts is not None:
            rows[:, 3] = starts
        return torch.from_numpy(rows).to(self.data.raw.device)

    def gather(self, rows: torch.Tensor, points: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = self.data.raw.new_empty((len(rows), points, 6))
        blocks = (len(rows) * points + 255) // 256
        cell_module(64).run(
            "gather",
            blocks,
            256,
            self.data.raw,
            self.data.temp,
            rows,
            self.scales,
            out,
            points,
            len(rows),
            int(self.case.curvature),
        )
        return out


@torch.no_grad()
def clip_gradients_with_recovery(params: list[torch.Tensor], max_norm: int = 20):
    """Clip global gradient norm in FP32, falling back to FP64 norm reduction on overflow."""
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(grads, 2.0, foreach=True)
    factor = (max_norm / (norm + 1e-6)).clamp_max_(1.0)
    flags = torch.empty(2, device=norm.device, dtype=torch.bool)
    cell_module(64).run("recover_clip_factor", 1, 128, norm, factor, flags, GradientList(grads), int(max_norm))
    torch._foreach_mul_(grads, factor)
    return flags.unbind()


def packed(matrices: tuple[torch.Tensor, ...], transpose: bool) -> torch.Tensor:
    values = [x.T if transpose and x.ndim == 2 else x for x in matrices]
    return torch.cat([x.reshape(-1) for x in values])


def flags(case: Case) -> tuple[int, int, int]:
    return GRU_MODELS.index(case.model), int(case.coordinate), int(case.curvature)


class Recurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, case: Case, x: torch.Tensor, teacher: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        batch, width, _ = x.shape
        y = x.new_empty((batch, width))
        hidden = case.hidden
        tape = x.new_empty((batch, width - 1, 6 * hidden + 104))
        cell_module(hidden).run(
            "rollout", batch, 4 * hidden, x, packed(weights, True), y, tape, teacher, width, *flags(case)
        )
        ctx.save_for_backward(tape, x, teacher, packed(weights, False))
        ctx.case = case
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        tape, x, teacher, weights = ctx.saved_tensors
        batch, width, _ = x.shape
        case = ctx.case
        n = case.hidden
        adj = x.new_empty((batch, width - 1, 3 * n + 52))
        cell_module(n).run(
            "reverse", batch, 4 * n, tape, dy.contiguous(), x, weights, adj, teacher, width, *flags(case)
        )
        h, g = tape.flatten(0, 1), adj.flatten(0, 1)
        d = g[:, : 3 * n]
        old, reset = h[:, :n], h[:, n : 2 * n]
        recurrent = torch.cat((d[:, : 2 * n].T @ old, d[:, 2 * n :].T @ (reset * old)))
        features = h[:, 6 * n + 96 : 6 * n + 96 + case.channels]
        grads = (d.T @ features, d.sum(0), recurrent)
        head_grad = g[:, 3 * n :]
        g0, g1, gh = head_grad[:, :32], head_grad[:, 32:48], head_grad[:, 48:49]
        grads += (
            g0.T @ h[:, 5 * n : 6 * n],
            g0.sum(0),
            g1.T @ h[:, 6 * n + 32 : 6 * n + 64],
            g1.sum(0),
            gh.T @ h[:, 6 * n + 80 : 6 * n + 96],
            gh.sum(0),
        )
        return None, None, None, *grads


def rollout(
    model: torch.nn.Module,
    x: torch.Tensor,
    teacher: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        x.ndim != 3
        or x.shape[2] != 6
        or min(x.shape[:2]) < 1
        or not x.is_contiguous()
        or not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or x.dtype != torch.float32
    ):
        raise ValueError("Expected contiguous FP32 observations [batch, time, 6] on active CUDA GPU")
    if teacher.dtype != torch.int32 or teacher.shape != (len(x),) or teacher.device != x.device:
        raise ValueError("Expected int32 teacher tensor [batch] on the same GPU")
    weights = model.matrices()
    teacher_c = teacher.contiguous()
    if lengths is None:
        return Recurrence.apply(model.case, x, teacher_c, *weights)
    if torch.is_grad_enabled():
        raise ValueError("Length-masked fused rollout is only valid in evaluation mode")
    y = x.new_empty(x.shape[:2])
    cell_module(model.case.hidden).run(
        "evaluate",
        len(x),
        4 * model.case.hidden,
        x,
        packed(weights, True),
        y,
        lengths.contiguous(),
        teacher_c,
        x.size(1),
        *flags(model.case),
    )
    return y


@torch.no_grad()
def trace_update_coefficients(model: torch.nn.Module, x: torch.Tensor, teacher: torch.Tensor):
    """Return (y, alpha_steps, raw_product_steps) using the fused rollout tape."""
    n = model.case.hidden
    batch, width, _ = x.shape
    tape = x.new_empty((batch, width - 1, 6 * n + 104))
    y = x.new_empty((batch, width))
    cell_module(n).run(
        "rollout",
        batch,
        4 * n,
        x,
        packed(model.matrices(), True),
        y,
        tape,
        teacher.contiguous(),
        width,
        *flags(model.case),
    )
    alpha = tape[:, :, 3 * n : 4 * n]
    kind = model.case.model
    if kind in ("hardcut", "expcap"):
        prod = softplus(tape[:, :, 4 * n : 5 * n]) * x[:, :-1, 5:6]
    elif kind == "dtscaled":
        prod = alpha
    else:
        prod = None
    return y, alpha, prod
