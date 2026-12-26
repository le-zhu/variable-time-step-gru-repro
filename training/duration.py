"""Matched-physical-duration 16 MHz FixedGRU-Dur training extension (1 + r*(L - 1) steps)."""

from __future__ import annotations

import numpy as np
import torch

from rategru.cache import PhysicalDataset
from rategru.models import Case
from .gru_fused import CudaGrid, clip_gradients_with_recovery, rollout

DURATION_CASE = Case("V1", "fixed", "fixed", 64)


class MatchedDurationTrainingGrid(CudaGrid):
    """Sample training windows on the resampled stride grid, then gather every 16 MHz raw tick."""

    def __init__(self, data: PhysicalDataset, case: Case = DURATION_CASE) -> None:
        super().__init__(data, case, "train")
        self.rows[:, 2] = (self.rows[:, 1] + 3999) // 4000
        self.lengths = (self.rows[:, 1] - 1) // self.rows[:, 2] + 1

    def gather(self, rows: torch.Tensor, points: int, out=None) -> torch.Tensor:
        return rows.clone() if out is None else out.copy_(rows)

    def raw_inputs(self, rows: torch.Tensor, stride: int, width: int) -> torch.Tensor:
        coords = rows.clone()
        coords[:, 2] = 1
        coords[:, 3] *= stride
        return super().gather(coords, 1 + (width - 1) * stride)


def _backward_groups(model, grid: MatchedDurationTrainingGrid, rows: torch.Tensor, width: int, warm: torch.Tensor):
    total = grid.data.raw.new_zeros(())
    strides = rows[:, 2].cpu().numpy()
    for stride in np.unique(strides):
        indices = torch.as_tensor(np.flatnonzero(strides == stride), device=rows.device)
        x = grid.raw_inputs(rows[indices], int(stride), width)
        observed = 1 + (warm[indices] - 1) * int(stride)
        y = rollout(model, x, observed)
        mean, scale = grid.scales[1], grid.scales[4]
        target = mean + scale * x[:, 1:, 4]
        errors = (mean + scale * y[:, 1:] - target).norm(dim=1) / target.norm(dim=1)
        contribution = errors.sum() / len(rows)
        contribution.backward()
        total.add_(contribution.detach())
    return total


class MatchedDurationUpdate:
    """Dynamic stride-grouped update preserving exact minibatch denominator and FP64 norm recovery."""

    def __init__(self, model, optimizer, grid: MatchedDurationTrainingGrid, rows: torch.Tensor, width: int, recover_norm: bool):
        if not recover_norm:
            raise ValueError("Matched-duration protocol requires FP64 gradient-norm recovery")
        self.model = model
        self.optimizer = optimizer
        self.grid = grid
        self.width = width
        self.x = rows.clone()
        self.tf = torch.full((len(rows),), 10, dtype=torch.int32, device=rows.device)
        self.metrics = grid.data.raw.new_empty(4)
        self.graph = self
        self.params = list(model.parameters())
        if not optimizer.state:
            for p in self.params:
                p.grad = torch.zeros_like(p)
            optimizer.found_inf = self.metrics.new_ones(())
            optimizer.step()
            del optimizer.found_inf
            optimizer.zero_grad(set_to_none=True)

    def replay(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss = _backward_groups(self.model, self.grid, self.x, self.width, self.tf)
        bad_loss = ~loss.isfinite()
        bad_norm, recovered = clip_gradients_with_recovery(self.params, 20)
        bad_grad = ~bad_loss & bad_norm
        self.optimizer.found_inf = (bad_loss | bad_grad).float()
        self.optimizer.step()
        del self.optimizer.found_inf
        self.metrics.copy_(torch.stack((loss, bad_loss, bad_grad, recovered)))
