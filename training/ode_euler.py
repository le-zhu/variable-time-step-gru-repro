"""Fused FP32 1-step explicit Euler ODE-RNN CUDA runtime and training update."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .cuda_driver import euler_module
from .ode_dopri5 import _adam_step, clip_and_step_fp32, packed, recover_norm_and_step

H, M = 47, 68
RECORD = 6 * H + M + 52
ADW = 4 * H + M + 49


def forward(x: torch.Tensor, teacher: torch.Tensor, w: torch.Tensor, record: bool):
    batch, width, _ = x.shape
    y = x.new_empty((batch, width))
    tape = x.new_empty((batch, width - 1, RECORD) if record else 0)
    euler_module(x.device.index).run("euler_solve", batch, 288, x, teacher, w, y, tape, width, int(record))
    return y, tape


class EulerSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, teacher: torch.Tensor, w: torch.Tensor):
        y, tape = forward(x, teacher, w, True)
        ctx.save_for_backward(x, teacher, w, tape)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, teacher, w, tape = ctx.saved_tensors
        batch, width, _ = x.shape
        if width == 1:
            return None, None, torch.zeros_like(w)
        adj = x.new_empty((batch, width - 1, ADW))
        euler_module(x.device.index).run("euler_reverse", batch, 288, x, teacher, w, tape, dy.contiguous(), adj, width)
        t = tape.flatten(0, 1)
        s0, act, end, _z, r, _g, nxt, v, q, feat = t.split([H, M, H, H, H, H, H, 32, 16, 4], 1)
        d = adj.flatten(0, 1)
        gates, dv, dq, dy_last, da, dc = d.split([3 * H, 32, 16, 1, M, H], 1)
        grads = (
            da.T @ s0,
            da.sum(0),
            dc.T @ act,
            gates.T @ feat,
            gates.sum(0),
            gates[:, : 2 * H].T @ end,
            gates[:, 2 * H :].T @ (end * r),
            dv.T @ nxt,
            dv.sum(0),
            dq.T @ F.silu(v),
            dq.sum(0),
            dy_last.T @ F.silu(q),
            dy_last.sum(0),
        )
        return None, None, torch.cat([p.reshape(-1) for p in grads])


def rollout(model: torch.nn.Module, x: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    w = packed(model)
    if torch.is_grad_enabled():
        return EulerSequence.apply(x, teacher, w)
    y, _ = forward(x, teacher, w, False)
    return y


class OdeEulerUpdate:
    """CUDA-graph captured update for 1-step explicit Euler ODE-RNN."""

    def __init__(self, model, optimizer, grid, rows, width: int, recover_norm: bool):
        if not recover_norm:
            raise ValueError("Euler-1 ODE-RNN protocol requires FP64 gradient-norm recovery")
        self.model = model
        self.optimizer = optimizer
        self.params = list(model.parameters())
        self.x = grid.gather(rows, width)
        self.tf = torch.full((len(rows),), 10, dtype=torch.int32, device=self.x.device)
        self.scale = grid.scales[4]
        self.metrics = self.x.new_empty(4)
        self.enabled = torch.zeros((), dtype=torch.bool, device=self.x.device)
        self.graph = self
        self.captured = None
        if not optimizer.state:
            for p in self.params:
                p.grad = torch.zeros_like(p)
            _adam_step(optimizer, ~self.enabled)
            optimizer.zero_grad(set_to_none=True)

    def _batch(self):
        self.optimizer.zero_grad(set_to_none=True)
        y = rollout(self.model, self.x, self.tf)
        truth = self.x[:, 1:, 4] * self.scale
        loss = ((y[:, 1:] * self.scale - truth).norm(dim=1) / truth.norm(dim=1)).mean()
        loss.backward()
        metrics, recover, grads = clip_and_step_fp32(self.params, self.optimizer, loss, self.enabled)
        self.metrics.copy_(metrics)
        return recover, grads

    def _capture(self) -> None:
        self.enabled.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._batch()
        torch.cuda.current_stream().wait_stream(stream)
        self.captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.captured):
            recover, self.static_grads = self._batch()
            self.status = recover.int()
        self.enabled.fill_(True)
        self.step_slot = self.optimizer.state[self.params[0]]["step"]
        self.rate_slot = self.optimizer.param_groups[0]["lr"]

    def replay(self) -> None:
        if (
            self.captured is None
            or self.step_slot is not self.optimizer.state[self.params[0]]["step"]
            or self.rate_slot is not self.optimizer.param_groups[0]["lr"]
        ):
            self._capture()
        self.captured.replay()
        for p, g in zip(self.params, self.static_grads):
            p.grad = g
        if int(self.status) == 1:
            recover_norm_and_step(self.static_grads, self.optimizer, self.metrics)


@torch.no_grad()
def evaluate_ode_euler(model, grid):
    rows = np.empty((len(grid.lengths), 3), dtype=np.float64)
    for width in np.unique(grid.lengths):
        eligible = np.flatnonzero(grid.lengths == width)
        for start in range(0, len(eligible), 128):
            ids = eligible[start : start + 128]
            x = grid.gather(grid.layout(ids), int(width))
            teacher = torch.full((len(ids),), 100, device=x.device, dtype=torch.int32)
            pred = rollout(model, x, teacher)[:, 1:] * grid.scales[4]
            truth = x[:, 1:, 4] * grid.scales[4]
            for j, section in enumerate((slice(None), slice(0, 99), slice(99, None))):
                rows[ids, j] = ((pred - truth)[:, section].norm(dim=1) / truth[:, section].norm(dim=1)).cpu().numpy()
    if not np.isfinite(rows).all():
        raise FloatingPointError("Non-finite 1-step Euler ODE-RNN validation/holdout error")
    summary = {
        k: {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "rows": len(v), "finite_rows": len(v)}
        for k, v in zip(("full", "prefix", "suffix"), rows.T)
    }
    return summary, rows
