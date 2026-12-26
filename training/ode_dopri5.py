"""Fused FP32 adaptive Dormand-Prince 5(4) ODE-RNN CUDA runtime and training update."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .cuda_driver import dopri_module

H, M = 47, 68
RECORD = 6 * H + 32 + 16 + 4
ADJ = 3 * H + 32 + 16 + 1
STAGE = 2 * (H + M)
CAPS = (12, 32, 96)


class EndpointFailure(RuntimeError):
    """Raised when at least one trajectory exhausts the adaptive solver trial budget."""


def packed(model: torch.nn.Module, gradients: bool = False) -> torch.Tensor:
    gates = (model.gru_wz, model.gru_wr, model.gru_wh)
    recurrent = (model.gru_uz, model.gru_ur, model.gru_uh)
    pieces = [
        *model.ode_func.parameters(),
        *(g.weight for g in gates),
        *(g.bias for g in gates),
        *(g.weight for g in recurrent),
        *model.head.parameters(),
    ]
    return torch.cat([(p.grad if gradients else p).reshape(-1) for p in pieces])


def _initial_proposal(state: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    def field(s):
        return F.linear(F.linear(s, a, b).tanh(), c) * dt

    def rms(v):
        return (v.square().mean(-1, keepdim=True) + 1e-30).sqrt()

    scale = 1e-4 + 1e-3 * torch.where(state >= 0, state, -state)
    k = field(state)
    d0, d1 = rms(state / scale), rms(k / scale)
    h0 = torch.where((d0 < 1e-5) | (d1 < 1e-5), 1e-6, 0.01 * d0 / d1.clamp_min(1e-20))
    d2 = rms((field(state + h0 * k) - k) / scale) / h0
    largest = torch.maximum(d1, d2)
    h1 = torch.where(largest <= 1e-15, (1e-3 * h0).clamp_min(1e-6), (0.01 / largest.clamp_min(1e-20)).pow(0.2))
    return torch.minimum(100.0 * h0, h1)


def forward(
    x: torch.Tensor,
    teacher: torch.Tensor,
    w: torch.Tensor,
    record: bool,
    caps=CAPS,
    overflow=None,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-4,
):
    batch, width, _ = x.shape
    stats = teacher.new_empty((batch, width - 1, 3))
    y = x.new_empty((batch, width))
    tape = x.new_empty((batch, width - 1, RECORD) if record else 0)
    kernel = dopri_module(x.device.index)
    eff_caps = (*caps, 256) if (rtol < 1e-3 or atol < 1e-4) and 256 not in caps else caps
    for cap in eff_caps:
        arcs = x.new_empty((batch, width - 1, cap, H + 2) if record else 0)
        kernel.run(
            "solve", batch, 288, x, teacher, w, y, tape, arcs, stats, width, cap, int(record), float(rtol), float(atol)
        )
        if overflow is not None:
            overflow.logical_or_(stats[:, :, 2].any())
            return y, stats, tape, arcs, cap
        if not bool(stats[:, :, 2].any()):
            return y, stats, tape, arcs, cap
    raise EndpointFailure(f"Dopri5 failed to reach all interval endpoints after {eff_caps[-1]} trials")


class Sequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, teacher: torch.Tensor, w: torch.Tensor, overflow=None):
        ctx.overflow = overflow
        y, counts, tape, arcs, ctx.cap = forward(x, teacher, w, True, overflow=overflow)
        ctx.save_for_backward(x, teacher, w, tape, arcs, counts)
        ctx.mark_non_differentiable(counts)
        return y, counts

    @staticmethod
    def backward(ctx, dy: torch.Tensor, unused):
        x, teacher, w, tape, arcs, counts = ctx.saved_tensors
        batch, width, _ = x.shape
        if width == 1:
            return (None, None, torch.zeros_like(w), None)[: len(ctx.needs_input_grad)]
        kernel = dopri_module(x.device.index)
        with torch.enable_grad():
            state = tape[:, :, :H].detach().reshape(-1, H).requires_grad_()
            dt = x[:, :-1, 5].reshape(-1, 1)
            a, b, c = [v.detach().requires_grad_() for v in w[: 2 * M * H + M].split([H * M, M, H * M])]
            init = _initial_proposal(state, dt, a.view(M, H), b, c.view(H, M))
            (grad_state,) = torch.autograd.grad(init.sum(), state, retain_graph=True)

        scratch = x.new_empty if ctx.overflow is None else x.new_zeros
        adj = scratch((batch, width - 1, ADJ))
        init_bar = scratch((batch, width - 1))
        carry = x.new_zeros((batch, H + 1))
        ga, gb, gc = torch.zeros_like(a).view(M, H), torch.zeros_like(b), torch.zeros_like(c).view(H, M)
        dy_c = dy.contiguous()
        chunk = max(1, min(256, (96 * 1024**2) // (batch * ctx.cap * 6 * STAGE * 4)))
        for hi in range(width - 1, 0, -chunk):
            lo = max(0, hi - chunk)
            n = counts[:, lo:hi, 0].flatten()
            ends = n.cumsum(0, dtype=torch.int32)
            if ctx.overflow is None:
                capacity = int(ends[-1])
                fields = x.new_empty((capacity * 6, STAGE))
            else:
                capacity = 3 * batch * (hi - lo)
                ctx.overflow.logical_or_(ends[-1] > capacity)
                fields = x.new_zeros((capacity * 6, STAGE))
            offsets = ends - n
            kernel.run("replay_stages", batch * (hi - lo), 288, x, w, arcs, counts, offsets, fields, width, ctx.cap, lo, hi, batch, capacity)
            kernel.run(
                "reverse",
                batch,
                288,
                x,
                teacher,
                w,
                tape,
                arcs,
                counts,
                dy_c,
                grad_state.contiguous(),
                offsets,
                fields,
                adj,
                init_bar,
                carry,
                width,
                ctx.cap,
                lo,
                hi,
                batch,
                capacity,
            )
            inp, act, da, dc = fields.split([H, M, M, H], 1)
            ga.addmm_(da.T, inp)
            gb.add_(da.sum(0))
            gc.addmm_(dc.T, act)

        ia, ib, ic = torch.autograd.grad(init, (a, b, c), grad_outputs=init_bar.reshape_as(init))
        t = tape.flatten(0, 1)
        old, z, r, g, nxt, v, q, feat = t[:, H:].split([H, H, H, H, H, 32, 16, 4], 1)
        d = adj.flatten(0, 1)
        gates = d[:, : 3 * H]
        dv, dq, dy_last = d[:, 3 * H :].split([32, 16, 1], 1)
        grads = (
            ga + ia.view_as(ga),
            gb + ib,
            gc + ic.view_as(gc),
            gates.T @ feat,
            gates.sum(0),
            gates[:, : 2 * H].T @ old,
            gates[:, 2 * H :].T @ (old * r),
            dv.T @ nxt,
            dv.sum(0),
            dq.T @ F.silu(v),
            dq.sum(0),
            dy_last.T @ F.silu(q),
            dy_last.sum(0),
        )
        return (None, None, torch.cat([p.reshape(-1) for p in grads]), None)[: len(ctx.needs_input_grad)]


def rollout(model: torch.nn.Module, x: torch.Tensor, teacher: torch.Tensor, *, rtol: float = 1e-3, atol: float = 1e-4):
    w = packed(model)
    if torch.is_grad_enabled():
        if rtol != 1e-3 or atol != 1e-4:
            raise ValueError("Differentiable fused Dopri5 training sequence uses fixed rtol=1e-3, atol=1e-4")
        return Sequence.apply(x, teacher, w)
    y, counts, *_ = forward(x, teacher, w, False, rtol=rtol, atol=atol)
    return y, counts


def _adam_step(optimizer, skip: torch.Tensor) -> None:
    optimizer.found_inf = skip.float()
    try:
        optimizer.step()
    finally:
        del optimizer.found_inf


@torch.no_grad()
def clip_and_step_fp32(params, optimizer, loss, enabled):
    grads = [p.grad for p in params]
    norm = torch.nn.utils.get_total_norm(grads, 2.0, foreach=True)
    bad_loss = ~loss.isfinite()
    retry_norm = ~norm.isfinite() & ~bad_loss
    commit = enabled & ~bad_loss & ~retry_norm
    factor = torch.where(commit, (20.0 / (norm + 1e-6)).clamp_max(1.0), 1.0)
    torch._foreach_mul_(grads, factor)
    _adam_step(optimizer, ~commit)
    metrics = torch.stack((loss.detach(), bad_loss, retry_norm, loss.new_zeros(())))
    return metrics, (enabled & retry_norm), grads


@torch.no_grad()
def recover_norm_and_step(grads, optimizer, metrics) -> None:
    norms = [torch.linalg.vector_norm(g, dtype=torch.float64) for g in grads]
    norm = torch.linalg.vector_norm(torch.stack(norms))
    if bool(norm.isfinite()):
        factor = (20.0 / (norm + 1e-6)).clamp_max(1.0).float()
        torch._foreach_mul_(grads, factor)
        optimizer.step()
        metrics[2] = 0
        metrics[3] = 1


class OdeDopri5Update:
    """CUDA-graph captured update with dynamic capacity fallback and FP64 norm recovery."""

    def __init__(self, model, optimizer, grid, rows, width: int, recover_norm: bool):
        if not recover_norm:
            raise ValueError("Adaptive ODE-RNN protocol requires FP64 gradient-norm recovery")
        self.model = model
        self.optimizer = optimizer
        self.params = list(model.parameters())
        self.x = grid.gather(rows, width)
        self.tf = torch.full((len(rows),), 10, dtype=torch.int32, device=self.x.device)
        self.scale = grid.scales[4]
        self.metrics = self.x.new_empty(4)
        self.overflow = self.x.new_zeros((), dtype=torch.bool)
        self.enabled = torch.zeros_like(self.overflow)
        self.graph = self
        self.captured = None
        if not optimizer.state:
            for p in self.params:
                p.grad = torch.zeros_like(p)
            _adam_step(optimizer, ~self.enabled)
            optimizer.zero_grad(set_to_none=True)

    def _batch(self, capture: bool):
        self.optimizer.zero_grad(set_to_none=True)
        if capture:
            self.overflow.zero_()
            y, _ = Sequence.apply(self.x, self.tf, packed(self.model), self.overflow)
        else:
            y, _ = rollout(self.model, self.x, self.tf)
        truth = self.x[:, 1:, 4] * self.scale
        loss = ((y[:, 1:] * self.scale - truth).norm(dim=1) / truth.norm(dim=1)).mean()
        loss.backward()
        enabled = self.enabled & ~self.overflow if capture else self.enabled
        metrics, recover, grads = clip_and_step_fp32(self.params, self.optimizer, loss, enabled)
        self.metrics.copy_(metrics)
        return recover, grads

    def _capture(self) -> None:
        self.enabled.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._batch(True)
        torch.cuda.current_stream().wait_stream(stream)
        self.captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.captured):
            recover, self.static_grads = self._batch(True)
            self.status = torch.where(self.overflow, 2, recover.int())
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
        status = int(self.status)
        if status == 1:
            recover_norm_and_step(self.static_grads, self.optimizer, self.metrics)
        elif status == 2:
            try:
                recover, grads = self._batch(False)
            except EndpointFailure:
                self.metrics.fill_(0)
                self.metrics[0] = float("nan")
                self.metrics[1] = 1
                return
            if bool(recover):
                recover_norm_and_step(grads, self.optimizer, self.metrics)


@torch.no_grad()
def evaluate_ode_dopri5(model, grid):
    rows = np.empty((len(grid.lengths), 3), dtype=np.float64)
    for width in np.unique(grid.lengths):
        eligible = np.flatnonzero(grid.lengths == width)
        for start in range(0, len(eligible), 128):
            ids = eligible[start : start + 128]
            x = grid.gather(grid.layout(ids), int(width))
            teacher = torch.full((len(ids),), 100, device=x.device, dtype=torch.int32)
            pred = rollout(model, x, teacher)[0][:, 1:] * grid.scales[4]
            truth = x[:, 1:, 4] * grid.scales[4]
            for j, section in enumerate((slice(None), slice(0, 99), slice(99, None))):
                rows[ids, j] = ((pred - truth)[:, section].norm(dim=1) / truth[:, section].norm(dim=1)).cpu().numpy()
    if not np.isfinite(rows).all():
        raise FloatingPointError("Non-finite ODE-RNN validation/holdout error")
    summary = {
        k: {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "rows": len(v), "finite_rows": len(v)}
        for k, v in zip(("full", "prefix", "suffix"), rows.T)
    }
    return summary, rows
