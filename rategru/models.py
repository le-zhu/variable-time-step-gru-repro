"""Model definitions and pure-PyTorch reference rollouts for all evaluated architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

GRU_MODELS = ("expcap", "hardcut", "globalexp", "dtscaled", "dtinput", "fixed")
VERSIONS = ("V1",)

DOPRI5_ROWS = (
    (1.0 / 5.0,),
    (3.0 / 40.0, 9.0 / 40.0),
    (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
    (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
    (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
    (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0),
)
DOPRI5_ERR = (
    35.0 / 384.0 - 1951.0 / 21600.0,
    0.0,
    500.0 / 1113.0 - 22642.0 / 50085.0,
    125.0 / 192.0 - 451.0 / 720.0,
    -2187.0 / 6784.0 + 12231.0 / 42400.0,
    11.0 / 84.0 - 649.0 / 6300.0,
    -1.0 / 60.0,
)


@dataclass(frozen=True)
class Case:
    """Configuration descriptor shared by GRU cell architectures and CUDA kernels."""

    version: str
    model: str
    scheme: str
    hidden: int = 64

    def __post_init__(self) -> None:
        schemes = ("fixed",) if self.model == "fixed" else ("SS", "MM")
        if (
            self.hidden not in (32, 64)
            or self.model not in GRU_MODELS
            or self.version not in VERSIONS
            or self.scheme not in schemes
        ):
            raise ValueError(f"Invalid model case: {self}")

    @property
    def coordinate(self) -> bool:
        return False

    @property
    def curvature(self) -> bool:
        return False

    @property
    def name(self) -> str:
        prefix = "" if self.hidden == 32 else f"H{self.hidden}_"
        return f"{prefix}{self.version}_{self.model}_{self.scheme}"

    @property
    def channels(self) -> int:
        return 4 + int(self.model == "dtinput")


class GRUCellModel(nn.Module):
    """Recurrent cell shared by RateGRU-(HC/GE/EC), DtScaledGRU, DtInputGRU, and FixedGRU."""

    def __init__(self, case: Case) -> None:
        super().__init__()
        self.case = case
        for gate in ("z", "r", "h"):
            setattr(self, "w" + gate, nn.Linear(case.channels, case.hidden))
            setattr(self, "u" + gate, nn.Linear(case.hidden, case.hidden, bias=False))
        self.head = nn.Sequential(
            nn.Linear(case.hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def matrices(self) -> tuple[torch.Tensor, ...]:
        inputs = (self.wz, self.wr, self.wh)
        return (
            torch.cat([m.weight for m in inputs]),
            torch.cat([m.bias for m in inputs]),
            torch.cat([m.weight for m in (self.uz, self.ur, self.uh)]),
            *self.head.parameters(),
        )

    def rollout_pytorch(
        self,
        x: torch.Tensor,
        teacher: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        *,
        return_diagnostics: bool = False,
    ):
        """Run sequence rollout on packed observations [B, dB/dt, T, 0, H, dt]."""
        batch, width, _ = x.shape
        teacher_vec = teacher.to(device=x.device, dtype=torch.long)
        max_steps = int(lengths.max().item()) - 1 if lengths is not None else width - 1
        max_steps = max(0, min(max_steps, width - 1))

        state = x.new_zeros((batch, self.case.hidden))
        preds = [x[:, 0, 4]]
        alphas = [] if return_diagnostics else None
        products = [] if return_diagnostics else None

        for k in range(max_steps):
            row = x[:, k]
            obs = torch.where(k < teacher_vec, row[:, 4], preds[-1]).unsqueeze(1)
            parts = [row[:, :3], obs]
            dt = row[:, 5:6]
            if self.case.model == "dtinput":
                parts.append(dt)
            features = torch.cat(parts, dim=1)

            z = self.wz(features) + self.uz(state)
            r = torch.sigmoid(self.wr(features) + self.ur(state))
            candidate = torch.tanh(self.wh(features) + self.uh(r * state))

            if self.case.model in ("expcap", "hardcut", "globalexp"):
                q = F.softplus(z) * dt
                if self.case.model == "expcap":
                    a = torch.where(q <= 0.8, q, 1.0 - 0.2 * torch.exp(-((q - 0.8).clamp_min(0.0)) / 0.2))
                elif self.case.model == "hardcut":
                    a = q.clamp_max(1.0)
                else:
                    a = -torch.expm1(-q)
                raw_q = q
            else:
                u = torch.sigmoid(z)
                a = u * dt if self.case.model == "dtscaled" else u
                raw_q = a if self.case.model == "dtscaled" else None

            state = state + a * (candidate - state)
            preds.append(self.head(state)[:, 0])
            if return_diagnostics:
                alphas.append(a)
                if raw_q is not None:
                    products.append(raw_q)

        if max_steps < width - 1:
            pad_cols = width - 1 - max_steps
            preds.extend([x.new_zeros(batch)] * pad_cols)
            if return_diagnostics:
                z_pad = x.new_zeros((batch, self.case.hidden))
                alphas.extend([z_pad] * pad_cols)
                if products:
                    products.extend([z_pad] * pad_cols)

        y = torch.stack(preds, dim=1)
        if not return_diagnostics:
            return y
        alpha_tensor = torch.stack(alphas, dim=1) if alphas else x.new_empty((batch, 0, self.case.hidden))
        prod_tensor = (
            torch.stack(products, dim=1)
            if products
            else (x.new_empty((batch, 0, self.case.hidden)) if self.case.model in ("expcap", "hardcut", "dtscaled") else None)
        )
        return y, alpha_tensor, prod_tensor


Cell = GRUCellModel


class HardCutNoFeedbackModel(nn.Module):
    """RateGRU-HC-NF ablation without H_t input feedback (3 input channels: B, dB/dt, T)."""

    def __init__(self, case: Optional[Case] = None) -> None:
        super().__init__()
        self.case = case or Case("V1", "hardcut", "SS", 64)
        hidden = self.case.hidden
        self.hidden_size = hidden
        self.gru_wz = nn.Linear(3, hidden)
        self.gru_uz = nn.Linear(hidden, hidden, bias=False)
        self.gru_wr = nn.Linear(3, hidden)
        self.gru_ur = nn.Linear(hidden, hidden, bias=False)
        self.gru_wh = nn.Linear(3, hidden)
        self.gru_uh = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def matrices(self) -> tuple[torch.Tensor, ...]:
        layers = (self.gru_wz, self.gru_wr, self.gru_wh)
        inputs = F.pad(torch.cat([m.weight for m in layers]), (0, 1))
        bias = torch.cat([m.bias for m in layers])
        recurrent = torch.cat([m.weight for m in (self.gru_uz, self.gru_ur, self.gru_uh)])
        return (inputs, bias, recurrent, *self.head.parameters())

    def rollout_pytorch(
        self,
        x: torch.Tensor,
        teacher: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        *,
        return_diagnostics: bool = False,
    ):
        batch, width, _ = x.shape
        max_steps = int(lengths.max().item()) - 1 if lengths is not None else width - 1
        max_steps = max(0, min(max_steps, width - 1))

        state = x.new_zeros((batch, self.hidden_size))
        preds = [x[:, 0, 4]]
        alphas = [] if return_diagnostics else None
        products = [] if return_diagnostics else None

        for k in range(max_steps):
            row = x[:, k]
            features = row[:, :3]
            dt = row[:, 5:6]
            rate = F.softplus(self.gru_wz(features) + self.gru_uz(state))
            reset = torch.sigmoid(self.gru_wr(features) + self.gru_ur(state))
            target = torch.tanh(self.gru_wh(features) + self.gru_uh(reset * state))
            q = dt * rate
            a = q.clamp_max(1.0)
            state = state + a * (target - state)
            preds.append(self.head(state)[:, 0])
            if return_diagnostics:
                alphas.append(a)
                products.append(q)

        if max_steps < width - 1:
            pad_cols = width - 1 - max_steps
            preds.extend([x.new_zeros(batch)] * pad_cols)
            if return_diagnostics:
                z_pad = x.new_zeros((batch, self.hidden_size))
                alphas.extend([z_pad] * pad_cols)
                products.extend([z_pad] * pad_cols)

        y = torch.stack(preds, dim=1)
        if not return_diagnostics:
            return y
        return y, torch.stack(alphas, dim=1), torch.stack(products, dim=1)


class ODERNN(nn.Module):
    """Parameter-matched continuous-time ODE-RNN baseline (adaptive Dopri5 or 1-step Euler)."""

    def __init__(
        self,
        hidden_size: int = 47,
        ode_width: int = 68,
        *,
        solver: str = "dopri5",
        rtol: float = 1e-3,
        atol: float = 1e-4,
        max_trials: int = 96,
    ) -> None:
        super().__init__()
        if solver not in ("dopri5", "euler"):
            raise ValueError(f"Unsupported ODE-RNN solver '{solver}'")
        self.hidden_size = hidden_size
        self.ode_width = ode_width
        self.solver = solver
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_trials = int(max_trials)

        self.gru_wz = nn.Linear(4, hidden_size)
        self.gru_uz = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gru_wr = nn.Linear(4, hidden_size)
        self.gru_ur = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gru_wh = nn.Linear(4, hidden_size)
        self.gru_uh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.ode_func = nn.Sequential(
            nn.Linear(hidden_size, ode_width),
            nn.Tanh(),
            nn.Linear(ode_width, hidden_size, bias=False),
        )

    @staticmethod
    def _rms(v: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.mean(v * v, dim=-1) + 1e-30)

    def evolve_euler1(self, state: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        end = state + dt.unsqueeze(1) * self.ode_func(state)
        stats = torch.zeros((len(state), 3), dtype=torch.int32, device=state.device)
        stats[:, 0] = 1
        return end, stats

    def evolve_dopri5(
        self,
        state: torch.Tensor,
        dt: torch.Tensor,
        *,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
        max_trials: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-trajectory adaptive Dormand-Prince 5(4) integration over normalized [0, 1]."""
        rtol_val = self.rtol if rtol is None else float(rtol)
        atol_val = self.atol if atol is None else float(atol)
        limit = self.max_trials if max_trials is None else int(max_trials)

        dt_col = dt.unsqueeze(1)
        s = state.clone()
        f0 = dt_col * self.ode_func(s)

        scale0 = atol_val + rtol_val * s.abs()
        d0 = self._rms(s / scale0)
        d1 = self._rms(f0 / scale0)
        h0 = torch.where((d0 < 1e-5) | (d1 < 1e-5), torch.full_like(d0, 1e-6), 0.01 * d0 / d1.clamp_min(1e-20))
        f_probe = dt_col * self.ode_func(s + h0.unsqueeze(1) * f0)
        d2 = self._rms((f_probe - f0) / scale0) / h0
        largest = torch.maximum(d1, d2)
        h1 = torch.where(
            largest <= 1e-15,
            (1e-3 * h0).clamp_min(1e-6),
            (0.01 / largest.clamp_min(1e-20)).pow(0.2),
        )
        proposed = torch.minimum(100.0 * h0, h1)

        t = torch.zeros_like(dt)
        k1 = f0
        accepted = torch.zeros(len(state), dtype=torch.int32, device=state.device)
        rejected = torch.zeros(len(state), dtype=torch.int32, device=state.device)

        for _ in range(limit):
            active = torch.nonzero(t < 1.0, as_tuple=False).squeeze(1)
            if active.numel() == 0:
                break
            t_a = t[active]
            prop_a = proposed[active]
            s_a = s[active]
            dt_a = dt_col[active]
            h = torch.minimum(prop_a, 1.0 - t_a)
            h_col = h.unsqueeze(1)

            ks = [k1[active]]
            candidate = s_a
            for row_coeffs in DOPRI5_ROWS:
                acc = torch.zeros_like(s_a)
                for coeff, k_prev in zip(row_coeffs, ks):
                    if coeff != 0.0:
                        acc = acc + (coeff * h_col) * k_prev
                candidate = s_a + acc
                ks.append(dt_a * self.ode_func(candidate))

            err_vec = torch.zeros_like(s_a)
            for coeff, k_stage in zip(DOPRI5_ERR, ks):
                if coeff != 0.0:
                    err_vec = err_vec + (coeff * h_col) * k_stage
            scale = atol_val + rtol_val * torch.maximum(s_a.abs(), candidate.abs())
            ratio = self._rms(err_vec / scale)
            ok = ratio <= 1.0

            floor = torch.where(ratio < 1.0, torch.ones_like(ratio), torch.full_like(ratio, 0.2))
            growth = torch.minimum(
                torch.full_like(ratio, 10.0),
                torch.maximum(floor, 0.9 / ratio.clamp_min(1e-25).pow(0.2)),
            )
            next_h = h * growth
            new_t = torch.where(prop_a >= 1.0 - t_a, torch.ones_like(t_a), t_a + h)

            t[active] = torch.where(ok, new_t, t_a)
            proposed[active] = next_h
            s[active] = torch.where(ok.unsqueeze(1), candidate, s_a)
            k1[active] = torch.where(ok.unsqueeze(1), ks[-1], ks[0])
            accepted[active] += ok.to(torch.int32)
            rejected[active] += (~ok).to(torch.int32)

        failed = (t < 1.0).to(torch.int32)
        stats = torch.stack((accepted, rejected, failed), dim=-1)
        return s, stats

    def rollout_pytorch(
        self,
        x: torch.Tensor,
        teacher: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        *,
        solver: Optional[str] = None,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
        max_trials: Optional[int] = None,
        return_stats: bool = False,
    ):
        """Run ODE-RNN rollout on packed observations [B, dB/dt, T, 0, H, dt]."""
        active_solver = self.solver if solver is None else solver
        batch, width, _ = x.shape
        teacher_vec = teacher.to(device=x.device, dtype=torch.long)
        max_steps = int(lengths.max().item()) - 1 if lengths is not None else width - 1
        max_steps = max(0, min(max_steps, width - 1))

        state = x.new_zeros((batch, self.hidden_size))
        preds = [x[:, 0, 4]]
        all_stats = []

        for k in range(max_steps):
            row = x[:, k]
            dt = row[:, 5]
            if active_solver == "euler":
                end, step_stats = self.evolve_euler1(state, dt)
            else:
                end, step_stats = self.evolve_dopri5(state, dt, rtol=rtol, atol=atol, max_trials=max_trials)
                if bool(step_stats[:, 2].any()):
                    raise RuntimeError(f"Dopri5 failed to reach interval endpoint at step {k}")

            obs = torch.where(k < teacher_vec, row[:, 4], preds[-1])
            # ODERNN observation input ordering: [B_t, (dB/dt)_t, H_t, T]
            features = torch.stack((row[:, 0], row[:, 1], obs, row[:, 2]), dim=-1)
            z = torch.sigmoid(self.gru_wz(features) + self.gru_uz(end))
            r = torch.sigmoid(self.gru_wr(features) + self.gru_ur(end))
            candidate = torch.tanh(self.gru_wh(features) + self.gru_uh(r * end))
            state = end + z * (candidate - end)
            preds.append(self.head(state)[:, 0])
            if return_stats:
                all_stats.append(step_stats)

        if max_steps < width - 1:
            pad_cols = width - 1 - max_steps
            preds.extend([x.new_zeros(batch)] * pad_cols)
            if return_diagnostics_or_stats := return_stats:
                z_stat = torch.zeros((batch, 3), dtype=torch.int32, device=x.device)
                all_stats.extend([z_stat] * pad_cols)

        y = torch.stack(preds, dim=1)
        if not return_stats:
            return y
        stats_tensor = (
            torch.stack(all_stats, dim=1)
            if all_stats
            else torch.zeros((batch, 0, 3), dtype=torch.int32, device=x.device)
        )
        return y, stats_tensor


PAPER_MODEL_SPECS = {
    "hardcut": {"paper_name": "RateGRU-HC", "cell_model": "hardcut", "hidden": 64, "params": 15873, "macs": 15632, "grid": "resampled"},
    "globalexp": {"paper_name": "RateGRU-GE", "cell_model": "globalexp", "hidden": 64, "params": 15873, "macs": 15632, "grid": "resampled"},
    "expcap": {"paper_name": "RateGRU-EC", "cell_model": "expcap", "hidden": 64, "params": 15873, "macs": 15632, "grid": "resampled"},
    "dtscaled": {"paper_name": "DtScaledGRU", "cell_model": "dtscaled", "hidden": 64, "params": 15873, "macs": 15632, "grid": "resampled"},
    "dtinput": {"paper_name": "DtInputGRU", "cell_model": "dtinput", "hidden": 64, "params": 16065, "macs": 15824, "grid": "resampled"},
    "ode": {"paper_name": "ODE-RNN", "cell_model": "ode", "hidden": 47, "params": 15873, "macs": None, "grid": "resampled"},
    "fixed": {"paper_name": "FixedGRU", "cell_model": "fixed", "hidden": 64, "params": 15873, "macs": 15632, "grid": "fixed"},
    "duration": {"paper_name": "FixedGRU-Dur", "cell_model": "fixed", "hidden": 64, "params": 15873, "macs": 15632, "grid": "fixed"},
    "hc32": {"paper_name": "RateGRU-HC-32", "cell_model": "hardcut", "hidden": 32, "params": 5153, "macs": 5008, "grid": "resampled"},
    "hc_nf": {"paper_name": "RateGRU-HC-NF", "cell_model": "hc_nf", "hidden": 64, "params": 15681, "macs": 15440, "grid": "resampled"},
    "hc_original": {"paper_name": "RateGRU-HC-Orig", "cell_model": "hardcut", "hidden": 64, "params": 15873, "macs": 15632, "grid": "fixed"},
    "ode_euler": {"paper_name": "ODE-RNN (Euler-1)", "cell_model": "ode_euler", "hidden": 47, "params": 15873, "macs": 15615, "grid": "resampled"},
}

_NAME_TO_TAG = {
    **{k: k for k in PAPER_MODEL_SPECS},
    **{v["paper_name"]: k for k, v in PAPER_MODEL_SPECS.items()},
}


def resolve_variant_tag(variant: str) -> str:
    if variant not in _NAME_TO_TAG:
        valid = ", ".join(sorted(PAPER_MODEL_SPECS))
        raise ValueError(f"Unknown model variant '{variant}'. Expected one of: {valid}")
    return _NAME_TO_TAG[variant]


def instantiate_model(variant: str, scheme: str = "SS", **ode_kwargs) -> tuple[nn.Module, Optional[Case], dict]:
    """Instantiate any evaluated model variant and verify its parameter count."""
    tag = resolve_variant_tag(variant)
    spec = PAPER_MODEL_SPECS[tag]
    if tag == "ode":
        model = ODERNN(hidden_size=47, ode_width=68, solver="dopri5", **ode_kwargs)
        case = None
    elif tag == "ode_euler":
        model = ODERNN(hidden_size=47, ode_width=68, solver="euler", **ode_kwargs)
        case = None
    elif tag == "hc_nf":
        case = Case("V1", "hardcut", scheme, 64)
        model = HardCutNoFeedbackModel(case)
    elif tag in ("fixed", "duration"):
        case = Case("V1", "fixed", "fixed", 64)
        model = GRUCellModel(case)
    else:
        eff_scheme = "SS" if tag in ("hc32", "hc_original") and scheme == "fixed" else scheme
        case = Case("V1", spec["cell_model"], eff_scheme, spec["hidden"])
        model = GRUCellModel(case)

    param_count = sum(p.numel() for p in model.parameters())
    if param_count != spec["params"]:
        raise RuntimeError(f"Parameter count mismatch for {tag}: {param_count} != {spec['params']}")
    return model, case, spec
