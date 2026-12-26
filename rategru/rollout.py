"""Multi-backend inference dispatcher (pure PyTorch reference and optional fused CUDA)."""

from __future__ import annotations

from typing import Optional

import warnings

import torch

from .models import GRUCellModel, HardCutNoFeedbackModel, ODERNN


def _rollout_pytorch(
    model: torch.nn.Module,
    x: torch.Tensor,
    teacher: torch.Tensor,
    lengths: Optional[torch.Tensor],
    return_diagnostics: bool,
    ode_kwargs: dict,
):
    if isinstance(model, ODERNN):
        return model.rollout_pytorch(
            x,
            teacher,
            lengths,
            return_stats=return_diagnostics,
            **ode_kwargs,
        )
    return model.rollout_pytorch(x, teacher, lengths, return_diagnostics=return_diagnostics)


def _rollout_cuda_fused(
    model: torch.nn.Module,
    x: torch.Tensor,
    teacher: torch.Tensor,
    lengths: Optional[torch.Tensor],
    return_diagnostics: bool,
    ode_kwargs: dict,
):
    x_c = x.contiguous()
    tf_c = teacher.to(device=x.device, dtype=torch.int32).contiguous()
    len_c = (
        lengths.to(device=x.device, dtype=torch.int32).contiguous()
        if lengths is not None
        else torch.full((len(x_c),), x_c.size(1), dtype=torch.int32, device=x.device)
    )

    if isinstance(model, ODERNN):
        if model.solver == "euler":
            if ode_kwargs:
                return model.rollout_pytorch(x_c, tf_c, len_c, return_stats=return_diagnostics, **ode_kwargs)
            from training.ode_euler import rollout as euler_rollout

            y = euler_rollout(model, x_c, tf_c)
            if not return_diagnostics:
                return y
            stats = torch.zeros((len(x_c), x_c.size(1) - 1, 3), dtype=torch.int32, device=x.device)
            stats[:, :, 0] = 1
            return y, stats
        if set(ode_kwargs) - {"rtol", "atol"}:
            return model.rollout_pytorch(x_c, tf_c, len_c, return_stats=return_diagnostics, **ode_kwargs)
        from training.ode_dopri5 import rollout as dopri_rollout

        y, stats = dopri_rollout(model, x_c, tf_c, **ode_kwargs)
        return (y, stats) if return_diagnostics else y

    if isinstance(model, (GRUCellModel, HardCutNoFeedbackModel)):
        from training.gru_fused import rollout as gru_rollout, trace_update_coefficients

        if return_diagnostics:
            return trace_update_coefficients(model, x_c, tf_c)
        return gru_rollout(model, x_c, tf_c, len_c)

    raise TypeError(f"Unsupported model class: {type(model)!r}")


@torch.inference_mode()
def rollout_batch(
    model: torch.nn.Module,
    x: torch.Tensor,
    teacher: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    *,
    backend: str = "pytorch",
    return_diagnostics: bool = False,
    **ode_kwargs,
):
    """Execute batch autoregressive inference using the requested backend.

    Supported backends:
      - ``"pytorch"`` (default): portable pure-PyTorch FP32 rollout on CPU or CUDA (no compilation required).
      - ``"cuda_fused"``: compiled FP32 CUDA rollout kernel (requires CUDA GPU and NVRTC / nvcc).
      - ``"auto"``: uses ``"cuda_fused"`` when ``x`` is on CUDA and the CUDA extension compiles cleanly,
        falling back to ``"pytorch"`` otherwise.
    """
    if backend not in ("pytorch", "cuda_fused", "auto"):
        raise ValueError(f"Unsupported inference backend '{backend}'. Choose 'pytorch', 'cuda_fused', or 'auto'.")

    if backend == "pytorch":
        return _rollout_pytorch(model, x, teacher, lengths, return_diagnostics, ode_kwargs)

    if backend == "cuda_fused":
        if not x.is_cuda:
            raise RuntimeError("backend='cuda_fused' requires input tensors and model on a CUDA GPU.")
        return _rollout_cuda_fused(model, x, teacher, lengths, return_diagnostics, ode_kwargs)

    # backend == "auto"
    if x.is_cuda:
        try:
            return _rollout_cuda_fused(model, x, teacher, lengths, return_diagnostics, ode_kwargs)
        except Exception as exc:
            warnings.warn(
                f"Fused CUDA rollout unavailable ({type(exc).__name__}: {exc}); falling back to pure PyTorch.",
                RuntimeWarning,
                stacklevel=2,
            )
    return _rollout_pytorch(model, x, teacher, lengths, return_diagnostics, ode_kwargs)
