"""Smoke and cross-backend parity tests for all 12 model architectures."""

from __future__ import annotations

import pytest
import torch

from rategru.metrics import count_parameters_and_macs
from rategru.models import PAPER_MODEL_SPECS, instantiate_model
from rategru.rollout import rollout_batch


@pytest.mark.parametrize("variant", sorted(PAPER_MODEL_SPECS.keys()))
def test_pure_pytorch_rollout_all_variants(variant: str):
    torch.manual_seed(123)
    scheme = "fixed" if variant in ("fixed", "duration") else "SS"
    model, _case, spec = instantiate_model(variant, scheme)
    model.eval()

    comp = count_parameters_and_macs(model, variant)
    assert comp["parameters"] == spec["params"]

    x = torch.randn((3, 16, 6), dtype=torch.float32) * 0.2
    x[:, :, 3] = 0.0
    x[:, :, 5] = 0.15
    tf = torch.tensor([0, 4, 8], dtype=torch.int32)
    lens = torch.tensor([10, 14, 16], dtype=torch.int32)

    y = rollout_batch(model, x, tf, lens, backend="pytorch")
    assert y.shape == (3, 16)
    assert torch.isfinite(y).all()

    if variant == "hc_nf":
        x_perturbed_h = x.clone()
        x_perturbed_h[:, :, 4] += 50.0
        y2 = rollout_batch(model, x_perturbed_h, tf, lens, backend="pytorch")
        torch.testing.assert_close(y[:, 1:], y2[:, 1:], rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("variant", sorted(PAPER_MODEL_SPECS.keys()))
def test_pytorch_vs_cuda_fused_parity(variant: str):
    torch.manual_seed(42)
    scheme = "fixed" if variant in ("fixed", "duration") else "SS"
    model, _case, _spec = instantiate_model(variant, scheme)
    model = model.cuda().eval()

    x = (torch.randn((4, 24, 6), device="cuda", dtype=torch.float32) * 0.25).contiguous()
    x[:, :, 3] = 0.0
    x[:, ::2, 5] = 0.05
    x[:, 1::2, 5] = 1.40
    tf = torch.tensor([2, 5, 10, 15], device="cuda", dtype=torch.int32)

    y_pt = rollout_batch(model, x, tf, backend="pytorch")
    y_cu = rollout_batch(model, x, tf, backend="cuda_fused")
    torch.testing.assert_close(y_cu, y_pt, rtol=3e-5, atol=3e-5)


def test_auto_backend_falls_back_on_cuda_compile_failure(monkeypatch):
    import rategru.rollout as rollout_mod

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _case, _spec = instantiate_model("hardcut", "SS")
    model = model.to(device).eval()
    x = (torch.randn((2, 12, 6), device=device, dtype=torch.float32) * 0.2).contiguous()
    x[:, :, 5] = 0.1
    tf = torch.tensor([2, 4], device=device, dtype=torch.int32)

    y_ref = rollout_batch(model, x, tf, backend="pytorch")

    if device.type == "cuda":
        def _boom(*_args, **_kwargs):
            raise RuntimeError("simulated NVRTC compilation failure")

        monkeypatch.setattr(rollout_mod, "_rollout_cuda_fused", _boom)
        with pytest.warns(RuntimeWarning, match="falling back to pure PyTorch"):
            y_auto = rollout_batch(model, x, tf, backend="auto")
    else:
        y_auto = rollout_batch(model, x, tf, backend="auto")

    torch.testing.assert_close(y_auto, y_ref, rtol=0.0, atol=0.0)


def test_trainer_run_identity_safeguard(tmp_path):
    from training.trainer import _verify_or_record_run_identity

    out = tmp_path / "run_a"
    out.mkdir()
    ident = {"material": "N87", "variant": "hardcut", "scheme": "SS", "seed": 42, "transfer_10x": False}
    _verify_or_record_run_identity(out, ident)
    # Matching resume succeeds
    _verify_or_record_run_identity(out, ident)
    # Mismatched variant or seed is rejected
    with pytest.raises(RuntimeError, match="different run configuration"):
        _verify_or_record_run_identity(out, {**ident, "variant": "expcap"})

    # Pre-existing result.json without run_meta.json is rejected
    legacy = tmp_path / "legacy_run"
    (legacy / "p12").mkdir(parents=True)
    (legacy / "p12" / "result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="without a matching run_meta.json"):
        _verify_or_record_run_identity(legacy, ident)
