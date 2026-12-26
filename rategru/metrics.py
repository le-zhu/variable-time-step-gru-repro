"""Evaluation metrics, Hazen P95 statistics, official MC2 scorers, and MAC counters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import h5py
import numpy as np
import torch

from .models import PAPER_MODEL_SPECS, resolve_variant_tag


def hazen_p95(values: Sequence[float]) -> float:
    """Compute the 95th percentile using the Hazen convention reported in the manuscript."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected non-empty finite 1D error array for P95")
    return float(np.percentile(arr, 95, method="hazen"))


def sequence_relative_errors_pct(
    y_norm: torch.Tensor,
    truth_h_phys: torch.Tensor,
    scale_h: float,
    mask: torch.Tensor,
) -> np.ndarray:
    """Per-sequence relative RMS error (%) in physical H (A/m) over the boolean suffix mask."""
    pred_phys = y_norm.to(torch.float64) * float(scale_h)
    ref_phys = truth_h_phys.to(torch.float64)
    diff = torch.where(mask, pred_phys - ref_phys, 0.0)
    target = torch.where(mask, ref_phys, 0.0)
    denom = torch.linalg.vector_norm(target, dim=1)
    if not bool((denom > 0).all()):
        raise ValueError("Zero-norm ground-truth H suffix encountered")
    err = 100.0 * torch.linalg.vector_norm(diff, dim=1) / denom
    out = err.cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite sequence relative error")
    return out


def summarize_five_seeds(per_seed_means: Sequence[float], per_seed_p95s: Sequence[float]) -> dict:
    """Aggregate five-seed mean and P95 arrays with unbiased sample SD (ddof=1)."""
    m = np.asarray(per_seed_means, dtype=np.float64)
    p = np.asarray(per_seed_p95s, dtype=np.float64)
    ddof = 1 if len(m) > 1 else 0
    return {
        "seeds": int(len(m)),
        "mean_pct": float(m.mean()),
        "mean_sd_pp": float(m.std(ddof=ddof)),
        "p95_pct": float(p.mean()),
        "p95_sd_pp": float(p.std(ddof=ddof)),
        "per_seed_mean_pct": [float(v) for v in m],
        "per_seed_p95_pct": [float(v) for v in p],
    }


def count_parameters_and_macs(model: torch.nn.Module, variant: str, *, mean_nfe: Optional[float] = None) -> dict:
    """Return exact parameter count and dense dot-product MACs per predicted point (Table VIII)."""
    tag = resolve_variant_tag(variant)
    spec = PAPER_MODEL_SPECS[tag]
    params = sum(p.numel() for p in model.parameters())
    if params != spec["params"]:
        raise ValueError(f"Parameter count mismatch for {tag}: {params} vs {spec['params']}")
    if tag == "ode":
        # GRU jump + MLP head = 3*(4*47 + 47*47) + (47*32 + 32*16 + 16*1) = 9223
        # Two-layer vector field per function evaluation = 47*68 + 68*47 = 6392
        nfe = 14.0 if mean_nfe is None else float(mean_nfe)
        macs = 9223.0 + 6392.0 * nfe
    else:
        macs = float(spec["macs"])
    return {"variant": tag, "paper_name": spec["paper_name"], "parameters": params, "macs_per_point": macs}


@dataclass(frozen=True)
class OfficialMC2Benchmark:
    """Official MagNet Challenge 2 final-test arrays for one material (A-E)."""

    material: str
    b_seq: np.ndarray          # float64, (N, 1000)
    h_padded: np.ndarray       # float64, (N, 1000), NaN on unknown suffix
    h_true: Optional[np.ndarray]  # float64, (N, 1000), None if only padded inputs provided
    temperature: np.ndarray    # float64, (N,)
    loss: Optional[np.ndarray]    # float64, (N,)
    eval_mask: np.ndarray      # bool, (N, 1000), True on unknown suffix
    known_lengths: np.ndarray  # int64, (N,)


def _orient_2d(arr: np.ndarray, rows: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape[0] == rows:
        return a
    if a.shape[1] == rows:
        return a.T
    raise ValueError(f"Array shape {a.shape} incompatible with row count {rows}")


def load_official_mc2_benchmark(
    data_dir: Union[str, Path],
    material: str,
    *,
    ground_truth_dir: Optional[Union[str, Path]] = None,
) -> OfficialMC2Benchmark:
    """Load official MagNet Challenge 2 test windows from either HDF5 or CSV layout."""
    folder = Path(data_dir)
    gt_folder = Path(ground_truth_dir) if ground_truth_dir is not None else folder

    # Layout 1: HDF5 (<Material>_Testing_Padded.h5 and <Material>_Testing_True.h5)
    padded_candidates = [
        folder / f"{material}_Testing_Padded.h5",
        folder / f"Material {material}_Testing_Padded.h5",
    ]
    true_candidates = [
        gt_folder / f"{material}_Testing_True.h5",
        gt_folder / f"Material {material}_Testing_True.h5",
    ]
    p_h5 = next((p for p in padded_candidates if p.is_file()), None)
    t_h5 = next((p for p in true_candidates if p.is_file()), None)

    if p_h5 is not None:
        with h5py.File(p_h5, "r") as fp:
            temp = np.asarray(fp["T"][()], dtype=np.float64).reshape(-1)
            n_rows = len(temp)
            b_seq = _orient_2d(fp["B_seq"][()], n_rows)
            h_padded = _orient_2d(fp["H_seq"][()], n_rows)
        h_true = loss = None
        if t_h5 is not None:
            with h5py.File(t_h5, "r") as ft:
                h_true = _orient_2d(ft["H_seq"][()], n_rows)
                loss = np.asarray(ft["Loss"][()], dtype=np.float64).reshape(-1)
    else:
        # Layout 2: CSV (<Material>_True_B_seq.csv, <Material>_Padded_H_seq.csv, <Material>_True_T.csv)
        b_seq = np.loadtxt(folder / f"{material}_True_B_seq.csv", delimiter=",", ndmin=2, dtype=np.float64)
        h_padded = np.loadtxt(folder / f"{material}_Padded_H_seq.csv", delimiter=",", ndmin=2, dtype=np.float64)
        temp = np.loadtxt(folder / f"{material}_True_T.csv", delimiter=",", ndmin=1, dtype=np.float64)
        h_true_path = next(
            (p for p in (gt_folder / "H_A_per_m.csv", gt_folder / f"{material}_True_H_seq.csv") if p.is_file()),
            None,
        )
        loss_path = next(
            (p for p in (gt_folder / "True_Loss.csv", gt_folder / f"{material}_True_Loss.csv") if p.is_file()),
            None,
        )
        h_true = np.loadtxt(h_true_path, delimiter=",", ndmin=2, dtype=np.float64) if h_true_path else None
        loss = np.loadtxt(loss_path, delimiter=",", ndmin=1, dtype=np.float64) if loss_path else None

    eval_mask = ~np.isfinite(h_padded)
    known = (~eval_mask).sum(axis=1).astype(np.int64)
    if not np.array_equal(~eval_mask, np.arange(b_seq.shape[1])[None, :] < known[:, None]):
        raise ValueError(f"{material}: non-contiguous NaN mask in Padded_H_seq")
    return OfficialMC2Benchmark(
        material=material,
        b_seq=b_seq,
        h_padded=h_padded,
        h_true=h_true,
        temperature=temp,
        loss=loss,
        eval_mask=eval_mask,
        known_lengths=known,
    )


def score_official_mc2_predictions(
    gt: OfficialMC2Benchmark,
    h_pred: np.ndarray,
    *,
    percentile_method: str = "hazen",
) -> dict:
    """Compute official MC2 SRE (%) and NERE (%) metrics (pooled mean and prefix-group macro P95)."""
    if gt.h_true is None or gt.loss is None:
        raise ValueError(f"Ground-truth H_seq and Loss are required to score Material {gt.material}")
    pred = np.asarray(h_pred, dtype=np.float64)
    if pred.shape != gt.h_true.shape or not np.isfinite(pred[gt.eval_mask]).all():
        raise ValueError("Invalid prediction array shape or non-finite predicted suffix")

    n_rows = len(gt.known_lengths)
    sre_pct = np.empty(n_rows, dtype=np.float64)
    nere_pct = np.empty(n_rows, dtype=np.float64)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz

    for i in range(n_rows):
        u = gt.eval_mask[i]
        diff_h = pred[i, u] - gt.h_true[i, u]
        true_h = gt.h_true[i, u]
        true_b = gt.b_seq[i, u]
        sre_pct[i] = 100.0 * np.sqrt(np.mean(diff_h**2)) / np.sqrt(np.mean(true_h**2))
        dw_pred = float(trapz_fn(pred[i, u], x=true_b))
        dw_true = float(trapz_fn(true_h, x=true_b))
        nere_pct[i] = 100.0 * abs(dw_pred - dw_true) / abs(float(gt.loss[i]))

    by_prefix = {}
    for k0 in sorted(np.unique(gt.known_lengths).tolist()):
        idx = gt.known_lengths == k0
        by_prefix[str(int(k0))] = {
            "count": int(idx.sum()),
            "sre": {
                "mean_pct": float(sre_pct[idx].mean()),
                "p95_pct": float(np.percentile(sre_pct[idx], 95, method=percentile_method)),
            },
            "nere": {
                "mean_pct": float(nere_pct[idx].mean()),
                "p95_pct": float(np.percentile(nere_pct[idx], 95, method=percentile_method)),
            },
        }

    # Table VII convention: equal-weight mean across all official windows; P95 averaged across prefix groups.
    prefix_groups = list(by_prefix.values())
    return {
        "material": gt.material,
        "rows": n_rows,
        "percentile_method": percentile_method,
        "sre_mean_pct": float(sre_pct.mean()),
        "sre_prefix_macro_p95_pct": float(np.mean([g["sre"]["p95_pct"] for g in prefix_groups])),
        "sre_pooled_p95_pct": float(np.percentile(sre_pct, 95, method=percentile_method)),
        "nere_mean_pct": float(nere_pct.mean()),
        "nere_prefix_macro_p95_pct": float(np.mean([g["nere"]["p95_pct"] for g in prefix_groups])),
        "nere_pooled_p95_pct": float(np.percentile(nere_pct, 95, method=percentile_method)),
        "by_prefix": by_prefix,
        "sre_per_window_pct": sre_pct,
        "nere_per_window_pct": nere_pct,
    }
