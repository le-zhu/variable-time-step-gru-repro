"""Three-stage CUDA training loop, FP32 safeguards, and 13-point Stage-3 lr3 selection."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from rategru.cache import PhysicalDataset
from rategru.models import Case, instantiate_model, resolve_variant_tag
from .cuda_driver import require_cuda_training_environment
from .duration import DURATION_CASE, MatchedDurationTrainingGrid, MatchedDurationUpdate
from .gru_fused import CudaGrid, clip_gradients_with_recovery, rollout as gru_rollout
from .ode_dopri5 import OdeDopri5Update, evaluate_ode_dopri5
from .ode_euler import OdeEulerUpdate, evaluate_ode_euler

LR3_GRID = (0.001, 0.0015, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1)


@dataclass(frozen=True)
class TrainSchedule:
    p1: int = 50
    p2: int = 50
    p3: int = 150
    width12: int = 100
    width3: int = 1000
    lr12: float = 0.001
    scheduler_patience: int = 4
    patience: int = 12
    recover_norm: bool = True
    seed: int = 42


def configure_cuda_reproducibility(seed: int) -> None:
    require_cuda_training_environment()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_plateau_scheduler(optimizer: torch.optim.Optimizer, user_patience: int):
    if int(user_patience) < 1:
        raise ValueError("scheduler_patience must be >= 1")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=int(user_patience) - 1,
        factor=0.5,
    )


def _sampling_generators(seed: int):
    return np.random.default_rng(seed), np.random.default_rng(np.random.SeedSequence([seed, 1]))


def _errors(pred: torch.Tensor, truth: torch.Tensor, mean: float, scale: float, mask: torch.Tensor) -> torch.Tensor:
    phys_pred = mean + scale * pred
    phys_truth = mean + scale * truth
    diff = torch.where(mask, phys_pred - phys_truth, 0.0)
    actual = torch.where(mask, phys_truth, 0.0)
    return torch.linalg.vector_norm(diff, dim=1) / torch.linalg.vector_norm(actual, dim=1)


class GruGraphUpdate:
    """CUDA-graph captured minibatch update with FP64 gradient-norm recovery."""

    def __init__(self, model, optimizer, grid: CudaGrid, rows: torch.Tensor, width: int, recover_norm: bool = True):
        self.x = grid.gather(rows, width)
        self.tf = torch.full((len(rows),), 10, dtype=torch.int32, device=self.x.device)
        params = list(model.parameters())
        snapshots = [p.detach().clone() for p in params]
        slots = {p: {k: v.clone() for k, v in state.items()} for p, state in optimizer.state.items()}
        self.mask = torch.arange(width, device=self.x.device)[None, :] > 0
        mean, scale = grid.scales[1], grid.scales[4]

        def step_fn():
            optimizer.zero_grad(set_to_none=True)
            pred = gru_rollout(model, self.x, self.tf)
            loss = _errors(pred, self.x[:, :, 4], mean, scale, self.mask).mean()
            loss.backward()
            bad_loss = ~loss.isfinite()
            if recover_norm:
                invalid, recovered = clip_gradients_with_recovery(params, 20)
            else:
                invalid = ~torch.nn.utils.clip_grad_norm_(params, 20.0).isfinite()
            bad_grad = invalid & ~bad_loss
            optimizer.found_inf = (bad_loss | bad_grad).float()
            optimizer.step()
            metrics = (loss.detach(), bad_loss, bad_grad)
            return torch.stack((*metrics, recovered) if recover_norm else metrics)

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                step_fn()
        torch.cuda.current_stream().wait_stream(warm)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.metrics = step_fn()
        del optimizer.found_inf
        with torch.no_grad():
            for p, snap in zip(params, snapshots):
                p.copy_(snap)
                for key, slot in optimizer.state[p].items():
                    if p in slots:
                        slot.copy_(slots[p][key])
                    else:
                        slot.zero_()


@torch.no_grad()
def evaluate_gru(model, grid: CudaGrid):
    order = np.argsort(grid.lengths, kind="stable")
    result = np.empty((len(order), 3), dtype=np.float64)
    for i in range(0, len(order), 32):
        ids = order[i : i + 32]
        width = int(grid.lengths[ids].max())
        x = grid.gather(grid.layout(ids), width)
        lens = torch.as_tensor(grid.lengths[ids], dtype=torch.int32, device=x.device)
        pred = gru_rollout(model, x, torch.full_like(lens, 100), lengths=lens)
        t = torch.arange(width, device=x.device)[None, :]
        active = (t > 0) & (t < lens[:, None])
        masks = (active, active & (t < 100), active & (t >= 100))
        result[ids] = (
            torch.stack([_errors(pred, x[:, :, 4], grid.scales[1], grid.scales[4], m) for m in masks], dim=1)
            .cpu()
            .numpy()
        )
    if not np.isfinite(result[:, 0]).all():
        raise FloatingPointError("Non-finite validation or holdout scores")
    summary = {}
    for j, name in enumerate(("full", "prefix", "suffix")):
        good = np.isfinite(result[:, j])
        sub = result[good, j]
        summary[name] = {
            "mean": float(sub.mean()) if good.any() else None,
            "p95": float(np.percentile(sub, 95)) if good.any() else None,
            "rows": int(len(good)),
            "finite_rows": int(good.sum()),
        }
    return summary, result


class RecoveryPoint:
    """In-place parameter and AdamW state snapshot preserving CUDA-graph addresses."""

    def __init__(self, model, opt, scheduler):
        self.live = list(model.state_dict().values())
        self.live.extend(slot for slots in opt.state.values() for slot in slots.values())
        self.saved = [torch.empty_like(v) for v in self.live]
        self.scheduler = scheduler
        self.save(0)

    def save(self, epoch_number: int) -> None:
        torch._foreach_copy_(self.saved, self.live)
        self.scheduler_state = deepcopy(self.scheduler.state_dict())
        self.epoch = epoch_number

    def restore(self, rate: torch.Tensor, lr: float) -> None:
        torch._foreach_copy_(self.live, self.saved)
        self.scheduler.load_state_dict(deepcopy(self.scheduler_state))
        self.scheduler.num_bad_epochs = 0
        rate.fill_(lr)
        self.scheduler.optimizer.param_groups[0]["lr"] = rate
        self.scheduler._last_lr = [lr]


def _run_epoch(grid, graphs, width: int, boundary: Optional[int], order_rng, crop_rng, warm_rng) -> dict:
    order = torch.cat(list(DataLoader(range(len(grid.lengths)), batch_size=16, shuffle=True, generator=order_rng))).numpy()
    span = grid.lengths[order] - width
    if (span < 0).any():
        raise ValueError("A training sequence is shorter than the requested segment width")
    starts = np.zeros_like(span)
    use = span > 0
    starts[use] = crop_rng.integers(0, span[use] + 1)
    rows = grid.layout(order, starts)
    bounds = (
        torch.from_numpy(warm_rng.integers(10, 101, len(rows), dtype=np.int32)).to(rows.device)
        if boundary is None
        else None
    )
    metric_count = next(iter(graphs.values())).metrics.numel()
    logs = grid.data.raw.new_empty(((len(rows) + 15) // 16, metric_count))
    for batch_idx, i in enumerate(range(0, len(rows), 16)):
        group = rows[i : i + 16]
        step = graphs[len(group)]
        grid.gather(group, width, step.x)
        if bounds is None:
            step.tf.fill_(int(boundary))
        else:
            step.tf.copy_(bounds[i : i + len(group)])
        step.graph.replay()
        logs[batch_idx].copy_(step.metrics)
    values = logs.cpu().numpy()
    good = values[:, 1:3].sum(1) == 0
    sizes = np.full(len(values), 16)
    sizes[-1] = len(rows) - 16 * (len(values) - 1)
    return {
        "loss": float(np.average(values[good, 0], weights=sizes[good])) if good.any() else None,
        "updates": int(good.sum()),
        "skipped_loss": int(values[:, 1].sum()),
        "skipped_gradient": int(values[:, 2].sum()),
        **({"recovered_norm": int(values[good, 3].sum())} if metric_count == 4 else {}),
    }


def _resolve_backend_hooks(tag: str, scheme: str):
    orig_grid = tag == "hc_original"
    if tag == "ode":
        grid_case = Case("V1", "expcap", scheme, 64)
        return grid_case, OdeDopri5Update, evaluate_ode_dopri5, lambda d, c, s: CudaGrid(d, c, s)
    if tag == "ode_euler":
        grid_case = Case("V1", "expcap", scheme, 64)
        return grid_case, OdeEulerUpdate, evaluate_ode_euler, lambda d, c, s: CudaGrid(d, c, s)
    if tag == "duration":
        return (
            DURATION_CASE,
            MatchedDurationUpdate,
            evaluate_gru,
            lambda d, c, s: MatchedDurationTrainingGrid(d, c) if s == "train" else CudaGrid(d, c, s),
        )
    _m, case, _sp = instantiate_model(tag, scheme)
    return case, GruGraphUpdate, evaluate_gru, lambda d, c, s: CudaGrid(d, c, s, original_training_grid=orig_grid)


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def train_stage(
    data: PhysicalDataset,
    variant: str,
    scheme: str,
    stage: str,
    out_dir: Path,
    *,
    init_checkpoint: Optional[Path] = None,
    lr3: Optional[float] = None,
    schedule: TrainSchedule = TrainSchedule(),
) -> dict:
    """Execute either Stages 1-2 ('p12') or one Stage-3 branch ('p3') on CUDA."""
    require_cuda_training_environment()
    tag = resolve_variant_tag(variant)
    eff_scheme = "fixed" if tag in ("fixed", "duration") else scheme
    configure_cuda_reproducibility(schedule.seed)

    model, _case, _spec = instantiate_model(tag, eff_scheme)
    model = model.cuda()
    pre = stage == "p12"
    if not pre:
        if init_checkpoint is None or not init_checkpoint.is_file():
            raise FileNotFoundError(f"Stage-3 training requires init_checkpoint: {init_checkpoint}")
        if lr3 is None:
            raise ValueError("Stage-3 training requires lr3")
        model.load_state_dict(torch.load(init_checkpoint, map_location="cuda", weights_only=True), strict=True)

    grid_case, make_update, evaluate_fn, make_grid = _resolve_backend_hooks(tag, eff_scheme)
    train_grid = make_grid(data, grid_case, "train")
    val_grid = None if pre else make_grid(data, grid_case, "val")

    order_rng = torch.Generator().manual_seed(schedule.seed)
    crop_rng, warm_rng = _sampling_generators(schedule.seed)
    best, best_epoch, stale = float("inf"), 0, 0
    rollback = None
    out_dir.mkdir(parents=True, exist_ok=True)

    phases = ((1, schedule.p1), (2, schedule.p2)) if pre else ((3, schedule.p3),)
    for phase, limit in phases:
        rate = torch.tensor(schedule.lr12 if pre else float(lr3), device="cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01, capturable=True, fused=True)
        scheduler = build_plateau_scheduler(opt, schedule.scheduler_patience)
        width = schedule.width12 if pre else schedule.width3
        sizes = {min(16, len(train_grid.lengths)), len(train_grid.lengths) % 16 or 16}
        graphs = {
            n: make_update(model, opt, train_grid, train_grid.layout(np.arange(n)), width, schedule.recover_norm)
            for n in sorted(sizes)
        }
        point = RecoveryPoint(model, opt, scheduler)
        failure = None
        e = 0

        with (out_dir / "epochs.jsonl").open("a", encoding="utf-8") as log:
            for e in range(1, limit + 1):
                boundary = width if phase == 1 else (int(10 + (width - 10) * (1 - e / limit)) if phase == 2 else None)
                row = {"phase": phase, "epoch": e, "lr": float(rate.item())}
                row.update(_run_epoch(train_grid, graphs, width, boundary, order_rng, crop_rng, warm_rng))

                if not row["updates"]:
                    if rollback is not None:
                        failure = "zero_updates_after_rollback"
                    else:
                        new_lr = row["lr"] * 0.5
                        point.restore(rate, new_lr)
                        stale = 0
                        rollback = {
                            "phase": phase,
                            "epoch": e,
                            "restored_epoch": point.epoch,
                            "old_lr": row["lr"],
                            "new_lr": new_lr,
                        }
                        row["rollback"] = rollback
                elif pre:
                    point.save(e)
                else:
                    try:
                        val_summary, _ = evaluate_fn(model, val_grid)
                    except FloatingPointError:
                        failure = "nonfinite_validation"
                    else:
                        row["validation"] = val_summary
                        score = val_summary["full"]["mean"]
                        scheduler.step(score)
                        rate.fill_(float(opt.param_groups[0]["lr"]))
                        opt.param_groups[0]["lr"] = rate
                        if score < best:
                            best, best_epoch, stale = score, e, 0
                            point.save(e)
                            torch.save(model.state_dict(), out_dir / "model.pt")
                        else:
                            stale += 1

                if e == limit and not point.epoch:
                    failure = failure or "no_valid_epoch_within_budget"
                if failure:
                    row["failure"] = failure
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if failure or (not pre and stale >= schedule.patience):
                    break

        if failure:
            res = {
                "status": "failed",
                "reason": failure,
                "phase": phase,
                "stopped_epoch": e,
                "lr3": lr3,
                "rollback": rollback,
                "best_epoch": best_epoch,
                "best_validation": best if best_epoch else None,
            }
            _save_json(out_dir / "result.json", res)
            return res
        del graphs, scheduler, opt, point

    if pre:
        torch.save(model.state_dict(), out_dir / "model.pt")
        res = {"status": "completed", "epochs": [schedule.p1, schedule.p2], "rollback": rollback, "schedule": asdict(schedule)}
    else:
        res = {
            "status": "completed",
            "lr3": float(lr3),
            "best_validation": float(best),
            "best_epoch": int(best_epoch),
            "stopped_epoch": int(e),
            "rollback": rollback,
        }
    _save_json(out_dir / "result.json", res)
    return res


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_or_record_run_identity(out_dir: Path, expected_identity: dict) -> None:
    meta_path = out_dir / "run_meta.json"
    has_existing_results = any(
        p.is_file() for p in (out_dir / "p12" / "result.json", *out_dir.glob("p3_*/result.json"))
    )
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing != expected_identity:
            raise RuntimeError(
                f"Output directory '{out_dir}' already holds results for a different run configuration "
                f"(existing={existing} vs requested={expected_identity}). Use a fresh --output-dir."
            )
    elif has_existing_results:
        raise RuntimeError(
            f"Output directory '{out_dir}' contains pre-existing result.json files without a matching run_meta.json. "
            "Use a fresh --output-dir to avoid mixing incompatible checkpoints."
        )
    else:
        _save_json(meta_path, expected_identity)


def run_three_stage_training(
    cache_dir: Union[str, Path],
    output_dir: Union[str, Path],
    variant: str,
    *,
    scheme: str = "SS",
    seed: int = 42,
    lr3_candidates: Sequence[float] = LR3_GRID,
    pretrained_checkpoint: Optional[Union[str, Path]] = None,
    transfer_10x: bool = False,
    schedule: Optional[TrainSchedule] = None,
) -> dict:
    """Run the full 3-stage pipeline (or Stage-3 continuation/transfer) and select the best lr3 on validation."""
    require_cuda_training_environment()
    tag = resolve_variant_tag(variant)
    eff_scheme = "fixed" if tag in ("fixed", "duration") else scheme
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = PhysicalDataset.load(cache_dir, device="cuda", verify_digest=True)

    if schedule is None:
        if transfer_10x:
            schedule = TrainSchedule(p1=0, p2=0, p3=1500, scheduler_patience=40, patience=120, seed=seed)
        elif pretrained_checkpoint is not None:
            schedule = TrainSchedule(p1=0, p2=0, seed=seed)
        else:
            schedule = TrainSchedule(seed=seed)

    init_ckpt_sha = _file_sha256(Path(pretrained_checkpoint)) if pretrained_checkpoint is not None else None
    run_identity = {
        "material": data.manifest.get("material"),
        "cache_digest": data.manifest.get("digest"),
        "variant": tag,
        "scheme": eff_scheme,
        "seed": int(seed),
        "transfer_10x": bool(transfer_10x),
        "pretrained_checkpoint_sha256": init_ckpt_sha,
        "schedule": asdict(schedule),
    }
    _verify_or_record_run_identity(out, run_identity)

    if pretrained_checkpoint is not None:
        p12_ckpt = Path(pretrained_checkpoint)
    else:
        p12_dir = out / "p12"
        if not (p12_dir / "result.json").is_file():
            p12_res = train_stage(data, tag, eff_scheme, "p12", p12_dir, schedule=schedule)
        else:
            p12_res = json.loads((p12_dir / "result.json").read_text(encoding="utf-8"))
        if p12_res["status"] != "completed":
            raise RuntimeError(f"Pretraining (Stages 1-2) failed: {p12_res}")
        p12_ckpt = p12_dir / "model.pt"

    branch_records = {}
    for lr_val in lr3_candidates:
        lr_str = f"{lr_val:g}"
        b_dir = out / f"p3_{lr_str}"
        if not (b_dir / "result.json").is_file():
            rec = train_stage(data, tag, eff_scheme, "p3", b_dir, init_checkpoint=p12_ckpt, lr3=float(lr_val), schedule=schedule)
        else:
            rec = json.loads((b_dir / "result.json").read_text(encoding="utf-8"))
        branch_records[lr_str] = rec

    scores = {k: (r["best_validation"] if r["status"] == "completed" else None) for k, r in branch_records.items()}
    failures = {k: r["reason"] for k, r in branch_records.items() if r["status"] == "failed"}
    eligible = [k for k, v in scores.items() if v is not None]
    if not eligible:
        sel = {"status": "failed", "reason": "no_eligible_lr", "candidates": scores, "failed_candidates": failures}
        _save_json(out / "selection" / "result.json", sel)
        return sel

    best_key = min(eligible, key=lambda k: (scores[k], float(k)))
    best_ckpt = out / f"p3_{best_key}" / "model.pt"

    model, _c, _sp = instantiate_model(tag, eff_scheme)
    model = model.cuda().eval()
    model.load_state_dict(torch.load(best_ckpt, map_location="cuda", weights_only=True), strict=True)
    grid_case, _upd, evaluate_fn, make_grid = _resolve_backend_hooks(tag, eff_scheme)
    val_summary, val_rows = evaluate_fn(model, make_grid(data, grid_case, "val"))
    holdout_summary = None
    test_rows = np.empty((0, 3), dtype=np.float64)
    if len(data.splits["test"]) > 0:
        holdout_summary, test_rows = evaluate_fn(model, make_grid(data, grid_case, "test"))

    sel_dir = out / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)
    np.savez(sel_dir / "row_errors.npz", val=val_rows, val_ids=data.splits["val"], test=test_rows, test_ids=data.splits["test"])
    sel = {
        "status": "completed",
        "variant": tag,
        "scheme": eff_scheme,
        "seed": int(seed),
        "material": data.manifest["material"],
        "lr3": float(best_key),
        "best_epoch": int(branch_records[best_key]["best_epoch"]),
        "checkpoint": f"p3_{best_key}/model.pt",
        "validation": val_summary,
        "holdout": holdout_summary,
        "candidates": scores,
        "failed_candidates": failures,
    }
    _save_json(sel_dir / "result.json", sel)
    return sel
