"""Generate representative N87 waveform figures: Fig. 7 (16x/32x uniform), Fig. 8 (1-9 random zoom), and Fig. 10 (HC vs HC-NF sync)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from figures.style import apply_paper_plot_style, figure_size, line_width, marker_area, marker_size, paper_matplotlib_rc
from rategru.cache import PhysicalDataset
from rategru.features import build_grid_batch, random_positions
from rategru.metrics import sequence_relative_errors_pct
from rategru.registry import load_released_checkpoint
from rategru.rollout import rollout_batch

HC_SEED = 46
NF_SEED = 45
RANDOM_GRID_SEED = 45
WARMUP_ORIGINAL_STEPS = 100


def _padded_limits(values, pad_fraction: float = 0.06, min_pad: float = 0.01):
    flat = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in values])
    finite = flat[np.isfinite(flat)]
    low, high = float(np.min(finite)), float(np.max(finite))
    span = high - low
    pad = max(span * pad_fraction, min_pad) if span > 0 else max(abs(low) * pad_fraction, 1.0)
    return low - pad, high + pad


@torch.inference_mode()
def _run_rollout(model, data: PhysicalDataset, ids, coords, scales, *, is_nf: bool, backend: str):
    x, tf, lens, mask, truth_h = build_grid_batch(data.raw, data.temp, data.offsets, ids, coords, scales)
    tf_run = torch.zeros_like(tf) if is_nf else tf
    y_norm = rollout_batch(model, x, tf_run, lens, backend=backend)
    err = sequence_relative_errors_pct(y_norm, truth_h, scales[4], mask) / 100.0
    sh, sb = float(scales[4]), float(scales[3])
    return (
        err,
        (y_norm * sh).cpu().numpy(),
        truth_h.cpu().numpy(),
        (x[:, :, 0] * sb).cpu().numpy(),
        lens.cpu().numpy(),
    )


def draw_fig7_uniform_16_32(hc_model, data: PhysicalDataset, rows_50: np.ndarray, scales: list[float], out_dir: Path, backend: str) -> Path:
    test_ids = data.splits["test"]
    per_factor = {}
    for factor in (16, 32):
        coords = [np.arange(0, 32016, factor, dtype=np.int64)] * len(rows_50)
        err, pred_h, true_h, b_phys, lens = _run_rollout(
            hc_model, data, test_ids[rows_50], coords, scales, is_nf=False, backend=backend
        )
        per_factor[factor] = {"err": err, "pred_h": pred_h, "true_h": true_h, "b_phys": b_phys, "lens": lens}

    m16, m32 = float(per_factor[16]["err"].mean()), float(per_factor[32]["err"].mean())
    chosen = min(
        range(len(rows_50)),
        key=lambda p: abs(float(per_factor[16]["err"][p]) - m16) / m16 + abs(float(per_factor[32]["err"][p]) - m32) / m32,
    )
    row_idx = int(rows_50[chosen])

    stem = "uniform_waveforms_16_32"
    original_start, original_end = 16, 16000
    windowed_items, h_values, b_values = [], [], []
    for factor in (16, 32):
        item = per_factor[factor]
        length = int(item["lens"][chosen])
        steps = np.arange(length)
        mask = (steps >= int(math.ceil(original_start / factor))) & (steps <= int(math.floor(original_end / factor)))
        b_true = item["b_phys"][chosen, :length][mask]
        h_true = item["true_h"][chosen, :length][mask]
        h_pred = item["pred_h"][chosen, :length][mask]
        windowed_items.append(
            {"factor": factor, "steps": steps[mask], "b_true": b_true, "h_true": h_true, "h_pred": h_pred, "row_err": float(item["err"][chosen])}
        )
        h_values.extend([h_true, h_pred])
        b_values.append(1000.0 * b_true)

    h_low, h_high = _padded_limits(h_values, pad_fraction=0.06)
    h_ylim = (h_low - 0.14 * (h_high - h_low), h_high)
    b_low, b_high = _padded_limits(b_values, pad_fraction=0.06)
    b_ylim = (b_low - 0.14 * (b_high - b_low), b_high)

    with plt.rc_context(paper_matplotlib_rc(font_size=8)):
        true_w, pred_w, b_w = line_width(stem, 0.72), line_width(stem, 0.6), line_width(stem, 0.42)
        grid_w, spine_w, tick_w = line_width(stem, 0.6), line_width(stem, 0.8), line_width(stem, 0.8)
        tick_len = marker_size(stem, 3.5)
        fig, axes = plt.subplots(2, 1, figsize=figure_size(stem), dpi=180, sharex=False)
        handles = labels = None
        for ax, plot_item in zip(axes.ravel(), windowed_items):
            tl = ax.plot(plot_item["steps"], plot_item["h_true"], linewidth=true_w, color="#111111", label=r"True $H$")[0]
            pl = ax.plot(plot_item["steps"], plot_item["h_pred"], linewidth=pred_w, color="#d62728", label=r"Pred $H$")[0]
            b_ax = ax.twinx()
            bl = b_ax.plot(plot_item["steps"], 1000.0 * plot_item["b_true"], linewidth=b_w, color="#6F768A", alpha=0.72, label=r"$B$ input")[0]
            ax.set_ylim(*h_ylim)
            b_ax.set_ylim(*b_ylim)
            b_ax.tick_params(axis="y", labelsize=8, labelcolor="#6F768A", pad=1, width=tick_w, length=tick_len)
            for sp in b_ax.spines.values():
                sp.set_linewidth(spine_w)
            if handles is None:
                handles = [tl, pl, bl]
                labels = [h.get_label() for h in handles]
            ax.text(0.5, 0.02, f"{plot_item['factor']}\u00d7, row err = {100.0 * plot_item['row_err']:.2f}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
            ax.grid(True, color="#e4e4e4", linewidth=grid_w)
            ax.tick_params(labelsize=8, pad=1, width=tick_w, length=tick_len)
            for sp in ax.spines.values():
                sp.set_linewidth(spine_w)

        fig.tight_layout(rect=[0.045, 0.095, 0.955, 0.875], pad=0.08, h_pad=0.24)
        top_box = axes[0].get_position()
        bottom_box = axes[-1].get_position()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, top_box.y1 - 0.0287), fontsize=8)
        fig.text(0.030, 0.51, r"$H$ (A/m)", ha="center", va="center", rotation=90, fontsize=8)
        fig.text(0.970, 0.51, r"$B$ (mT)", ha="center", va="center", rotation=90, color="#6F768A", fontsize=8)
        fig.text(0.5, 0.055, "Recurrent step", ha="center", va="center", fontsize=8)
        fig.text(bottom_box.x0, 0.055, f"row {row_idx}", ha="left", va="center", fontsize=8)

        out_p = out_dir / f"{stem}.pdf"
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    return out_p


def draw_fig8_random_interval(hc_model, data: PhysicalDataset, rows_50: np.ndarray, scales: list[float], out_dir: Path, backend: str) -> Path:
    test_ids = data.splits["test"]
    max_step = 9
    coords = random_positions(32016, max_step, RANDOM_GRID_SEED, len(rows_50))
    err, pred_h, true_h, b_phys, lens = _run_rollout(
        hc_model, data, test_ids[rows_50], coords, scales, is_nf=False, backend=backend
    )
    seed_mean = float(err.mean())
    pos = int(np.argmin(np.abs(err - seed_mean)))
    row_idx = int(rows_50[pos])
    row_err = float(err[pos])
    length = int(lens[pos])
    sample_index = np.asarray(coords[pos], dtype=np.int64)

    span, stride, min_points = 750, 25, 50
    best_win = None
    for w_start in range(max(int(sample_index[0]), WARMUP_ORIGINAL_STEPS + 1), int(sample_index[-1]) - span + 1, stride):
        w_end = w_start + span
        m = (sample_index >= w_start) & (sample_index <= w_end) & (sample_index >= WARMUP_ORIGINAL_STEPS)
        pts = int(np.count_nonzero(m))
        if pts < min_points:
            continue
        diff = pred_h[pos, :length][m].astype(np.float64) - true_h[pos, :length][m].astype(np.float64)
        tgt = true_h[pos, :length][m].astype(np.float64)
        denom = float(np.sqrt(np.mean(tgt**2)))
        if denom <= 0:
            continue
        loc_err = float(np.sqrt(np.mean(diff**2)) / denom)
        score = abs(loc_err - seed_mean)
        if best_win is None or score < best_win[0]:
            best_win = (score, w_start, w_end)
    _, w_start, w_end = best_win

    window_mask = (sample_index >= w_start) & (sample_index <= w_end)
    x = sample_index[window_mask]
    true_w = true_h[pos, :length][window_mask]
    pred_w = pred_h[pos, :length][window_mask]
    b_w = b_phys[pos, :length][window_mask]
    std_b, std_h = float(scales[3]), float(scales[4])
    z_low, z_high = _padded_limits([np.concatenate([true_w / std_h, pred_w / std_h, b_w / std_b])], pad_fraction=0.08, min_pad=0.05)

    gap_x = sample_index[1:]
    gaps = np.diff(sample_index)
    gap_mask = (gap_x >= w_start) & (gap_x <= w_end)

    stem = "random_interval_representative_zoom_points_1to9_window750_meanlike"
    size_key = "random_interval_representative_zoom_points_1to10_window750_meanlike"
    apply_paper_plot_style(font_size=8)
    fig, (ax_h, ax_gap) = plt.subplots(2, 1, figsize=figure_size(size_key), dpi=180, sharex=True, gridspec_kw={"height_ratios": [3.15, 0.85], "hspace": 0.13})
    ax_b = ax_h.twinx()

    ht_line = ax_h.plot(x, true_w, color="#111111", linewidth=line_width(size_key, 1.05), label=r"True $H$", zorder=3)[0]
    hp_line = ax_h.plot(x, pred_w, color="#D62728", linewidth=line_width(size_key, 0.95), label=r"Pred $H$", zorder=4)[0]
    b_line = ax_b.plot(x, 1000.0 * b_w, color="#9AA4B2", linewidth=line_width(size_key, 0.9), alpha=0.82, label=r"$B$ input", zorder=2)[0]
    sampled = ax_h.scatter(x, true_w, s=marker_area(size_key, 7.0), facecolors="white", edgecolors="#303030", linewidths=line_width(size_key, 0.6), label="Sampled points", zorder=5)

    ax_h.text(0.5, 0.03, f"row err = {100.0 * row_err:.2f}%", transform=ax_h.transAxes, ha="center", va="bottom", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax_h.set_ylim(z_low * std_h, z_high * std_h)
    ax_b.set_ylim(z_low * std_b * 1000.0, z_high * std_b * 1000.0)
    grid_w, spine_w, tick_w, tick_len = line_width(size_key, 0.7), line_width(size_key, 0.8), line_width(size_key, 0.8), marker_size(size_key, 3.5)
    ax_h.grid(True, color="#E0E0E0", linewidth=grid_w, zorder=0)
    ax_h.tick_params(axis="both", labelsize=8, pad=1, width=tick_w, length=tick_len)
    ax_b.tick_params(axis="y", colors="#6B7280", labelsize=8, pad=1, width=tick_w, length=tick_len)
    for sp in (*ax_h.spines.values(), *ax_b.spines.values()):
        sp.set_linewidth(spine_w)
    ax_h.set_axisbelow(True)

    fig.subplots_adjust(left=0.065, right=0.935, bottom=0.170, top=0.840, hspace=0.18)
    top_box = ax_h.get_position()
    fig.legend(handles=[ht_line, hp_line, b_line, sampled], loc="lower center", bbox_to_anchor=(0.5, top_box.y1 - 0.0287), ncol=4, frameon=False, fontsize=8)

    ax_gap.vlines(gap_x[gap_mask], 1, gaps[gap_mask], color="#808A96", linewidth=line_width(size_key, 0.7), zorder=2)
    ax_gap.scatter(gap_x[gap_mask], gaps[gap_mask], color="#4B5563", s=marker_area(size_key, 7.0), zorder=3)
    ax_gap.set_ylim(0.8, max_step + 0.8)
    ax_gap.set_yticks([1, 4, 9])
    ax_gap.grid(True, color="#E0E0E0", linewidth=grid_w, zorder=0)
    ax_gap.tick_params(axis="both", labelsize=8, pad=1, width=tick_w, length=tick_len)
    for sp in ax_gap.spines.values():
        sp.set_linewidth(spine_w)
    ax_gap.set_axisbelow(True)
    ax_gap.set_xlim(w_start, w_end)

    bottom_box = ax_gap.get_position()
    fig.text(0.030, 0.5 * (top_box.y0 + top_box.y1), r"$H$ (A/m)", ha="center", va="center", rotation=90, fontsize=8)
    fig.text(0.030, 0.5 * (bottom_box.y0 + bottom_box.y1), "Interval", ha="center", va="center", rotation=90, fontsize=8)
    fig.text(0.982, 0.5 * (top_box.y0 + top_box.y1), r"$B$ (mT)", ha="center", va="center", rotation=90, color="#6B7280", fontsize=8)
    fig.text((bottom_box.x0 + bottom_box.x1) / 2, 0.055, "Original sample index", ha="center", va="center", fontsize=8)
    fig.text(bottom_box.x0, 0.055, f"row {row_idx}", ha="left", va="center", fontsize=8)

    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_p


def draw_fig10_initial_sync(hc_model, nf_model, data: PhysicalDataset, rows_50: np.ndarray, scales: list[float], out_dir: Path, backend: str) -> Path:
    test_ids = data.splits["test"]
    coords = [np.arange(0, 32016, dtype=np.int64)] * len(rows_50)
    hc_err, hc_pred, true_h, _, _ = _run_rollout(hc_model, data, test_ids[rows_50], coords, scales, is_nf=False, backend=backend)
    nf_err, nf_pred, _, _, _ = _run_rollout(nf_model, data, test_ids[rows_50], coords, scales, is_nf=True, backend=backend)

    def _mae(p, t, s, e):
        return float(np.mean(np.abs(p[s:e] - t[s:e])))

    best_pos, best_score = 0, -1e18
    for pos in range(len(rows_50)):
        nf_init = _mae(nf_pred[pos], true_h[pos], 1, 1000)
        nf_later = _mae(nf_pred[pos], true_h[pos], 2500, 4500)
        score = (nf_init - nf_later) * np.log1p(nf_init) * min(nf_init / max(nf_later, 1e-9), 5.0)
        if score > best_score:
            best_pos, best_score = pos, score
    row_idx = int(rows_50[best_pos])

    stem = "no_h_initial_sync_comparison"
    apply_paper_plot_style(font_size=8, extra={"axes.linewidth": 0.8})
    start, end = 0, 2000
    x = np.arange(start, end)
    fig, axes = plt.subplots(2, 1, figsize=(figure_size(stem)[0], 2.22), dpi=180, sharex=True, gridspec_kw={"wspace": 0.12, "hspace": 0.24})
    warmup_w, true_w, pred_w = line_width(stem, 0.7), line_width(stem, 0.72), line_width(stem, 0.6)
    grid_w, spine_w, tick_w, tick_len = line_width(stem, 0.5), line_width(stem, 0.8), line_width(stem, 0.8), marker_size(stem, 3.5)

    for pred, rms, ax in ((hc_pred[best_pos], float(hc_err[best_pos]), axes[0]), (nf_pred[best_pos], float(nf_err[best_pos]), axes[1])):
        if ax is axes[0]:
            ax.axvspan(start, WARMUP_ORIGINAL_STEPS, color="#9CA3AF", alpha=0.12, linewidth=0, zorder=0)
            ax.axvline(WARMUP_ORIGINAL_STEPS, color="#6B7280", linewidth=warmup_w, linestyle="--", zorder=2)
        ax.plot(x, true_h[best_pos, start:end], color="#111111", linewidth=true_w, zorder=4)
        ax.plot(x, pred[start:end], color="#d62728", linewidth=pred_w, zorder=4)
        ax.set_axisbelow(False)
        ax.grid(True, color="#e5e5e5", linewidth=grid_w, zorder=1)
        ax.text(0.5, 0.02, f"row err = {100.0 * rms:.2f}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(spine_w)
        ax.spines["bottom"].set_linewidth(spine_w)
        ax.set_xlim(start, end + 40)
        ax.tick_params(axis="both", labelsize=8, pad=1, width=tick_w, length=tick_len)
        for tl in ax.get_xticklabels():
            if tl.get_text() == str(end):
                tl.set_ha("right")

    fig.subplots_adjust(left=0.160, right=0.985, top=0.85, bottom=0.16, hspace=0.38)
    top_box, bottom_box = axes[0].get_position(), axes[-1].get_position()
    axis_center_x = (bottom_box.x0 + bottom_box.x1) / 2
    handles = [
        Line2D([0], [0], color="#111111", linewidth=true_w, label=r"True $H$"),
        Line2D([0], [0], color="#d62728", linewidth=pred_w, label=r"Pred $H$"),
    ]
    fig.legend(handles=handles, loc="lower center", frameon=False, ncol=2, bbox_to_anchor=(axis_center_x, top_box.y1 - 0.025), fontsize=8, handlelength=2.0, handletextpad=0.35, labelspacing=0.18, columnspacing=0.7)
    fig.text(axis_center_x, 0.055, "Recurrent step", ha="center", va="center", fontsize=8)
    fig.text(bottom_box.x0, 0.055, f"row {row_idx}", ha="left", va="center", fontsize=8)
    fig.text(0.022, 0.505, r"$H$ (A/m)", ha="center", va="center", rotation=90, fontsize=8)
    fig.text(0.072, (top_box.y0 + top_box.y1) / 2, "RateGRU-HC", ha="center", va="center", rotation=90, fontsize=8)
    fig.text(0.072, (bottom_box.y0 + bottom_box.y1) / 2, "RateGRU-HC-NF", ha="center", va="center", rotation=90, fontsize=8)

    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "figures" / "output")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    data = PhysicalDataset.load(args.cache_dir, device=dev)
    rows_50 = np.flatnonzero(np.diff(data.offsets)[data.splits["test"]] == 32016)
    hc_model, hc_cfg, _ = load_released_checkpoint(material="N87", variant="hardcut", scheme="SS", seed=HC_SEED, device=dev)
    nf_model, _nf_cfg, _ = load_released_checkpoint(material="N87", variant="hc_nf", scheme="SS", seed=NF_SEED, device=dev)
    scales = hc_cfg["scales"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for p in (
        draw_fig7_uniform_16_32(hc_model, data, rows_50, scales, args.output_dir, args.backend),
        draw_fig8_random_interval(hc_model, data, rows_50, scales, args.output_dir, args.backend),
        draw_fig10_initial_sync(hc_model, nf_model, data, rows_50, scales, args.output_dir, args.backend),
    ):
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
