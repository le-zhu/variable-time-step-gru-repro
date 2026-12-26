"""Generate Fig. 1 (transient_prediction_task.pdf) from the N87 physical cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from figures.style import apply_paper_plot_style, figure_size, line_width, marker_size
from rategru.cache import PhysicalDataset

STEM = "transient_prediction_task"


def _padded_limits(values, pad_low: float = 0.12, pad_high: float = 0.12):
    low, high = float(np.min(values)), float(np.max(values))
    span = max(high - low, 1e-6)
    return low - span * pad_low, high + span * pad_high


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Path to physical N87 cache directory")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "figures" / "output")
    parser.add_argument("--test-row-index", type=int, default=656, help="Index within N87 held-out test split")
    parser.add_argument("--window-end", type=int, default=800)
    parser.add_argument("--warmup-steps", type=int, default=100)
    args = parser.parse_args()

    data = PhysicalDataset.load(args.cache_dir, device="cpu")
    parent_id = int(data.splits["test"][args.test_row_index])
    start_off = int(data.offsets[parent_id])
    end_off = int(data.offsets[parent_id + 1])
    if args.window_end > end_off - start_off:
        raise ValueError("Requested window exceeds sequence length")

    seg = data.raw[start_off : start_off + args.window_end].numpy()
    b_mt = seg[:, 0].astype(np.float64) * 1000.0
    h_am = seg[:, 1].astype(np.float64)

    w_in, h_in = figure_size(STEM)
    pad_l, pad_r, pad_b, pad_t, gap = 0.387, 0.035, 0.315, 0.185, 0.075
    panel_w = w_in - pad_l - pad_r
    panel_h = (h_in - pad_b - pad_t - gap) / 2.0
    ylabel_x = 0.068
    fs = 8.0
    lw_curve = line_width(STEM, 0.9)
    lw_boundary = line_width(STEM, 0.7)
    lw_grid = line_width(STEM, 0.7)
    lw_chrome = line_width(STEM, 0.8)
    tick_len = marker_size(STEM, 3.5)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    apply_paper_plot_style(font_size=fs)

    steps = np.arange(len(b_mt))
    us_per_step = 1.0e6 / 16.0e6
    t_us = steps * us_per_step
    t_split = args.warmup_steps * us_per_step
    warmup_mask = steps <= args.warmup_steps
    predict_mask = steps >= args.warmup_steps

    fig = plt.figure(figsize=(w_in, h_in), dpi=300)
    ax_b = fig.add_axes([pad_l / w_in, (pad_b + panel_h + gap) / h_in, panel_w / w_in, panel_h / h_in])
    ax_h = fig.add_axes([pad_l / w_in, pad_b / h_in, panel_w / w_in, panel_h / h_in])

    for ax in (ax_b, ax_h):
        ax.set_xlim(float(t_us[0]), float(t_us[-1]))
        ax.grid(True, color="#E0E0E0", linewidth=lw_grid, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis="both", labelsize=fs, pad=1, width=lw_chrome, length=tick_len)
        for spine in ax.spines.values():
            spine.set_linewidth(lw_chrome)

    ax_h.axvline(t_split, color="#9CA3AF", linewidth=lw_boundary, linestyle="--", zorder=2)
    ax_h.axvspan(float(t_us[0]), t_split, color="#9CA3AF", alpha=0.16, linewidth=0, zorder=0)

    b_line = ax_b.plot(t_us, b_mt, color="#111111", linewidth=lw_curve, zorder=3, label="Known $B$")[0]
    ax_b.set_ylim(*_padded_limits(b_mt))
    ax_b.set_xticklabels([])

    h_true_line = ax_h.plot(t_us[warmup_mask], h_am[warmup_mask], color="#d62728", linewidth=lw_curve, zorder=4, label="True $H$")[0]
    h_unk_line = ax_h.plot(
        t_us[predict_mask], h_am[predict_mask], color="#d62728", linewidth=lw_curve,
        linestyle=(0, (3, 2)), zorder=3, label="$H$ to predict"
    )[0]
    ax_h.set_ylim(*_padded_limits(h_am))

    fig.legend(
        handles=[b_line, h_true_line, h_unk_line],
        loc="lower center",
        bbox_to_anchor=(pad_l / w_in + 0.5 * panel_w / w_in, 1.0 - pad_t / h_in),
        ncol=3, frameon=False, fontsize=fs, handlelength=1.6, handletextpad=0.35,
        labelspacing=0.15, columnspacing=1.0, borderpad=0.0,
    )
    fig.text(ylabel_x / w_in, (pad_b + panel_h + gap + 0.5 * panel_h) / h_in, "$B$ (mT)", ha="center", va="center", rotation=90, fontsize=fs)
    fig.text(ylabel_x / w_in, (pad_b + 0.5 * panel_h) / h_in, "$H$ (A/m)", ha="center", va="center", rotation=90, fontsize=fs)
    fig.text((pad_l + 0.5 * panel_w) / w_in, 0.30 * pad_b / h_in, r"Time ($\mu$s)", ha="center", va="center", fontsize=fs)

    out_p = args.output_dir / f"{STEM}.pdf"
    fig.savefig(out_p, dpi=600)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
