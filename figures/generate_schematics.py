"""Generate the five data-independent schematic and theoretical figures (Figs. 2, 3, 4, 5, and 6)."""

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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

from figures.style import PAPER_FONT_FAMILY, apply_paper_plot_style, figure_size, line_width, marker_size


def draw_fig2_model_overview(out_dir: Path) -> Path:
    stem = "model_overview"
    w_in, h_in = figure_size(stem)
    dt_color, off_color, box_face, cell_face = "#1f77b4", "#8a8a8a", "#f2f2f2", "#fbfbfb"
    box_lw, arrow_lw, fs = 0.7, 0.7, 8.0
    dash = (0, (3.5, 2.2))

    x_l, x_r = 0.05, 3.44
    x_in, x_h, x_fb_h, x_fb_big = 1.025, 2.54, 2.98, 3.43
    cell_r, x_mid = 2.86, 1.44
    upd_l, upd_r = 0.665, 2.215
    y_fb_big, y_fb_h = 3.18, 3.06
    y_in_b, y_in_t = 2.74, 2.98
    y_cell_b, y_cell_t = 1.38, 2.62
    y_bus = 2.46
    y_blk_b, y_blk_t = 2.04, 2.36
    y_upd_b, y_upd_t = 1.50, 1.84
    y_head_b, y_head_t = 1.04, 1.26
    y_out_b, y_out_t = 0.68, 0.90
    y_var_b, y_var_t = 0.07, 0.59
    y_a_in, y_h_out = 1.72, 1.60

    apply_paper_plot_style(font_size=fs, extra={"mathtext.bf": f"{PAPER_FONT_FAMILY}:italic:bold"})
    fig = plt.figure(figsize=(w_in, h_in), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_in)
    ax.set_ylim(0, h_in)
    ax.set_aspect("equal")
    ax.axis("off")

    def _box(x0, y0, x1, y1, *, face=box_face, edge="black", lw=box_lw, ls="-", r=0.035, z=2):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z
            )
        )

    def _arrow(p0, p1, *, color="black", lw=arrow_lw, ls="-", head=5.5):
        ax.add_patch(
            FancyArrowPatch(
                p0, p1, arrowstyle="-|>", mutation_scale=head, color=color,
                linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=5
            )
        )

    def _line(xs, ys, *, color="black", lw=arrow_lw, ls="-", z=4):
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="butt", zorder=z)

    y_in_c = 0.5 * (y_in_b + y_in_t)
    _box(x_l, y_in_b, 2.00, y_in_t)
    ax.text(x_in, y_in_c, r"$\mathbf{x}_t=[\,B_t,\ (\mathrm{d}B/\mathrm{d}t)_t,\ H_t,\ T\,]^{\top}$", ha="center", va="center", fontsize=fs)
    _box(2.30, y_in_b, 2.78, y_in_t)
    ax.text(x_h, y_in_c, r"$\mathbf{h}_t$", ha="center", va="center", fontsize=fs)
    _box(x_l, y_cell_b, cell_r, y_cell_t, face=cell_face, r=0.05)
    ax.text(0.11, 2.55, "GRU cell", ha="left", va="center", fontsize=fs)
    _line([x_in, x_in], [y_in_b, y_bus])
    _line([x_h, x_h], [y_in_b, y_bus])
    _line([0.525, x_h], [y_bus, y_bus])

    for x0, x1, title, expr, edge in (
        (0.15, 0.90, "reset gate", r"$\mathbf{r}_t=\sigma(\cdot)$", "black"),
        (1.00, 1.88, "candidate", r"$\tilde{\mathbf{h}}_t=\tanh(\cdot)$", "black"),
        (1.98, 2.78, "gate / rate", r"$\mathbf{u}_t$  or  $\mathbf{s}_t$", dt_color),
    ):
        xc = 0.5 * (x0 + x1)
        _box(x0, y_blk_b, x1, y_blk_t, edge=edge)
        ax.text(xc, y_blk_t - 0.08, title, ha="center", va="center", fontsize=fs)
        ax.text(xc, y_blk_b + 0.08, expr, ha="center", va="center", fontsize=fs)
        _arrow((xc, y_bus), (xc, y_blk_t))

    _arrow((0.90, 0.5 * (y_blk_b + y_blk_t)), (1.00, 0.5 * (y_blk_b + y_blk_t)))
    _box(upd_l, y_upd_b, upd_r, y_upd_t, r=0.04)
    ax.text(0.5 * (upd_l + upd_r), 0.5 * (y_upd_b + y_upd_t), r"$\mathbf{h}_{t+\mathrm{d}t}=\mathbf{h}_t+\mathbf{\alpha}_t\odot(\tilde{\mathbf{h}}_t-\mathbf{h}_t)$", ha="center", va="center", fontsize=fs)
    _arrow((x_mid, y_blk_b), (x_mid, y_upd_t))
    _line([2.38, 2.38], [y_blk_b, y_a_in], color=dt_color)
    _arrow((2.38, y_a_in), (upd_r, y_a_in), color=dt_color)
    _arrow((x_mid, y_upd_B := y_upd_b), (x_mid, y_head_t))
    _box(0.94, y_head_b, 1.94, y_head_t)
    ax.text(x_mid, 0.5 * (y_head_b + y_head_t), "MLP head", ha="center", va="center", fontsize=fs)
    _arrow((x_mid, y_head_b), (x_mid, y_out_t))
    _box(1.065, y_out_b, 1.815, y_out_t)
    ax.text(x_mid, 0.5 * (y_out_b + y_out_t), r"$H_{t+\mathrm{d}t}$", ha="center", va="center", fontsize=fs)

    fb = {"color": dt_color, "ls": dash}
    y_out_c = 0.5 * (y_out_b + y_out_t)
    _line([upd_r, x_fb_h], [y_h_out, y_h_out], **fb)
    _line([x_fb_h, x_fb_h], [y_h_out, y_fb_h], **fb)
    _line([x_h, x_fb_h], [y_fb_h, y_fb_h], **fb)
    _arrow((x_h, y_fb_h), (x_h, y_in_t), color=dt_color)
    _line([1.815, x_fb_big], [y_out_c, y_out_c], **fb)
    _line([x_fb_big, x_fb_big], [y_out_c, y_fb_big], **fb)
    _line([x_in, x_fb_big], [y_fb_big, y_fb_big], **fb)
    _arrow((x_in, y_fb_big), (x_in, y_in_t), color=dt_color)
    ax.text(0.5 * (x_fb_h + x_fb_big), 2.30, "next time step", rotation=90, ha="center", va="center", fontsize=fs, color=dt_color)

    _box(x_l, y_var_b, x_r, y_var_t, face="white", ls=(0, (2.5, 1.8)), lw=0.6, r=0.04, z=1)
    ax.text(0.15, 0.50, r"update coefficient $\mathbf{\alpha}_t$   ($\mathbf{u}_t=\sigma(\cdot)$,  $\mathbf{s}_t=\mathrm{softplus}(\cdot)$)", ha="left", va="center", fontsize=fs)
    for i, (name, expr, color) in enumerate(
        (
            ("FixedGRU", r"$\mathbf{\alpha}_t=\mathbf{u}_t$", off_color),
            ("DtScaledGRU", r"$\mathbf{\alpha}_t=\mathrm{d}t\cdot\mathbf{u}_t$", "black"),
            ("RateGRU", r"$\mathbf{\alpha}_t=g(\mathrm{d}t\cdot\mathbf{s}_t)$  ($g\in\{\mathrm{HC},\,\mathrm{GE},\,\mathrm{EC}\}$)", dt_color),
        )
    ):
        y = 0.38 - 0.12 * i
        ax.text(0.15, y, name, ha="left", va="center", fontsize=fs, color=color)
        ax.text(1.16, y, expr, ha="left", va="center", fontsize=fs, color=color)

    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, dpi=600)
    plt.close(fig)
    return out_p


def draw_fig3_update_regimes(out_dir: Path) -> Path:
    stem = "update_regimes"
    w_in, h_in = figure_size(stem)
    half = w_in / 2.0
    pad_l, pad_b, slack_r = 0.280, 0.375, 0.050
    side = half - pad_l - slack_r
    c_mono, c_osc, c_div = "#2ca02c", "#ff7f0e", "#d62728"
    h0, ht, k_max = 0.2, 0.8, 6
    chrome_lw, curve_lw, fs = 0.6, 0.9, 8.0

    apply_paper_plot_style(font_size=fs)
    fig = plt.figure(figsize=(w_in, h_in), dpi=300)
    ax_a = fig.add_axes([pad_l / w_in, pad_b / h_in, side / w_in, side / h_in])
    ax_b = fig.add_axes([(half + pad_l) / w_in, pad_b / h_in, side / w_in, side / h_in])
    steps = np.arange(k_max + 1)

    ax_a.axhline(ht, color="black", linestyle=(0, (4, 3)), linewidth=chrome_lw, zorder=1)
    ax_a.text(-0.12, ht + 0.04, r"$\tilde{h}_t$", ha="left", va="bottom", fontsize=fs)
    for alpha, color, marker in ((0.5, c_mono, "o"), (1.5, c_osc, "s"), (2.1, c_div, "^")):
        traj = ht + (1.0 - alpha) ** steps * (h0 - ht)
        ax_a.plot(steps, traj, color=color, linewidth=curve_lw, marker=marker, markersize=2.6, markeredgewidth=0.0, label=f"{alpha}", zorder=3)
    ax_a.set_xlim(-0.25, k_max + 0.25)
    ax_a.set_ylim(-0.55, 2.62)
    ax_a.set_xticks([0, 2, 4, 6])
    ax_a.set_yticks([0, 1, 2])
    ax_a.set_xlabel(r"Update step $k$", fontsize=fs, labelpad=1.5)
    ax_a.set_ylabel(r"$h_k$", fontsize=fs, labelpad=1.5)
    leg = ax_a.legend(
        title=r"$\mathrm{d}t\cdot u_t$", loc="upper center", ncol=3, frameon=False, fontsize=fs,
        title_fontsize=fs, handlelength=1.0, handletextpad=0.3, columnspacing=0.55,
        borderpad=0.0, labelspacing=0.15, borderaxespad=0.08,
    )
    leg._legend_box.align = "center"

    z = np.linspace(0.0, 2.5, 400)
    ax_b.axvspan(0.0, 1.0, color=c_mono, alpha=0.16, linewidth=0, zorder=0)
    ax_b.axvspan(1.0, 2.0, color=c_osc, alpha=0.16, linewidth=0, zorder=0)
    ax_b.axvspan(2.0, 2.5, color=c_div, alpha=0.16, linewidth=0, zorder=0)
    ax_b.axhline(1.0, color="black", linestyle=(0, (4, 3)), linewidth=chrome_lw, zorder=1)
    ax_b.plot(z, np.abs(1.0 - z), color="black", linewidth=curve_lw, zorder=3)
    ax_b.set_xlim(0.0, 2.5)
    ax_b.set_ylim(0.0, 1.62)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_yticks([0, 1])
    for xr, yr, text, color in ((0.13, 0.40, "monotone", c_mono), (1.13, 0.80, "oscillatory", c_osc), (2.14, 0.52, "divergent", c_div)):
        ax_b.text(xr, yr, text, rotation=90, ha="left", va="center", fontsize=fs, color=color, zorder=4)
    ax_b.set_xlabel(r"$\mathrm{d}t\cdot u_t$", fontsize=fs, labelpad=1.5)
    ax_b.set_ylabel(r"$|1-\mathrm{d}t\cdot u_t|$", fontsize=fs, labelpad=1.5)

    for ax in (ax_a, ax_b):
        ax.tick_params(axis="both", which="major", labelsize=fs, width=chrome_lw, length=2.2, pad=1.5)
        for spine in ax.spines.values():
            spine.set_linewidth(chrome_lw)

    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, dpi=600)
    plt.close(fig)
    return out_p


def draw_fig4_limiter_comparison(out_dir: Path) -> Path:
    stem = "limiter_function_comparison"
    chrome_ref = "n87_sampling_downsampling_low2"
    z = np.linspace(0.0, 2.0, 600)
    hc_y = np.clip(z, 0.0, 1.0)
    ge_y = 1.0 - np.exp(-z)
    ec_y = np.where(z <= 0.8, z, 1.0 - 0.2 * np.exp(-(z - 0.8) / 0.2))

    apply_paper_plot_style()
    fig, ax = plt.subplots(figsize=figure_size(stem), dpi=300)
    hc_color, ge_color, ec_color = "#d62728", "#2ca02c", "#1f77b4"
    curve_width = line_width(stem, 1.15)
    chrome_width = line_width(chrome_ref, 0.8)
    chrome_length = marker_size(chrome_ref, 3.5)
    guide_width = line_width(chrome_ref, 1.0)

    ax.plot(z, hc_y, color=hc_color, linewidth=curve_width, linestyle="--", label="hardcut (HC)")
    ax.plot(z, ge_y, color=ge_color, linewidth=curve_width, linestyle=(0, (5, 1.6)), label="globalexp (GE)")
    ax.plot(z, ec_y, color=ec_color, linewidth=curve_width, label="expcap (EC)")
    ax.axvline(0.8, color=ec_color, linestyle=(0, (3, 2)), linewidth=guide_width, alpha=0.75)
    ax.axvline(1.0, color=hc_color, linestyle=(0, (3, 2)), linewidth=guide_width, alpha=0.75)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0.0, 0.8, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0", "0.8", "1.0", "1.5", "2.0"])
    ax.set_yticks([0.0, 0.5, 0.8, 1.0])
    ax.set_yticklabels(["0", "0.5", "0.8", "1.0"])
    ax.set_xlabel("Input", fontsize=8, labelpad=2.0)
    ax.set_ylabel("Output", fontsize=8)
    ax.tick_params(axis="both", which="major", labelsize=8, width=chrome_width, length=chrome_length)
    ax.grid(True, color="#d9d9d9", linewidth=chrome_width)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(chrome_width)

    fig.tight_layout(pad=0.30)
    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, dpi=600)
    plt.close(fig)
    return out_p


def draw_fig5_data_pipeline(out_dir: Path) -> Path:
    stem = "data_processing_pipeline"
    w_in, h_in = figure_size(stem)
    accent, title_color, detail_color, fs = "#1f77b4", "#111111", "#4a4a4a", 8.0
    x_spine, node_r = 0.145, 0.042
    x_l, x_r = 0.31, w_in - 0.06
    x_text = x_l + 0.105
    title_h, detail_h, pad_h, gap, min_h = 0.140, 0.125, 0.060, 0.070, 0.260
    y_top = h_in - 0.055

    data_style = ("#ffffff", title_color, "#ffffff")
    step_style = ("#eef2f6", accent, accent)
    stages = (
        (data_style, "MagNetX sequences", ("on a 16 MHz grid",)),
        (step_style, "Sequence-level split", ("80% train / 10% val / 10% test",)),
        (step_style, "Resampling", (r"(variable-step training set; stride $r$)",)),
        (step_style, "Forward differences", ()),
        (
            step_style,
            "Normalization",
            (
                "(statistics from training set only)",
                r"$B/\mathrm{R}(B)$, $H/\mathrm{R}(H)$, $T$ z-score",
                r"$\mathrm{d}t$, $\mathrm{d}B/\mathrm{d}t$: RMS-slope or Max-step",
            ),
        ),
        (data_style, "Model input", (r"$\mathbf{x}_t=[\,B_t,\ (\mathrm{d}B/\mathrm{d}t)_t,\ H_t,\ T\,]^{\top}$",)),
    )

    apply_paper_plot_style(font_size=fs, extra={"mathtext.bf": f"{PAPER_FONT_FAMILY}:italic:bold"})
    fig = plt.figure(figsize=(w_in, h_in), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_in)
    ax.set_ylim(0, h_in)
    ax.set_aspect("equal")
    ax.axis("off")

    boxes = []
    top = y_top
    for _, _, details in stages:
        height = max(min_h, 2 * pad_h + title_h + detail_h * len(details))
        boxes.append((top - height, top))
        top -= height + gap
    centres = [0.5 * (b + t) for b, t in boxes]
    ax.plot([x_spine, x_spine], [centres[0], centres[-1]], color=accent, linewidth=0.9, solid_capstyle="round", zorder=1)

    for (face, edge, node), title, details, (bottom, top), centre in zip(
        [s[0] for s in stages], [s[1] for s in stages], [s[2] for s in stages], boxes, centres
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x_l, bottom), x_r - x_l, top - bottom, boxstyle="round,pad=0,rounding_size=0.045",
                facecolor=face, edgecolor=edge, linewidth=0.6, zorder=2
            )
        )
        ax.add_patch(Circle((x_spine, centre), node_r, facecolor=node, edgecolor=accent, linewidth=0.9, zorder=4))
        y_title = top - pad_h - 0.5 * title_h
        ax.text(x_text, y_title, title, ha="left", va="center", fontsize=fs, color=title_color, fontweight="bold")
        for line_idx, detail in enumerate(details):
            y = y_title - 0.5 * title_h - detail_h * (line_idx + 0.5)
            ax.text(x_text, y, detail, ha="left", va="center", fontsize=fs, color=detail_color)

    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, dpi=600)
    plt.close(fig)
    return out_p


def draw_fig6_three_stage_training(out_dir: Path) -> Path:
    stem = "three_stage_training"
    w_in, h_in = figure_size(stem)
    l12, l3, lw_min, lw_max = 100.0, 1000.0, 10.0, 100.0
    e1, e2, e3 = 50, 50, 150
    total = e1 + e2 + e3
    tf_face, tf_rand_face, tf_edge = "#cfe0f2", "#e3eef8", "#1f77b4"
    seg_face, seg_edge, guide = "#f1f1f1", "#3f3f3f", "#8c8c8c"
    fs, y_bottom, y_top = 8.0, 1.0, 3100.0

    apply_paper_plot_style(font_size=fs, extra={"mathtext.bf": f"{PAPER_FONT_FAMILY}:italic:bold"})
    fig = plt.figure(figsize=(w_in, h_in), dpi=300)
    ax = fig.add_axes([0.44 / w_in, 0.33 / h_in, (w_in - 0.44 - 0.10) / w_in, (h_in - 0.33 - 0.22) / h_in])
    ax.set_xlim(0, total)
    ax.set_yscale("log")
    ax.set_ylim(y_bottom, y_top)
    ax.set_xticks([0, e1, e1 + e2, 150, 200, total])
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Position in training segment")
    ax.tick_params(direction="in", length=2.2, width=0.6, pad=2, zorder=10)
    ax.xaxis.set_zorder(10)
    ax.yaxis.set_zorder(10)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_zorder(10)

    ax.add_patch(
        Polygon(
            [(0, y_bottom), (0, l12), (e1 + e2, l12), (e1 + e2, l3), (total, l3), (total, y_bottom)],
            closed=True, facecolor=seg_face, edgecolor="none", zorder=1
        )
    )
    ax.plot([0, e1 + e2, e1 + e2, total], [l12, l12, l3, l3], color=seg_edge, linewidth=0.7, zorder=2.5, solid_joinstyle="miter")

    e12 = np.linspace(0, e1 + e2, 300)
    b12 = np.where(e12 <= e1, l12, lw_min + (l12 - lw_min) * (1.0 - (e12 - e1) / e2))
    v12 = [(0, y_bottom)] + list(zip(e12, b12)) + [(e1 + e2, y_bottom)]
    ax.add_patch(Polygon(v12, closed=True, facecolor=tf_face, edgecolor="none", zorder=1.5))
    ax.plot(e12, b12, color=tf_edge, linewidth=1.0, zorder=5, solid_capstyle="butt")

    ax.add_patch(Rectangle((e1 + e2, y_bottom), e3, lw_min - y_bottom, facecolor=tf_face, edgecolor="none", zorder=1.5))
    ax.add_patch(Rectangle((e1 + e2, lw_min), e3, lw_max - lw_min, facecolor=tf_rand_face, edgecolor="none", linewidth=0.0, zorder=1.5))
    ax.plot([e1 + e2, total], [lw_min, lw_min], color=tf_edge, linewidth=0.9, zorder=5)
    ax.plot([e1 + e2, total], [lw_max, lw_max], color=tf_edge, linewidth=0.8, linestyle=(0, (3.0, 2.0)), zorder=5)

    for bx in (e1, e1 + e2):
        ax.axvline(bx, color=guide, linewidth=0.6, linestyle=(0, (2.4, 1.8)), zorder=4)

    transform = ax.get_xaxis_transform()
    for centre, label in ((0.5 * e1, "Stage 1"), (e1 + 0.5 * e2, "Stage 2"), (e1 + e2 + 0.5 * e3, "Stage 3")):
        ax.text(centre, 1.035, label, transform=transform, ha="center", va="bottom", fontsize=fs)

    ax.text(0.5 * total, 3.0, r"teacher-forced input $H^{\mathrm{true}}$", ha="center", va="center", fontsize=fs, color="#0f4c81", zorder=6, bbox={"facecolor": tf_face, "edgecolor": "none", "pad": 1.0})
    ax.text(e1 + e2 + 0.52 * e3, 300.0, r"autoregressive input $H$", ha="center", va="center", fontsize=fs, zorder=6)
    ax.text(e1 + e2 + 0.52 * e3, 31.0, r"random $L_{\mathrm{w}}\in[10,100]$", ha="center", va="center", fontsize=fs, color="#0f4c81", zorder=6)
    ax.text(0.5 * (e1 + e2), 450.0, "lr12 = 0.001", ha="center", va="center", fontsize=fs, zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    ax.text(e1 + e2 + 0.5 * e3, np.sqrt(l3 * y_top), "13-grid lr3, decayed on plateau", ha="center", va="center", fontsize=fs, zorder=6)
    ax.annotate(
        r"$L_{\mathrm{TF}}(e)$",
        xy=(e1 + 0.5 * e2, 0.5 * (l12 + lw_min)),
        xytext=(e1 + 0.5 * e2, 17.0),
        fontsize=fs, color="#0f4c81", ha="center", va="center",
        arrowprops={"arrowstyle": "-|>", "mutation_scale": 5.0, "color": tf_edge, "linewidth": 0.6, "shrinkA": 1.0, "shrinkB": 1.0},
        zorder=7,
    )
    ax.text(3.0, l12 * 1.13, r"$L_{12}=100$", ha="left", va="bottom", fontsize=fs, zorder=6)
    ax.text(total - 3.0, l3 / 1.22, r"$L_{3}=1000$", ha="right", va="top", fontsize=fs, zorder=6)

    out_p = out_dir / f"{stem}.pdf"
    fig.savefig(out_p, dpi=600)
    plt.close(fig)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "figures" / "output")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        draw_fig2_model_overview,
        draw_fig3_update_regimes,
        draw_fig4_limiter_comparison,
        draw_fig5_data_pipeline,
        draw_fig6_three_stage_training,
    ):
        p = fn(args.output_dir)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
