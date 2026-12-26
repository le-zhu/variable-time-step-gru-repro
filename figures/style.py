"""Shared IEEE TPEL 8-pt typography and native print dimensions for manuscript figures."""

from __future__ import annotations

from typing import Any

TEX_PT_PER_IN = 72.27
PDF_PT_PER_IN = 72.0

TEXTWIDTH_IN = 516.0 / TEX_PT_PER_IN
COLUMNWIDTH_IN = 252.0 / TEX_PT_PER_IN
PAPER_FONT_FAMILY = "Times New Roman"

PAPER_FIGURE_SIZES_IN = {
    "transient_prediction_task": (COLUMNWIDTH_IN, 2.000),
    "model_overview": (COLUMNWIDTH_IN, 3.220),
    "update_regimes": (COLUMNWIDTH_IN, 1.803),
    "limiter_function_comparison": (COLUMNWIDTH_IN, 0.55 * COLUMNWIDTH_IN),
    "data_processing_pipeline": (2.550, 3.105),
    "three_stage_training": (COLUMNWIDTH_IN, 2.320),
    "uniform_waveforms_16_32": (COLUMNWIDTH_IN, 2.250),
    "random_interval_representative_zoom_points_1to10_window750_meanlike": (TEXTWIDTH_IN, 1.869),
    "update_coeff_downsampling_diagnostics": (TEXTWIDTH_IN, 2.055),
    "no_h_initial_sync_comparison": (COLUMNWIDTH_IN, 1.950),
    "n87_sampling_downsampling_low2": (COLUMNWIDTH_IN, 2.548),
}

ORIGINAL_FIGURE_WIDTHS_IN = {
    "transient_prediction_task": COLUMNWIDTH_IN,
    "model_overview": COLUMNWIDTH_IN,
    "update_regimes": COLUMNWIDTH_IN,
    "limiter_function_comparison": 3.45,
    "data_processing_pipeline": 2.550,
    "three_stage_training": COLUMNWIDTH_IN,
    "uniform_waveforms_16_32": 12.0,
    "random_interval_representative_zoom_points_1to10_window750_meanlike": 12.8,
    "update_coeff_downsampling_diagnostics": TEXTWIDTH_IN,
    "no_h_initial_sync_comparison": 7.2,
    "n87_sampling_downsampling_low2": 7.2,
}


def figure_size(stem: str) -> tuple[float, float]:
    return PAPER_FIGURE_SIZES_IN[stem]


def figure_scale(stem: str) -> float:
    width, _ = figure_size(stem)
    return width / ORIGINAL_FIGURE_WIDTHS_IN[stem]


def line_width(stem: str, value: float) -> float:
    return value * figure_scale(stem)


def marker_size(stem: str, value: float) -> float:
    return value * figure_scale(stem)


def marker_area(stem: str, value: float) -> float:
    scale = figure_scale(stem)
    return value * scale * scale


def paper_matplotlib_rc(font_size: float = 8.0, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    rc: dict[str, Any] = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "serif",
        "font.serif": [PAPER_FONT_FAMILY],
        "font.size": font_size,
        "mathtext.fontset": "custom",
        "mathtext.rm": PAPER_FONT_FAMILY,
        "mathtext.it": f"{PAPER_FONT_FAMILY}:italic",
        "mathtext.bf": f"{PAPER_FONT_FAMILY}:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }
    if extra:
        rc.update(extra)
    return rc


def apply_paper_plot_style(font_size: float = 8.0, extra: dict[str, Any] | None = None) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(paper_matplotlib_rc(font_size=font_size, extra=extra))
