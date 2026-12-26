"""Generate Fig. 9 (update_coeff_downsampling_diagnostics.pdf) showing 5-seed update-coefficient trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.style import TEXTWIDTH_IN, paper_matplotlib_rc
from scripts.compute_update_diagnostics import compute_update_diagnostics

PANEL_ORDER = [
    ("RateGRU-HC", "RateGRU-HC", True),
    ("RateGRU-GE", "RateGRU-GE", False),
    ("RateGRU-EC", "RateGRU-EC", True),
    ("DtScaledGRU", "DtScaledGRU", True),
]
COLORS = {"mean": "#1f77b4", "median": "#FFD400", "median_trace": "#D9A400", "ratio": "#d62728"}
GEOMETRY_SCALE = 0.5


def draw_fig9(payload: dict, out_dir: Path) -> Path:
    factors = [float(f) for f in payload["factors"]]
    f_keys = [str(f) for f in payload["factors"]]
    by_model: dict[str, list[dict]] = {}
    for rec in payload["records"]:
        by_model.setdefault(rec["model"], []).append(rec)
    for recs in by_model.values():
        recs.sort(key=lambda r: int(r["seed"]))

    width_in = TEXTWIDTH_IN
    left_in, right_in, gap_in = 0.355, 0.045, 0.140
    box_in = (width_in - left_in - right_in - 3 * gap_in) / 4.0
    top_in, bottom_in = 0.160, 0.315
    height_in = top_in + box_in + bottom_in

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / "update_coeff_downsampling_diagnostics.pdf"

    with plt.rc_context(paper_matplotlib_rc(font_size=8)):
        fig = plt.figure(figsize=(width_in, height_in), dpi=350)
        axes = [
            fig.add_axes([(left_in + i * (box_in + gap_in)) / width_in, bottom_in / height_in, box_in / width_in, box_in / height_in])
            for i in range(4)
        ]

        for idx, (ax, (model_key, title, has_ratio)) in enumerate(zip(axes, PANEL_ORDER)):
            recs = by_model[model_key]
            seed_means = np.array([[r["stats"][fk][0] for fk in f_keys] for r in recs])
            seed_meds = np.array([[r["stats"][fk][1] for fk in f_keys] for r in recs])
            seed_rats = np.array([[r["stats"][fk][2] for fk in f_keys] for r in recs]) if has_ratio else None

            for s in range(len(recs)):
                ax.plot(factors, seed_means[s], color=COLORS["mean"], alpha=0.28, linewidth=0.80 * GEOMETRY_SCALE, zorder=2)
                ax.plot(factors, seed_meds[s], color=COLORS["median_trace"], alpha=0.38, linewidth=0.80 * GEOMETRY_SCALE, zorder=2)
                if has_ratio and seed_rats is not None:
                    ax.plot(factors, seed_rats[s], color=COLORS["ratio"], alpha=0.28, linestyle=":", linewidth=0.80 * GEOMETRY_SCALE, zorder=2)

            mean_line = ax.plot(
                factors, seed_means.mean(axis=0), color=COLORS["mean"], marker="^",
                linewidth=1.6 * GEOMETRY_SCALE, markersize=5.2 * GEOMETRY_SCALE,
                markeredgewidth=0.8 * GEOMETRY_SCALE, label="Mean", zorder=4,
            )[0]
            median_line = ax.plot(
                factors, seed_meds.mean(axis=0), color=COLORS["median"], marker="D", markeredgecolor="#C89D00",
                linewidth=1.5 * GEOMETRY_SCALE, markersize=4.8 * GEOMETRY_SCALE,
                markeredgewidth=0.6 * GEOMETRY_SCALE, label="Median", zorder=4,
            )[0]
            handles, labels = [mean_line, median_line], ["Mean", "Median"]

            if has_ratio and seed_rats is not None:
                ratio_line = ax.plot(
                    factors, seed_rats.mean(axis=0), color=COLORS["ratio"], marker="v", linestyle=":",
                    linewidth=1.45 * GEOMETRY_SCALE, markersize=5.0 * GEOMETRY_SCALE,
                    markeredgewidth=0.8 * GEOMETRY_SCALE, label="Ratio", zorder=4,
                )[0]
                handles.append(ratio_line)
                labels.append("Ratio")

            ax.set_xlim(0.0, 31.0)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
            ax.set_ylim(-0.02, 0.55)
            ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
            ax.grid(True, color="#d9d9d9", linewidth=0.38, zorder=0)
            ax.tick_params(axis="x", labelsize=8, width=0.8 * GEOMETRY_SCALE, length=3.5 * GEOMETRY_SCALE, pad=1.5)
            if idx == 0:
                ax.tick_params(axis="y", labelsize=8, labelleft=True, width=0.8 * GEOMETRY_SCALE, length=3.5 * GEOMETRY_SCALE, pad=1.5)
                ax.set_ylabel("Value", fontsize=8, labelpad=2.0)
            else:
                ax.tick_params(axis="y", labelsize=8, labelleft=False, left=False)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8 * GEOMETRY_SCALE)
            ax.set_title(title, fontsize=8, pad=2.5)
            ax.legend(handles, labels, loc="upper left", frameon=False, fontsize=8, handlelength=1.0, handletextpad=0.30, labelspacing=0.08, borderaxespad=0.18)

        x_center = (left_in + 2 * box_in + 1.5 * gap_in) / width_in
        fig.text(x_center, 0.015, "Downsampling factor", ha="center", va="bottom", fontsize=8)
        fig.savefig(out_pdf)
        plt.close(fig)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics-json",
        type=Path,
        default=REPO_ROOT / "results" / "update_coeff_50khz_per_seed.json",
        help="Per-seed diagnostics JSON (computed automatically if --cache-dir is supplied and file is absent)",
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional N87 physical cache to compute diagnostics on the fly")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "figures" / "output")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytorch", "cuda_fused"])
    args = parser.parse_args()

    if args.diagnostics_json.is_file():
        payload = json.loads(args.diagnostics_json.read_text(encoding="utf-8"))
    elif args.cache_dir is not None:
        payload = compute_update_diagnostics(args.cache_dir, device=args.device, backend=args.backend)
        args.diagnostics_json.parent.mkdir(parents=True, exist_ok=True)
        args.diagnostics_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        raise FileNotFoundError(
            f"Diagnostics JSON not found at {args.diagnostics_json}. "
            "Pass --cache-dir data/caches/N87 to compute it automatically."
        )

    out_pdf = draw_fig9(payload, args.output_dir)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
