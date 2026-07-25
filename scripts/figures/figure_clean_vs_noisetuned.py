#!/usr/bin/env python3
"""
Draw the section 5.5 clean-only vs. noise-tuned comparison figure.

The plot style mirrors the existing statistical figure references in this repo:
- white bars with colored hatches and black outlines
- boxed axes with top/right ticks
- dashed gray y-grid
- compact single-column sizing suitable for ACM-style layout
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


FONT_FAMILY = ["DejaVu Sans"]
FONT_SIZE_GENERAL = 7
FONT_SIZE_LABEL = 8
FONT_SIZE_TICK = 7
FONT_SIZE_LEGEND = 7
FONT_SIZE_PANEL = 7.5

AXES_LINEWIDTH = 1.4
BAR_WIDTH = 0.24
BAR_EDGE_WIDTH = 1.1
BAR_FACECOLOR = "white"
BAR_EDGECOLOR = "black"
HATCH_LINEWIDTH = 0.8
GRID_MAJOR_STYLE = "--"
GRID_MAJOR_COLOR = "grey"
GRID_MAJOR_ALPHA = 0.65
TICK_DIRECTION = "in"
TICK_LENGTH_MAJOR = 3.5
TICK_ON_TOP = True
TICK_ON_RIGHT = True

FIG_SIZE = (3.35, 1.72)
OUTPUT_BASENAME = "fig_clean_vs_noisetuned"

SERIES_STYLES = {
    "clean": {"label": "Clean-only FT", "hatch": "///", "hatch_color": "#103674"},
    "noise_tuned": {
        "label": "Noise-tuned FT",
        "hatch": "\\\\\\",
        "hatch_color": "#C00000",
    },
}

MODEL_ORDER = ["qwen0p6b", "llama3p2_1b", "qwen3_1p7b"]
MODEL_LABELS = {
    "qwen0p6b": "Q0.6B",
    "llama3p2_1b": "L1B",
    "qwen3_1p7b": "Q1.7B",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the clean-only vs. noise-tuned section 5.5 figure."
    )
    parser.add_argument(
        "--main-table",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "clean_vs_noisetuned"
        / "paper_clean_vs_noise_resistance_main_table.csv",
        help="CSV with the per-model clean-vs-noise-tuned summary.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "paper" / "figures",
        help="Directory for the rendered PDF and PNG outputs.",
    )
    return parser


def configure_matplotlib() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": FONT_SIZE_GENERAL,
            "axes.labelsize": FONT_SIZE_LABEL,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "legend.fontsize": FONT_SIZE_LEGEND,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
            "hatch.linewidth": HATCH_LINEWIDTH,
            "axes.linewidth": AXES_LINEWIDTH,
        }
    )


def load_main_table(csv_path: Path) -> list[dict[str, object]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    ordered_rows: list[dict[str, object]] = []
    index_by_model = {row["model_id"]: row for row in rows}

    for model_id in MODEL_ORDER:
        row = index_by_model.get(model_id)
        if row is None:
            raise ValueError(f"Missing model row for {model_id} in {csv_path}")

        ordered_rows.append(
            {
                "model_id": model_id,
                "display_name": row["display_name"],
                "clean_ppl": float(row["clean_ppl"]),
                "noise_ppl": float(row["noise_resistant_ppl"]),
                "write_clean": float(row["write_mean_accepted_clean"]),
                "write_noise": float(row["write_mean_accepted_noise_resistant"]),
                "adc_clean": float(row["adc_mean_accepted_clean"]),
                "adc_noise": float(row["adc_mean_accepted_noise_resistant"]),
            }
        )

    return ordered_rows


def draw_series(
    ax: plt.Axes,
    positions: np.ndarray,
    values: np.ndarray,
    *,
    width: float,
    style_key: str,
    label: str | None = None,
) -> None:
    style = SERIES_STYLES[style_key]

    ax.bar(
        positions,
        values,
        width,
        facecolor=BAR_FACECOLOR,
        edgecolor="none",
        linewidth=0,
        zorder=1,
    )
    ax.bar(
        positions,
        values,
        width,
        facecolor="none",
        edgecolor=style["hatch_color"],
        linewidth=0,
        hatch=style["hatch"],
        zorder=2,
        label=label,
    )
    ax.bar(
        positions,
        values,
        width,
        facecolor="none",
        edgecolor=BAR_EDGECOLOR,
        linewidth=BAR_EDGE_WIDTH,
        hatch=None,
        zorder=3,
    )


def style_axis(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)

    ax.tick_params(
        axis="x",
        which="major",
        direction=TICK_DIRECTION,
        length=TICK_LENGTH_MAJOR,
        top=TICK_ON_TOP,
        bottom=False,
        labeltop=False,
        labelbottom=True,
    )
    ax.tick_params(
        axis="y",
        which="major",
        direction=TICK_DIRECTION,
        length=TICK_LENGTH_MAJOR,
        right=TICK_ON_RIGHT,
        left=True,
        labelright=False,
        labelleft=True,
    )
    ax.minorticks_off()
    ax.grid(False, axis="both", which="both")
    ax.set_axisbelow(True)
    ax.grid(
        True,
        axis="y",
        which="major",
        linestyle=GRID_MAJOR_STYLE,
        color=GRID_MAJOR_COLOR,
        alpha=GRID_MAJOR_ALPHA,
        zorder=0,
    )
    ax.margins(x=0.04)


def add_panel_title(ax: plt.Axes, title: str) -> None:
    ax.text(
        0.5,
        -0.28,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
        clip_on=False,
    )


def plot_normalized_ppl(
    ax: plt.Axes, rows: list[dict[str, object]], x_centers: np.ndarray
) -> None:
    clean = np.ones(len(rows), dtype=float)
    noise = np.array(
        [float(row["noise_ppl"]) / float(row["clean_ppl"]) for row in rows], dtype=float
    )

    clean_x = x_centers - BAR_WIDTH / 2
    noise_x = x_centers + BAR_WIDTH / 2

    draw_series(ax, clean_x, clean, width=BAR_WIDTH, style_key="clean")
    draw_series(ax, noise_x, noise, width=BAR_WIDTH, style_key="noise_tuned")

    ax.set_yscale("log", base=np.e)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, zorder=4)
    delta_ticks = np.array([-1.0, 0.0, 1.0, 2.0], dtype=float)
    ax.set_ylim(np.exp(-1.05), np.exp(2.20))
    ax.set_yticks(np.exp(delta_ticks))
    ax.set_yticklabels(["-1", "0", "1", "2"])
    ax.set_ylabel("dLoss")
    add_panel_title(ax, "(a) Norm. PPL on exp axis")


def plot_mean_panel(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    x_centers: np.ndarray,
    *,
    clean_key: str,
    noise_key: str,
    title: str,
) -> None:
    clean = np.array([float(row[clean_key]) for row in rows])
    noise = np.array([float(row[noise_key]) for row in rows])

    clean_x = x_centers - BAR_WIDTH / 2
    noise_x = x_centers + BAR_WIDTH / 2

    draw_series(ax, clean_x, clean, width=BAR_WIDTH, style_key="clean")
    draw_series(ax, noise_x, noise, width=BAR_WIDTH, style_key="noise_tuned")

    ax.set_ylim(0.0, 5.05)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Mean acc.")
    add_panel_title(ax, title)


def build_legend_handles() -> list[mpatches.Patch]:
    handles: list[mpatches.Patch] = []
    for style_key in ("clean", "noise_tuned"):
        style = SERIES_STYLES[style_key]
        handles.append(
            mpatches.Patch(
                facecolor=BAR_FACECOLOR,
                edgecolor=style["hatch_color"],
                hatch=style["hatch"],
                label=style["label"],
                linewidth=BAR_EDGE_WIDTH,
            )
        )
    return handles


def create_figure(rows: list[dict[str, object]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    x_centers = np.arange(len(rows), dtype=float) * 0.88

    fig, axes = plt.subplots(
        1,
        2,
        figsize=FIG_SIZE,
        sharex=False,
    )

    plot_normalized_ppl(axes[0], rows, x_centers)
    plot_mean_panel(
        axes[1],
        rows,
        x_centers,
        clean_key="adc_clean",
        noise_key="adc_noise",
        title="(b) 10% noise + ADC limit",
    )

    for ax in axes:
        style_axis(ax)
        ax.set_xticks(x_centers)
        ax.set_xticklabels([MODEL_LABELS[row["model_id"]] for row in rows], ha="center")

    fig.legend(
        handles=build_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
        handlelength=1.5,
    )

    fig.tight_layout(rect=[0.0, 0.10, 1.0, 0.90], w_pad=0.45)

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    rows = load_main_table(args.main_table)
    pdf_path, png_path = create_figure(rows, args.output_dir)
    print(f"Saved figure to {pdf_path}")
    print(f"Saved figure to {png_path}")


if __name__ == "__main__":
    main()
