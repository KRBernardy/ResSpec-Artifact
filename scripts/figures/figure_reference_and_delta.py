#!/usr/bin/env python3
"""
Draw a combined full-width evaluation figure with four horizontal panels.

Panels (a) and (b) reproduce the delta-readout on/off ablation.
Panels (c) and (d) reproduce the clean-only vs. noise-tuned checkpoint
comparison with slightly narrower widths.

The visual treatment follows the repo's existing statistic-reference style:
- white bars with colored hatches and black outlines
- boxed axes with top/right ticks
- dashed gray y-grid
- ACM-friendly full-width layout
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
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
FONT_SIZE_LEGEND = 6.2
FONT_SIZE_PANEL = 7.2
FONT_SIZE_MODEL = 7.0

AXES_LINEWIDTH = 1.4
BAR_EDGE_WIDTH = 1.05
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

FIG_SIZE = (7.15, 2.34)
OUTPUT_BASENAME = "fig_reference_and_delta"
PANEL_B_SHIFT = 0.010
PANEL_C_SHIFT = 0.006

REFERENCE_BAR_WIDTH = 0.24
DELTA_BAR_WIDTH = 0.27
FIXED_K = 5
BIT_ORDER = [4, 5, 6]
GROUP_SPACING = 0.98
MODEL_GAP = 0.62

MODEL_ORDER = ["qwen0p6b", "llama3p2_1b", "qwen3_1p7b"]
MODEL_LABELS = {
    "qwen0p6b": "Q0.6B",
    "llama3p2_1b": "L1B",
    "qwen3_1p7b": "Q1.7B",
}

REFERENCE_STYLES = {
    "clean": {"label": "Clean-only FT", "hatch": "///", "hatch_color": "#103674"},
    "noise_tuned": {
        "label": "Noise-tuned FT",
        "hatch": "\\\\\\",
        "hatch_color": "#C00000",
    },
}

DELTA_STYLES = {
    "off": {"label": "Delta off", "hatch": "xx", "hatch_color": "#FFC000"},
    "on": {"label": "Delta on", "hatch": "|||", "hatch_color": "#00B050"},
}

DELTA_PATTERN = re.compile(r"^k_sweep_(?P<model>.+?)_delta_draftadc(?P<bits>\d+)_")
NO_DELTA_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_(?:best_adc|nodelta_draftadc)(?P<bits>\d+)_"
)


@dataclass(frozen=True)
class ReferenceRow:
    model_id: str
    clean_ppl: float
    noise_ppl: float
    adc_clean: float
    adc_noise: float


@dataclass(frozen=True)
class DeltaPoint:
    model_id: str
    draft_adc_bits: int
    accepted_tokens_at_k5: float
    best_throughput_tokens_per_s: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the combined clean/noise and delta on/off evaluation figure."
    )
    parser.add_argument(
        "--main-table",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "clean_vs_noisetuned"
        / "paper_clean_vs_noise_resistance_main_table.csv",
        help="CSV with the clean-vs-noise-tuned summary.",
    )
    parser.add_argument(
        "--delta-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "delta_vs_no-delta"
        / "delta_verify10",
        help="Directory containing delta-enabled K-sweep JSON files.",
    )
    parser.add_argument(
        "--no-delta-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "delta_vs_no-delta"
        / "no_delta_verify10",
        help="Directory containing no-delta K-sweep JSON files.",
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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": HATCH_LINEWIDTH,
            "axes.linewidth": AXES_LINEWIDTH,
        }
    )


def load_reference_rows(csv_path: Path) -> list[ReferenceRow]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    index_by_model = {row["model_id"]: row for row in rows}
    ordered_rows: list[ReferenceRow] = []

    for model_id in MODEL_ORDER:
        row = index_by_model.get(model_id)
        if row is None:
            raise ValueError(f"Missing model row for {model_id} in {csv_path}")
        ordered_rows.append(
            ReferenceRow(
                model_id=model_id,
                clean_ppl=float(row["clean_ppl"]),
                noise_ppl=float(row["noise_resistant_ppl"]),
                adc_clean=float(row["adc_mean_accepted_clean"]),
                adc_noise=float(row["adc_mean_accepted_noise_resistant"]),
            )
        )

    return ordered_rows


def parse_delta_filename(path: Path, *, delta_enabled: bool) -> tuple[str, int]:
    pattern = DELTA_PATTERN if delta_enabled else NO_DELTA_PATTERN
    match = pattern.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognized file name format: {path.name}")
    return match.group("model"), int(match.group("bits"))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_delta_points(data_dir: Path, *, delta_enabled: bool) -> dict[tuple[str, int], DeltaPoint]:
    points_by_key: dict[tuple[str, int], DeltaPoint] = {}

    for path in sorted(data_dir.glob("k_sweep_*.json")):
        model_id, draft_adc_bits = parse_delta_filename(path, delta_enabled=delta_enabled)
        if model_id not in MODEL_ORDER or draft_adc_bits not in BIT_ORDER:
            continue

        payload = load_json(path)
        points = payload.get("points", [])
        best_by_prompt = payload.get("best_by_prompt_length", [])
        if not points or not best_by_prompt:
            raise ValueError(f"Missing sweep content in {path}")

        points_by_k = {int(point["k"]): point for point in points}
        if FIXED_K not in points_by_k:
            raise ValueError(f"Missing K={FIXED_K} point in {path}")

        fixed_k_point = points_by_k[FIXED_K]
        best_throughput = best_by_prompt[0]["best_throughput"]

        points_by_key[(model_id, draft_adc_bits)] = DeltaPoint(
            model_id=model_id,
            draft_adc_bits=draft_adc_bits,
            accepted_tokens_at_k5=float(fixed_k_point["expected_accepted_tokens"]),
            best_throughput_tokens_per_s=float(
                best_throughput["speculative"]["throughput_tokens_per_s"]
            ),
        )

    expected_keys = {(model_id, bits) for model_id in MODEL_ORDER for bits in BIT_ORDER}
    missing = sorted(expected_keys - points_by_key.keys())
    if missing:
        missing_str = ", ".join(f"{model}/{bits}" for model, bits in missing)
        raise ValueError(f"Missing operating points in {data_dir}: {missing_str}")

    return points_by_key


def draw_series(
    ax: plt.Axes,
    positions: np.ndarray,
    values: np.ndarray,
    *,
    width: float,
    hatch: str,
    hatch_color: str,
    label: str | None = None,
) -> None:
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
        edgecolor=hatch_color,
        linewidth=0,
        hatch=hatch,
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
        pad=2,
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
    ax.margins(x=0.02)


def add_panel_title(ax: plt.Axes, title: str, *, y: float = -0.34) -> None:
    ax.text(
        0.5,
        y,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
        clip_on=False,
    )


def build_full_legend() -> list[mpatches.Patch]:
    return [
        mpatches.Patch(
            facecolor=BAR_FACECOLOR,
            edgecolor=DELTA_STYLES["off"]["hatch_color"],
            hatch=DELTA_STYLES["off"]["hatch"],
            label=DELTA_STYLES["off"]["label"],
            linewidth=BAR_EDGE_WIDTH,
        ),
        mpatches.Patch(
            facecolor=BAR_FACECOLOR,
            edgecolor=DELTA_STYLES["on"]["hatch_color"],
            hatch=DELTA_STYLES["on"]["hatch"],
            label=DELTA_STYLES["on"]["label"],
            linewidth=BAR_EDGE_WIDTH,
        ),
        mpatches.Patch(
            facecolor=BAR_FACECOLOR,
            edgecolor=REFERENCE_STYLES["clean"]["hatch_color"],
            hatch=REFERENCE_STYLES["clean"]["hatch"],
            label=REFERENCE_STYLES["clean"]["label"],
            linewidth=BAR_EDGE_WIDTH,
        ),
        mpatches.Patch(
            facecolor=BAR_FACECOLOR,
            edgecolor=REFERENCE_STYLES["noise_tuned"]["hatch_color"],
            hatch=REFERENCE_STYLES["noise_tuned"]["hatch"],
            label=REFERENCE_STYLES["noise_tuned"]["label"],
            linewidth=BAR_EDGE_WIDTH,
        ),
    ]


def build_delta_layout() -> tuple[list[tuple[str, int]], np.ndarray, dict[str, float], list[float]]:
    keys: list[tuple[str, int]] = []
    centers: list[float] = []
    model_centers: dict[str, float] = {}
    separators: list[float] = []

    cursor = 0.0
    for model_index, model_id in enumerate(MODEL_ORDER):
        local_positions: list[float] = []
        for bits in BIT_ORDER:
            keys.append((model_id, bits))
            centers.append(cursor)
            local_positions.append(cursor)
            cursor += GROUP_SPACING
        model_centers[model_id] = float(np.mean(local_positions))
        if model_index < len(MODEL_ORDER) - 1:
            separators.append(cursor - 0.5 * GROUP_SPACING + 0.5 * MODEL_GAP)
            cursor += MODEL_GAP

    return keys, np.asarray(centers, dtype=float), model_centers, separators


def add_delta_model_labels(ax: plt.Axes, model_centers: dict[str, float]) -> None:
    transform = ax.get_xaxis_transform()
    for model_id in MODEL_ORDER:
        ax.text(
            model_centers[model_id],
            1.02,
            MODEL_LABELS[model_id],
            transform=transform,
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE_MODEL,
            fontweight="bold",
            clip_on=False,
        )


def add_delta_separators(ax: plt.Axes, separators: list[float]) -> None:
    for separator_x in separators:
        ax.axvline(
            separator_x,
            color="black",
            linestyle=":",
            linewidth=0.9,
            alpha=0.55,
            zorder=0,
        )


def plot_reference_panel_a(
    ax: plt.Axes, rows: list[ReferenceRow], x_centers: np.ndarray
) -> None:
    clean = np.ones(len(rows), dtype=float)
    noise = np.asarray([row.noise_ppl / row.clean_ppl for row in rows], dtype=float)

    draw_series(
        ax,
        x_centers - REFERENCE_BAR_WIDTH / 2,
        clean,
        width=REFERENCE_BAR_WIDTH,
        hatch=REFERENCE_STYLES["clean"]["hatch"],
        hatch_color=REFERENCE_STYLES["clean"]["hatch_color"],
    )
    draw_series(
        ax,
        x_centers + REFERENCE_BAR_WIDTH / 2,
        noise,
        width=REFERENCE_BAR_WIDTH,
        hatch=REFERENCE_STYLES["noise_tuned"]["hatch"],
        hatch_color=REFERENCE_STYLES["noise_tuned"]["hatch_color"],
    )

    ax.set_yscale("log", base=np.e)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, zorder=4)
    delta_ticks = np.array([-1.0, 0.0, 1.0, 2.0], dtype=float)
    ax.set_ylim(np.exp(-1.05), np.exp(2.20))
    ax.set_yticks(np.exp(delta_ticks))
    ax.set_yticklabels(["-1", "0", "1", "2"])
    ax.set_ylabel("dLoss")
    add_panel_title(ax, "(c) Norm. PPL")


def plot_reference_panel_b(
    ax: plt.Axes, rows: list[ReferenceRow], x_centers: np.ndarray
) -> None:
    clean = np.asarray([row.adc_clean for row in rows], dtype=float)
    noise = np.asarray([row.adc_noise for row in rows], dtype=float)

    draw_series(
        ax,
        x_centers - REFERENCE_BAR_WIDTH / 2,
        clean,
        width=REFERENCE_BAR_WIDTH,
        hatch=REFERENCE_STYLES["clean"]["hatch"],
        hatch_color=REFERENCE_STYLES["clean"]["hatch_color"],
    )
    draw_series(
        ax,
        x_centers + REFERENCE_BAR_WIDTH / 2,
        noise,
        width=REFERENCE_BAR_WIDTH,
        hatch=REFERENCE_STYLES["noise_tuned"]["hatch"],
        hatch_color=REFERENCE_STYLES["noise_tuned"]["hatch_color"],
    )

    ax.set_ylim(0.0, 5.05)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Mean acc.")
    add_panel_title(ax, "(d) ADC-limited acc.")


def plot_delta_panel_c(
    ax: plt.Axes,
    delta_on: dict[tuple[str, int], DeltaPoint],
    delta_off: dict[tuple[str, int], DeltaPoint],
    keys: list[tuple[str, int]],
    centers: np.ndarray,
    model_centers: dict[str, float],
    separators: list[float],
) -> None:
    accepted_off = np.asarray([delta_off[key].accepted_tokens_at_k5 for key in keys], dtype=float)
    accepted_on = np.asarray([delta_on[key].accepted_tokens_at_k5 for key in keys], dtype=float)

    draw_series(
        ax,
        centers - DELTA_BAR_WIDTH / 2,
        accepted_off,
        width=DELTA_BAR_WIDTH,
        hatch=DELTA_STYLES["off"]["hatch"],
        hatch_color=DELTA_STYLES["off"]["hatch_color"],
    )
    draw_series(
        ax,
        centers + DELTA_BAR_WIDTH / 2,
        accepted_on,
        width=DELTA_BAR_WIDTH,
        hatch=DELTA_STYLES["on"]["hatch"],
        hatch_color=DELTA_STYLES["on"]["hatch_color"],
    )

    add_delta_separators(ax, separators)
    add_delta_model_labels(ax, model_centers)
    ax.set_xticks(centers)
    ax.set_xticklabels([str(bits) for _, bits in keys])
    ax.set_xlabel("")
    ax.margins(x=0.01)
    ax.set_ylim(0.0, 5.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Mean acc.")
    add_panel_title(ax, f"(a) Delta @ K={FIXED_K}", y=-0.34)


def plot_delta_panel_d(
    ax: plt.Axes,
    delta_on: dict[tuple[str, int], DeltaPoint],
    delta_off: dict[tuple[str, int], DeltaPoint],
    keys: list[tuple[str, int]],
    centers: np.ndarray,
    model_centers: dict[str, float],
    separators: list[float],
) -> None:
    throughput_off = np.asarray(
        [delta_off[key].best_throughput_tokens_per_s for key in keys], dtype=float
    )
    throughput_on = np.asarray(
        [delta_on[key].best_throughput_tokens_per_s for key in keys], dtype=float
    )

    draw_series(
        ax,
        centers - DELTA_BAR_WIDTH / 2,
        throughput_off,
        width=DELTA_BAR_WIDTH,
        hatch=DELTA_STYLES["off"]["hatch"],
        hatch_color=DELTA_STYLES["off"]["hatch_color"],
    )
    draw_series(
        ax,
        centers + DELTA_BAR_WIDTH / 2,
        throughput_on,
        width=DELTA_BAR_WIDTH,
        hatch=DELTA_STYLES["on"]["hatch"],
        hatch_color=DELTA_STYLES["on"]["hatch_color"],
    )

    add_delta_separators(ax, separators)
    add_delta_model_labels(ax, model_centers)
    ax.set_xticks(centers)
    ax.set_xticklabels([str(bits) for _, bits in keys])
    ax.set_xlabel("")
    ax.margins(x=0.01)
    ax.set_ylim(0.0, 500.0)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.set_ylabel("Best thr.\n(tok/s)")
    add_panel_title(ax, "(b) Best throughput", y=-0.34)


def create_figure(
    reference_rows: list[ReferenceRow],
    delta_on: dict[tuple[str, int], DeltaPoint],
    delta_off: dict[tuple[str, int], DeltaPoint],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_x = np.arange(len(reference_rows), dtype=float) * 0.88
    delta_keys, delta_centers, model_centers, separators = build_delta_layout()

    fig, axes = plt.subplots(
        1,
        4,
        figsize=FIG_SIZE,
        gridspec_kw={"width_ratios": [1.36, 1.36, 0.64, 0.64]},
    )

    plot_delta_panel_c(
        axes[0], delta_on, delta_off, delta_keys, delta_centers, model_centers, separators
    )
    plot_delta_panel_d(
        axes[1], delta_on, delta_off, delta_keys, delta_centers, model_centers, separators
    )
    plot_reference_panel_a(axes[2], reference_rows, reference_x)
    plot_reference_panel_b(axes[3], reference_rows, reference_x)

    for ax in axes[:2]:
        style_axis(ax)

    for ax in axes[2:]:
        style_axis(ax)
        ax.set_xticks(reference_x)
        ax.set_xticklabels([MODEL_LABELS[row.model_id] for row in reference_rows], ha="center")

    fig.legend(
        handles=build_full_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=4,
        frameon=False,
        handletextpad=0.26,
        columnspacing=0.72,
        handlelength=1.35,
    )

    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.895], w_pad=0.20)

    # Tighten the visual gaps around the middle boundary without rebalancing
    # the whole subplot grid again.
    for ax, dx in ((axes[1], PANEL_B_SHIFT), (axes[2], PANEL_C_SHIFT)):
        pos = ax.get_position()
        ax.set_position([pos.x0 + dx, pos.y0, pos.width, pos.height])

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    reference_rows = load_reference_rows(args.main_table)
    delta_on = load_delta_points(args.delta_dir, delta_enabled=True)
    delta_off = load_delta_points(args.no_delta_dir, delta_enabled=False)
    pdf_path, png_path = create_figure(reference_rows, delta_on, delta_off, args.output_dir)
    print(f"Saved figure to {pdf_path}")
    print(f"Saved figure to {png_path}")


if __name__ == "__main__":
    main()
