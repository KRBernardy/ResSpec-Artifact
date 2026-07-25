#!/usr/bin/env python3
"""
Draw the section 5.2.2 delta-readout on/off figure.

Panel (a) reports mean accepted drafted tokens at a fixed K=5.
Panel (b) reports the best projected throughput after selecting the best K
independently for each operating point.

The visual treatment follows the repo's existing statistic-reference style:
- white bars with colored hatches and black outlines
- boxed axes with top/right ticks
- dashed gray y-grid
- compact ACM-friendly two-panel layout
"""

from __future__ import annotations

import argparse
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
FONT_SIZE_LEGEND = 7
FONT_SIZE_PANEL = 7.5
FONT_SIZE_MODEL = 7.2

AXES_LINEWIDTH = 1.4
BAR_WIDTH = 0.27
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

FIG_SIZE = (6.95, 2.18)
OUTPUT_BASENAME = "fig_delta_readout_on_off"
FIXED_K = 5
BIT_ORDER = [4, 5, 6]
MODEL_ORDER = ["qwen0p6b", "llama3p2_1b", "qwen3_1p7b"]
MODEL_LABELS = {
    "qwen0p6b": "Q0.6B",
    "llama3p2_1b": "L1B",
    "qwen3_1p7b": "Q1.7B",
}

GROUP_SPACING = 1.0
MODEL_GAP = 0.78
SEPARATOR_STYLE = ":"
SEPARATOR_WIDTH = 0.9
SEPARATOR_ALPHA = 0.55

CONDITION_STYLES = {
    "off": {
        "label": "Delta off",
        "hatch": "///",
        "hatch_color": "#103674",
    },
    "on": {
        "label": "Delta on",
        "hatch": "\\\\\\",
        "hatch_color": "#C00000",
    },
}

DELTA_PATTERN = re.compile(r"^k_sweep_(?P<model>.+?)_delta_draftadc(?P<bits>\d+)_")
NO_DELTA_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_(?:best_adc|nodelta_draftadc)(?P<bits>\d+)_"
)


@dataclass(frozen=True)
class OperatingPoint:
    model_id: str
    draft_adc_bits: int
    accepted_tokens_at_k5: float
    best_throughput_tokens_per_s: float
    best_k: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the section 5.2.2 delta-readout on/off figure."
    )
    parser.add_argument(
        "--delta-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "delta_vs_no-delta"
        / "delta_verify10",
        help="Directory containing the delta-enabled K-sweep JSON files.",
    )
    parser.add_argument(
        "--no-delta-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "delta_vs_no-delta"
        / "no_delta_verify10",
        help="Directory containing the no-delta K-sweep JSON files.",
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


def parse_filename(path: Path, *, delta_enabled: bool) -> tuple[str, int]:
    pattern = DELTA_PATTERN if delta_enabled else NO_DELTA_PATTERN
    match = pattern.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognized file name format: {path.name}")
    return match.group("model"), int(match.group("bits"))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_operating_points(data_dir: Path, *, delta_enabled: bool) -> dict[tuple[str, int], OperatingPoint]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Missing data directory: {data_dir}")

    operating_points: dict[tuple[str, int], OperatingPoint] = {}

    for path in sorted(data_dir.glob("k_sweep_*.json")):
        model_id, draft_adc_bits = parse_filename(path, delta_enabled=delta_enabled)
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

        operating_points[(model_id, draft_adc_bits)] = OperatingPoint(
            model_id=model_id,
            draft_adc_bits=draft_adc_bits,
            accepted_tokens_at_k5=float(fixed_k_point["expected_accepted_tokens"]),
            best_throughput_tokens_per_s=float(
                best_throughput["speculative"]["throughput_tokens_per_s"]
            ),
            best_k=int(best_throughput["k"]),
        )

    expected_keys = {(model_id, bits) for model_id in MODEL_ORDER for bits in BIT_ORDER}
    missing = sorted(expected_keys - operating_points.keys())
    if missing:
        missing_str = ", ".join(f"{model}/{bits}" for model, bits in missing)
        raise ValueError(f"Missing operating points in {data_dir}: {missing_str}")

    return operating_points


def build_layout() -> tuple[list[tuple[str, int]], np.ndarray, dict[str, float], list[float]]:
    keys: list[tuple[str, int]] = []
    centers: list[float] = []
    model_centers: dict[str, float] = {}
    separators: list[float] = []

    cursor = 0.0
    for model_index, model_id in enumerate(MODEL_ORDER):
        model_positions: list[float] = []
        for draft_adc_bits in BIT_ORDER:
            keys.append((model_id, draft_adc_bits))
            centers.append(cursor)
            model_positions.append(cursor)
            cursor += GROUP_SPACING

        model_centers[model_id] = float(np.mean(model_positions))
        if model_index < len(MODEL_ORDER) - 1:
            separators.append(cursor - 0.5 * GROUP_SPACING + 0.5 * MODEL_GAP)
            cursor += MODEL_GAP

    return keys, np.asarray(centers, dtype=float), model_centers, separators


def draw_series(
    ax: plt.Axes,
    positions: np.ndarray,
    values: np.ndarray,
    *,
    style_key: str,
    width: float,
    label: str | None = None,
) -> None:
    style = CONDITION_STYLES[style_key]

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
    ax.margins(x=0.03)


def add_panel_title(ax: plt.Axes, title: str) -> None:
    ax.text(
        0.5,
        -0.33,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
        clip_on=False,
    )


def add_model_labels(ax: plt.Axes, model_centers: dict[str, float]) -> None:
    axis_transform = ax.get_xaxis_transform()
    for model_id in MODEL_ORDER:
        ax.text(
            model_centers[model_id],
            1.02,
            MODEL_LABELS[model_id],
            transform=axis_transform,
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE_MODEL,
            fontweight="bold",
            clip_on=False,
        )


def add_group_separators(ax: plt.Axes, separators: list[float]) -> None:
    for separator_x in separators:
        ax.axvline(
            separator_x,
            color="black",
            linestyle=SEPARATOR_STYLE,
            linewidth=SEPARATOR_WIDTH,
            alpha=SEPARATOR_ALPHA,
            zorder=0,
        )


def make_legend_handles() -> list[mpatches.Patch]:
    handles: list[mpatches.Patch] = []
    for style_key in ("off", "on"):
        style = CONDITION_STYLES[style_key]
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


def draw_figure(
    delta_points: dict[tuple[str, int], OperatingPoint],
    no_delta_points: dict[tuple[str, int], OperatingPoint],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    keys, group_centers, model_centers, separators = build_layout()
    off_positions = group_centers - BAR_WIDTH / 2
    on_positions = group_centers + BAR_WIDTH / 2

    accepted_off = np.asarray(
        [no_delta_points[key].accepted_tokens_at_k5 for key in keys], dtype=float
    )
    accepted_on = np.asarray(
        [delta_points[key].accepted_tokens_at_k5 for key in keys], dtype=float
    )
    throughput_off = np.asarray(
        [no_delta_points[key].best_throughput_tokens_per_s for key in keys], dtype=float
    )
    throughput_on = np.asarray(
        [delta_points[key].best_throughput_tokens_per_s for key in keys], dtype=float
    )

    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)

    ax_accept, ax_throughput = axes

    draw_series(
        ax_accept,
        off_positions,
        accepted_off,
        style_key="off",
        width=BAR_WIDTH,
        label=CONDITION_STYLES["off"]["label"],
    )
    draw_series(
        ax_accept,
        on_positions,
        accepted_on,
        style_key="on",
        width=BAR_WIDTH,
        label=CONDITION_STYLES["on"]["label"],
    )
    style_axis(ax_accept)
    add_group_separators(ax_accept, separators)
    add_model_labels(ax_accept, model_centers)
    ax_accept.set_xticks(group_centers)
    ax_accept.set_xticklabels([str(bits) for _, bits in keys])
    ax_accept.set_ylabel("Mean accepted\ndrafted tokens")
    ax_accept.set_xlabel("Draft ADC bits", labelpad=3)
    ax_accept.set_ylim(0.0, 5.2)
    ax_accept.set_yticks(np.arange(0.0, 5.1, 1.0))
    add_panel_title(ax_accept, f"(a) Fixed K={FIXED_K}")

    draw_series(
        ax_throughput,
        off_positions,
        throughput_off,
        style_key="off",
        width=BAR_WIDTH,
    )
    draw_series(
        ax_throughput,
        on_positions,
        throughput_on,
        style_key="on",
        width=BAR_WIDTH,
    )
    style_axis(ax_throughput)
    add_group_separators(ax_throughput, separators)
    add_model_labels(ax_throughput, model_centers)
    ax_throughput.set_xticks(group_centers)
    ax_throughput.set_xticklabels([str(bits) for _, bits in keys])
    ax_throughput.set_ylabel("Best throughput\n(tok/s)")
    ax_throughput.set_xlabel("Draft ADC bits", labelpad=3)
    ax_throughput.set_ylim(0.0, 460.0)
    ax_throughput.set_yticks(np.arange(0.0, 451.0, 100.0))
    add_panel_title(ax_throughput, "(b) Best K per point")

    fig.legend(
        handles=make_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.4,
        handlelength=1.8,
    )

    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.88], w_pad=1.0)

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    configure_matplotlib()
    delta_points = load_operating_points(args.delta_dir, delta_enabled=True)
    no_delta_points = load_operating_points(args.no_delta_dir, delta_enabled=False)
    draw_figure(delta_points, no_delta_points, args.output_dir)


if __name__ == "__main__":
    main()
