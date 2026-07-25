#!/usr/bin/env python3
"""
Draw the fixed-K draft-ADC sweep figure for section 5.2.

The figure uses two compact panels at a common burst length:
- mean accepted drafted tokens versus draft ADC bits
- projected throughput speedup versus baseline versus draft ADC bits

This isolates the draft-precision effect over the practical 6--8-bit region
and leaves the K-selection story for the dedicated section 5.4 figure.

The visual treatment follows the repo's existing statistic-reference style:
- boxed axes with top/right ticks
- dashed gray y-grid
- compact ACM-friendly PDF/PNG outputs
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


FONT_FAMILY = ["DejaVu Sans"]
FONT_SIZE_GENERAL = 11.5
FONT_SIZE_LABEL = 13.0
FONT_SIZE_TICK = 11.5
FONT_SIZE_LEGEND = 11.0
FONT_SIZE_PANEL = 12.2
FONT_SIZE_NOTE = 11.0

AXES_LINEWIDTH = 2.1
LINE_WIDTH = 2.9
MARKER_SIZE = 8.0
MARKER_EDGE_WIDTH = 1.55

GRID_MAJOR_STYLE = "--"
GRID_MAJOR_COLOR = "grey"
GRID_MAJOR_ALPHA = 0.65
TICK_DIRECTION = "in"
TICK_LENGTH_MAJOR = 6.0
TICK_ON_TOP = True
TICK_ON_RIGHT = True

FIG_SIZE = (7.05, 2.58)
OUTPUT_BASENAME = "fig_draft_adc_fixed_k"

FIXED_K_DEFAULT = 5
ADC_BIT_ORDER = [6, 7, 8]
MODEL_ORDER = ["qwen0p6b", "llama3p2_1b", "qwen3_1p7b"]

MODEL_STYLES = {
    "qwen0p6b": {
        "label": "Q0.6B",
        "color": "#103674",
        "marker": "o",
        "linestyle": "-",
    },
    "llama3p2_1b": {
        "label": "L1B",
        "color": "#C00000",
        "marker": "s",
        "linestyle": "--",
    },
    "qwen3_1p7b": {
        "label": "Q1.7B",
        "color": "#00B050",
        "marker": "D",
        "linestyle": "-.",
    },
}

FILE_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_draftdelta_(?:approx|exact|predexact)adc(?P<bits>\d+)"
    r"_verify\d+_draftdac\d+_k\d+to\d+_s\d+(?:_rerun)?\.json$"
)
MT_BENCH_PATTERN = re.compile(
    r"^mt_bench_hwtrue_instruction_k_sweep_(?P<model>.+?)_delta_draftadc(?P<bits>\d+)"
    r"_verifyadc\d+_deltadac\d+_draftdeltadac\d+_attnqk\d+pv\d+_s\d+_l\d+\.json$"
)


@dataclass(frozen=True)
class FixedKPoint:
    model_id: str
    draft_adc_bits: int
    mean_accepted_drafted_tokens: float
    throughput_speedup_vs_baseline: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the fixed-K draft-ADC sweep figure for section 5.2."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "current_workload_ppa_L64_T32",
        help="Root directory containing the WikiText ADC-K sweep JSON files.",
    )
    parser.add_argument(
        "--mt-bench-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "mt_bench_hwtrue",
        help="Root directory containing the MT-bench ADC-K sweep JSON files.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=FIXED_K_DEFAULT,
        help="Fixed burst length K used for the section 5.2 sweep.",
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
            "axes.linewidth": AXES_LINEWIDTH,
        }
    )


def parse_filename(path: Path, *, mt_bench: bool = False) -> tuple[str, int]:
    pattern = MT_BENCH_PATTERN if mt_bench else FILE_PATTERN
    match = pattern.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognized file name format: {path.name}")
    return match.group("model"), int(match.group("bits"))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_fixed_k_points(input_root: Path, fixed_k: int) -> dict[tuple[str, int], FixedKPoint]:
    if not input_root.exists():
        raise FileNotFoundError(f"Missing data root: {input_root}")

    points_by_key: dict[tuple[str, int], FixedKPoint] = {}

    for path in sorted(input_root.glob("k_sweep_*.json")):
        model_id, draft_adc_bits = parse_filename(path)
        if model_id not in MODEL_ORDER or draft_adc_bits not in ADC_BIT_ORDER:
            continue

        payload = load_json(path)
        points = payload.get("points", [])
        points_by_k = {int(point["k"]): point for point in points}
        point = points_by_k.get(fixed_k)
        if point is None:
            raise ValueError(f"Missing K={fixed_k} point in {path}")

        points_by_key[(model_id, draft_adc_bits)] = FixedKPoint(
            model_id=model_id,
            draft_adc_bits=draft_adc_bits,
            mean_accepted_drafted_tokens=float(point["expected_accepted_tokens"]),
            throughput_speedup_vs_baseline=float(point["throughput_speedup_vs_baseline"]),
        )

    expected_keys = {
        (model_id, adc_bits) for model_id in MODEL_ORDER for adc_bits in ADC_BIT_ORDER
    }
    missing = sorted(expected_keys - points_by_key.keys())
    if missing:
        missing_str = ", ".join(f"{model}/{bits}" for model, bits in missing)
        raise ValueError(f"Missing sweep files for: {missing_str}")

    return points_by_key


def load_best_k_points(input_root: Path) -> dict[tuple[str, int], FixedKPoint]:
    if not input_root.exists():
        raise FileNotFoundError(f"Missing data root: {input_root}")

    points_by_key: dict[tuple[str, int], FixedKPoint] = {}

    for path in sorted(input_root.glob("mt_bench_hwtrue_instruction_k_sweep_*.json")):
        model_id, draft_adc_bits = parse_filename(path, mt_bench=True)
        if model_id not in MODEL_ORDER or draft_adc_bits not in ADC_BIT_ORDER:
            continue

        payload = load_json(path)
        best_by_prompt = payload.get("best_by_prompt_length", [])
        if not best_by_prompt:
            raise ValueError(f"Missing best-by-prompt data in {path}")

        point = best_by_prompt[0]["best_throughput"]
        points_by_key[(model_id, draft_adc_bits)] = FixedKPoint(
            model_id=model_id,
            draft_adc_bits=draft_adc_bits,
            mean_accepted_drafted_tokens=float(point["expected_accepted_tokens"]),
            throughput_speedup_vs_baseline=float(point["throughput_speedup_vs_baseline"]),
        )

    expected_keys = {
        (model_id, adc_bits) for model_id in MODEL_ORDER for adc_bits in ADC_BIT_ORDER
    }
    missing = sorted(expected_keys - points_by_key.keys())
    if missing:
        missing_str = ", ".join(f"{model}/{bits}" for model, bits in missing)
        raise ValueError(f"Missing MT-bench sweep files for: {missing_str}")

    return points_by_key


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
        pad=1.5,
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
        pad=1.5,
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


def extract_metric(
    points_by_key: dict[tuple[str, int], FixedKPoint], model_id: str, metric: str
) -> np.ndarray:
    values: list[float] = []
    for adc_bits in ADC_BIT_ORDER:
        point = points_by_key[(model_id, adc_bits)]
        if metric == "accepted_tokens":
            values.append(point.mean_accepted_drafted_tokens)
        elif metric == "throughput_speedup":
            values.append(point.throughput_speedup_vs_baseline)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
    return np.asarray(values, dtype=float)


def draw_model_line(
    ax: plt.Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    model_id: str,
    label: str | None = None,
) -> None:
    style = MODEL_STYLES[model_id]
    ax.plot(
        x_values,
        y_values,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=LINE_WIDTH,
        marker=style["marker"],
        markersize=MARKER_SIZE,
        markerfacecolor="white",
        markeredgecolor=style["color"],
        markeredgewidth=MARKER_EDGE_WIDTH,
        label=label,
        zorder=3,
    )


def draw_workload_line(
    ax: plt.Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    model_id: str,
    workload: str,
    label: str | None = None,
) -> None:
    style = MODEL_STYLES[model_id]
    if workload == "wikitext":
        linestyle = style["linestyle"]
        markerfacecolor = "white"
        markeredgecolor = style["color"]
        alpha = 1.0
        linewidth = LINE_WIDTH
        markersize = MARKER_SIZE
    elif workload == "mt_bench":
        linestyle = ":"
        markerfacecolor = style["color"]
        markeredgecolor = "white"
        alpha = 0.88
        linewidth = LINE_WIDTH * 0.82
        markersize = MARKER_SIZE * 0.82
    else:
        raise ValueError(f"Unsupported workload: {workload}")

    ax.plot(
        x_values,
        y_values,
        color=style["color"],
        linestyle=linestyle,
        linewidth=linewidth,
        marker=style["marker"],
        markersize=markersize,
        markerfacecolor=markerfacecolor,
        markeredgecolor=markeredgecolor,
        markeredgewidth=MARKER_EDGE_WIDTH,
        alpha=alpha,
        label=label,
        zorder=3 if workload == "wikitext" else 2,
    )


def plot_panel(
    ax: plt.Axes,
    wikitext_points: dict[tuple[str, int], FixedKPoint],
    mt_bench_points: dict[tuple[str, int], FixedKPoint],
    *,
    metric: str,
    title: str,
    ylabel: str,
) -> None:
    x_values = np.asarray(ADC_BIT_ORDER, dtype=float)

    for model_id in MODEL_ORDER:
        draw_workload_line(
            ax,
            x_values,
            extract_metric(wikitext_points, model_id, metric),
            model_id=model_id,
            workload="wikitext",
            label=MODEL_STYLES[model_id]["label"],
        )
        draw_workload_line(
            ax,
            x_values,
            extract_metric(mt_bench_points, model_id, metric),
            model_id=model_id,
            workload="mt_bench",
        )

    style_axis(ax)
    ax.set_title(title, fontsize=FONT_SIZE_PANEL, fontweight="bold", pad=3)
    ax.set_xticks(x_values)
    ax.set_xlabel("Draft ADC bits", labelpad=2.5)
    ax.set_ylabel(ylabel)

    if metric == "accepted_tokens":
        ax.set_ylim(1.2, 5.05)
        ax.set_yticks(np.arange(1.5, 5.1, 0.5))
    elif metric == "throughput_speedup":
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0, zorder=1)
        ax.set_ylim(1.45, 2.55)
        ax.set_yticks(np.arange(1.5, 2.56, 0.25))


def render_figure(
    wikitext_points: dict[tuple[str, int], FixedKPoint],
    mt_bench_points: dict[tuple[str, int], FixedKPoint],
    *,
    output_dir: Path,
    fixed_k: int,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)

    plot_panel(
        axes[0],
        wikitext_points,
        mt_bench_points,
        metric="accepted_tokens",
        title="(a) Accepted tokens",
        ylabel="Mean acc.",
    )
    plot_panel(
        axes[1],
        wikitext_points,
        mt_bench_points,
        metric="throughput_speedup",
        title="(b) Throughput speedup",
        ylabel="Speedup",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    workload_handles = [
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE * 0.7,
            markerfacecolor="white",
            markeredgecolor="black",
            label="WikiText",
        ),
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle=":",
            linewidth=LINE_WIDTH * 0.82,
            marker="o",
            markersize=MARKER_SIZE * 0.65,
            markerfacecolor="black",
            markeredgecolor="white",
            label="MT-bench",
        ),
    ]
    fig.legend(
        handles + workload_handles,
        labels + ["WikiText", "MT-bench"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=False,
        handletextpad=0.45,
        columnspacing=0.65,
        handlelength=2.1,
    )
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.20, top=0.70, wspace=0.34)

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    configure_matplotlib()
    wikitext_points = load_fixed_k_points(args.input_root, args.k)
    mt_bench_points = load_best_k_points(args.mt_bench_root)
    pdf_path, png_path = render_figure(
        wikitext_points,
        mt_bench_points,
        output_dir=args.output_dir,
        fixed_k=args.k,
    )

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
