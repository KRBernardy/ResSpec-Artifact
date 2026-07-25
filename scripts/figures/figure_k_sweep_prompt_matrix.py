#!/usr/bin/env python3
"""
Draw the section 5.4 burst-length figure.

Panels (a)-(c) show acceptance ratio versus burst length K for the three model
families, with one trace per draft ADC setting and workload. The
throughput-optimal K is highlighted on each trace.

The visual treatment follows the repo's existing statistic-reference style:
- boxed axes with top/right ticks
- dashed gray y-grid
- ACM-friendly full-width PDF/PNG outputs
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np


FONT_FAMILY = ["DejaVu Sans"]
FONT_SIZE_GENERAL = 7.2
FONT_SIZE_LABEL = 8.4
FONT_SIZE_TICK = 7.1
FONT_SIZE_LEGEND = 6.8
FONT_SIZE_PANEL = 7.8

AXES_LINEWIDTH = 1.35
LINE_WIDTH = 2.15
TRACE_ALPHA = 0.98
OPT_MARKER_SIZE = 5.6
OPT_MARKER_EDGE_WIDTH = 1.15

GRID_MAJOR_STYLE = "--"
GRID_MAJOR_COLOR = "grey"
GRID_MAJOR_ALPHA = 0.65
TICK_DIRECTION = "in"
TICK_LENGTH_MAJOR = 3.6
TICK_ON_TOP = True
TICK_ON_RIGHT = True

FIG_SIZE = (7.15, 2.16)
OUTPUT_BASENAME = "fig_k_sweep_prompt_matrix"

K_ORDER = list(range(1, 11))
MT_BENCH_K_ORDER = list(range(2, 11))
ADC_BIT_ORDER = [6, 7, 8]
MODEL_ORDER = ["qwen0p6b", "llama3p2_1b", "qwen3_1p7b"]
MODEL_LABELS = {
    "qwen0p6b": "Q0.6B",
    "llama3p2_1b": "L1B",
    "qwen3_1p7b": "Q1.7B",
}

ADC_STYLES = {
    6: {"label": "ADC 6b", "color": "#103674", "linestyle": "-"},
    7: {"label": "ADC 7b", "color": "#C00000", "linestyle": "--"},
    8: {"label": "ADC 8b", "color": "#00B050", "linestyle": "-."},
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
class SweepTrace:
    workload: str
    model_id: str
    draft_adc_bits: int
    ks: np.ndarray
    acceptance_ratio: np.ndarray
    throughput_tokens_per_s: np.ndarray
    best_k_for_throughput: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the section 5.4 burst-length acceptance-ratio figure."
    )
    parser.add_argument(
        "--sweep-root",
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


def load_k_sweep_traces(sweep_root: Path) -> dict[tuple[str, str, int], SweepTrace]:
    if not sweep_root.exists():
        raise FileNotFoundError(f"Missing sweep root: {sweep_root}")

    traces: dict[tuple[str, str, int], SweepTrace] = {}

    for path in sorted(sweep_root.glob("k_sweep_*.json")):
        model_id, draft_adc_bits = parse_filename(path)
        if model_id not in MODEL_ORDER or draft_adc_bits not in ADC_BIT_ORDER:
            continue

        payload = load_json(path)
        points = sorted(
            (
                point
                for point in payload.get("points", [])
                if int(point["k"]) in MT_BENCH_K_ORDER
            ),
            key=lambda item: int(item["k"]),
        )
        best_by_prompt = payload.get("best_by_prompt_length", [])

        if not points or not best_by_prompt:
            raise ValueError(f"Missing sweep content in {path}")

        ks = np.asarray([int(point["k"]) for point in points], dtype=int)
        if not set(ks.tolist()).issubset(set(K_ORDER)) or 10 not in ks:
            raise ValueError(f"Unexpected K values in {path}: {ks.tolist()}")

        accepted = np.asarray(
            [float(point["expected_accepted_tokens"]) for point in points], dtype=float
        )
        throughput = np.asarray(
            [
                float(point["speculative"]["throughput_tokens_per_s"])
                for point in points
            ],
            dtype=float,
        )

        traces[("wikitext", model_id, draft_adc_bits)] = SweepTrace(
            workload="wikitext",
            model_id=model_id,
            draft_adc_bits=draft_adc_bits,
            ks=ks,
            acceptance_ratio=accepted / ks.astype(float),
            throughput_tokens_per_s=throughput,
            best_k_for_throughput=int(best_by_prompt[0]["best_throughput"]["k"]),
        )

    expected_keys = {
        ("wikitext", model_id, adc_bits)
        for model_id in MODEL_ORDER
        for adc_bits in ADC_BIT_ORDER
    }
    missing = sorted(expected_keys - traces.keys())
    if missing:
        missing_str = ", ".join(f"{workload}/{model}/{bits}" for workload, model, bits in missing)
        raise ValueError(f"Missing sweep traces for: {missing_str}")

    return traces


def load_mt_bench_traces(sweep_root: Path) -> dict[tuple[str, str, int], SweepTrace]:
    if not sweep_root.exists():
        raise FileNotFoundError(f"Missing sweep root: {sweep_root}")

    traces: dict[tuple[str, str, int], SweepTrace] = {}

    for path in sorted(sweep_root.glob("mt_bench_hwtrue_instruction_k_sweep_*.json")):
        model_id, draft_adc_bits = parse_filename(path, mt_bench=True)
        if model_id not in MODEL_ORDER or draft_adc_bits not in ADC_BIT_ORDER:
            continue

        payload = load_json(path)
        points = sorted(
            (
                point
                for point in payload.get("points", [])
                if int(point["k"]) in MT_BENCH_K_ORDER
            ),
            key=lambda item: int(item["k"]),
        )
        best_by_prompt = payload.get("best_by_prompt_length", [])

        if not points or not best_by_prompt:
            raise ValueError(f"Missing sweep content in {path}")

        ks = np.asarray([int(point["k"]) for point in points], dtype=int)
        if ks.tolist() != MT_BENCH_K_ORDER:
            raise ValueError(f"Unexpected MT-bench K values in {path}: {ks.tolist()}")

        accepted = np.asarray(
            [float(point["expected_accepted_tokens"]) for point in points], dtype=float
        )
        throughput = np.asarray(
            [
                float(point["speculative"]["throughput_tokens_per_s"])
                for point in points
            ],
            dtype=float,
        )

        traces[("mt_bench", model_id, draft_adc_bits)] = SweepTrace(
            workload="mt_bench",
            model_id=model_id,
            draft_adc_bits=draft_adc_bits,
            ks=ks,
            acceptance_ratio=accepted / ks.astype(float),
            throughput_tokens_per_s=throughput,
            best_k_for_throughput=int(best_by_prompt[0]["best_throughput"]["k"]),
        )

    expected_keys = {
        ("mt_bench", model_id, adc_bits)
        for model_id in MODEL_ORDER
        for adc_bits in ADC_BIT_ORDER
    }
    missing = sorted(expected_keys - traces.keys())
    if missing:
        missing_str = ", ".join(f"{workload}/{model}/{bits}" for workload, model, bits in missing)
        raise ValueError(f"Missing MT-bench sweep traces for: {missing_str}")

    return traces


def style_line_axis(ax: plt.Axes, *, show_ylabels: bool) -> None:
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
        labelleft=show_ylabels,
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
    ax.margins(x=0.03)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.03,
        0.96,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
    )


def draw_acceptance_panel(
    ax: plt.Axes,
    traces: dict[tuple[str, str, int], SweepTrace],
    *,
    model_id: str,
    panel_label: str,
    show_ylabels: bool,
) -> None:
    for adc_bits in ADC_BIT_ORDER:
        style = ADC_STYLES[adc_bits]
        for workload in ("wikitext", "mt_bench"):
            trace = traces[(workload, model_id, adc_bits)]
            is_mt_bench = workload == "mt_bench"
            ax.plot(
                trace.ks,
                trace.acceptance_ratio,
                color=style["color"],
                linestyle=":" if is_mt_bench else style["linestyle"],
                linewidth=LINE_WIDTH * (0.80 if is_mt_bench else 1.0),
                alpha=0.78 if is_mt_bench else TRACE_ALPHA,
                zorder=1 if is_mt_bench else 2,
            )

            best_idx = int(np.where(trace.ks == trace.best_k_for_throughput)[0][0])
            ax.plot(
                [trace.ks[best_idx]],
                [trace.acceptance_ratio[best_idx]],
                marker="o",
                markersize=OPT_MARKER_SIZE * (0.90 if is_mt_bench else 1.0),
                markerfacecolor=style["color"] if is_mt_bench else "white",
                markeredgecolor="white" if is_mt_bench else "black",
                markeredgewidth=OPT_MARKER_EDGE_WIDTH,
                linestyle="None",
                alpha=0.92 if is_mt_bench else 1.0,
                zorder=4,
            )

    style_line_axis(ax, show_ylabels=show_ylabels)
    add_panel_label(ax, panel_label)
    ax.set_title(
        MODEL_LABELS[model_id],
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
        pad=2.2,
    )
    ax.set_xticks(K_ORDER)
    ax.set_xlim(0.8, 10.2)
    ax.set_ylim(0.0, 1.04)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))


def build_legend_handles() -> list[mlines.Line2D]:
    handles: list[mlines.Line2D] = []
    for adc_bits in ADC_BIT_ORDER:
        style = ADC_STYLES[adc_bits]
        handles.append(
            mlines.Line2D(
                [0],
                [0],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=LINE_WIDTH,
                label=style["label"],
            )
        )

    handles.append(
        mlines.Line2D(
            [0],
            [0],
            color="black",
            linestyle="None",
            marker="o",
            markersize=OPT_MARKER_SIZE,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=OPT_MARKER_EDGE_WIDTH,
            label="Best K",
        )
    )
    handles.append(
        mlines.Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            linewidth=LINE_WIDTH,
            label="WikiText",
        )
    )
    handles.append(
        mlines.Line2D(
            [0],
            [0],
            color="black",
            linestyle=":",
            linewidth=LINE_WIDTH * 0.80,
            label="MT-bench",
        )
    )
    return handles


def render_figure(
    traces: dict[tuple[str, str, int], SweepTrace],
    *,
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=FIG_SIZE, sharey=True)

    draw_acceptance_panel(
        axes[0],
        traces,
        model_id="qwen0p6b",
        panel_label="(a)",
        show_ylabels=True,
    )
    draw_acceptance_panel(
        axes[1],
        traces,
        model_id="llama3p2_1b",
        panel_label="(b)",
        show_ylabels=False,
    )
    draw_acceptance_panel(
        axes[2],
        traces,
        model_id="qwen3_1p7b",
        panel_label="(c)",
        show_ylabels=False,
    )

    fig.text(
        0.025,
        0.42,
        "Acceptance ratio",
        rotation=90,
        ha="center",
        va="center",
        fontsize=FONT_SIZE_LABEL,
    )
    fig.text(0.53, 0.075, "Burst length $K$", ha="center", va="center", fontsize=FONT_SIZE_LABEL)

    fig.legend(
        handles=build_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.765),
        ncol=6,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.8,
        handlelength=1.5,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.17, top=0.66, wspace=0.14)

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    return pdf_path, png_path


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    configure_matplotlib()
    traces = load_k_sweep_traces(args.sweep_root)
    traces.update(load_mt_bench_traces(args.mt_bench_root))
    pdf_path, png_path = render_figure(
        traces,
        output_dir=args.output_dir,
    )

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
