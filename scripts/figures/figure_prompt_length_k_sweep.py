#!/usr/bin/env python3
"""
Draw the section 5.3 prompt-length-conditioned burst-length figure.

The figure mirrors the section 5.4 burst-length view, but collapses to one
model family and replaces the per-model traces with prompt-length traces.
Each line reports projected throughput speedup versus burst length K for one
prompt length,
with the throughput-optimal K highlighted on the corresponding trace.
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

FIG_SIZE = (3.35, 1.92)
OUTPUT_BASENAME = "fig_prompt_length_k_sweep"

MODEL_ID = "qwen3_1p7b"
K_ORDER = list(range(2, 11))
PROMPT_LENGTH_ORDER = [64, 128, 256, 512, 1024, 2048]

PROMPT_STYLES = {
    64: {"label": "L=64", "color": "#103674", "linestyle": "-"},
    128: {"label": "L=128", "color": "#C00000", "linestyle": "--"},
    256: {"label": "L=256", "color": "#FFC000", "linestyle": "-."},
    512: {"label": "L=512", "color": "#00B050", "linestyle": ":"},
    1024: {"label": "L=1024", "color": "#7030A0", "linestyle": (0, (3, 1, 1, 1))},
    2048: {"label": "L=2048", "color": "#8B5A2B", "linestyle": (0, (6, 1.5))},
}

FILE_PATTERN = re.compile(
    r"^(?P<model>.+?)_L(?P<prompt_length>\d+)_k\d+(?:to\d+)+_draftadc\d+_verifyadc\d+_delta\.json$"
)


@dataclass(frozen=True)
class SweepTrace:
    prompt_length: int
    ks: np.ndarray
    throughput_speedup_vs_baseline: np.ndarray
    best_k_for_throughput: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the section 5.3 prompt-length-conditioned burst-length figure."
    )
    parser.add_argument(
        "--sweep-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "prompt-length-K_sweep_matrix",
        help="Directory containing the prompt-length burst sweep JSON files.",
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


def parse_filename(path: Path) -> tuple[str, int]:
    match = FILE_PATTERN.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognized file name format: {path.name}")
    return match.group("model"), int(match.group("prompt_length"))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_prompt_length_traces(sweep_root: Path) -> dict[int, SweepTrace]:
    if not sweep_root.exists():
        raise FileNotFoundError(f"Missing sweep root: {sweep_root}")

    traces: dict[int, SweepTrace] = {}

    for path in sorted(sweep_root.glob("*.json")):
        if path.name.startswith("summary"):
            continue

        model_id, prompt_length = parse_filename(path)
        if model_id != MODEL_ID or prompt_length not in PROMPT_LENGTH_ORDER:
            continue

        payload = load_json(path)
        points = sorted(payload.get("points", []), key=lambda item: int(item["k"]))
        best_by_prompt = payload.get("best_by_prompt_length", [])

        if not points or not best_by_prompt:
            raise ValueError(f"Missing sweep content in {path}")

        ks = np.asarray([int(point["k"]) for point in points], dtype=int)
        if ks.tolist() != K_ORDER:
            raise ValueError(f"Unexpected K values in {path}: {ks.tolist()}")

        throughput_speedup = np.asarray(
            [float(point["throughput_speedup_vs_baseline"]) for point in points],
            dtype=float,
        )
        best_k = int(best_by_prompt[0]["best_throughput"]["k"])

        traces[prompt_length] = SweepTrace(
            prompt_length=prompt_length,
            ks=ks,
            throughput_speedup_vs_baseline=throughput_speedup,
            best_k_for_throughput=best_k,
        )

    missing = sorted(set(PROMPT_LENGTH_ORDER) - traces.keys())
    if missing:
        missing_str = ", ".join(str(prompt_length) for prompt_length in missing)
        raise ValueError(f"Missing prompt-length traces for: {missing_str}")

    return traces


def style_line_axis(ax: plt.Axes) -> None:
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
    ax.margins(x=0.03)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.045,
        0.89,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
    )


def draw_speedup_panel(ax: plt.Axes, traces: dict[int, SweepTrace]) -> None:
    for prompt_length in PROMPT_LENGTH_ORDER:
        style = PROMPT_STYLES[prompt_length]
        trace = traces[prompt_length]
        ax.plot(
            trace.ks,
            trace.throughput_speedup_vs_baseline,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=LINE_WIDTH,
            alpha=TRACE_ALPHA,
            zorder=2,
        )

        best_idx = int(np.where(trace.ks == trace.best_k_for_throughput)[0][0])
        ax.plot(
            [trace.ks[best_idx]],
            [trace.throughput_speedup_vs_baseline[best_idx]],
            marker="o",
            markersize=OPT_MARKER_SIZE,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=OPT_MARKER_EDGE_WIDTH,
            linestyle="None",
            zorder=4,
        )

    style_line_axis(ax)
    add_panel_label(ax, "(a)")
    ax.set_xlabel("Burst length $K$", fontsize=FONT_SIZE_LABEL, labelpad=3.5)
    ax.set_ylabel("Throughput speedup", fontsize=FONT_SIZE_LABEL, labelpad=4.5)
    ax.set_xticks(K_ORDER)
    ax.set_xlim(1.8, 10.2)
    ax.set_ylim(0.75, 2.90)
    ax.set_yticks(np.arange(0.8, 2.81, 0.4))
    ax.axhline(1.0, color="black", linewidth=0.9, linestyle="--", zorder=1)


def build_legend_handles() -> list[mlines.Line2D]:
    handles: list[mlines.Line2D] = []
    for prompt_length in PROMPT_LENGTH_ORDER:
        style = PROMPT_STYLES[prompt_length]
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
    return handles


def render_figure(traces: dict[int, SweepTrace], *, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
    draw_speedup_panel(ax, traces)

    fig.legend(
        handles=build_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=4,
        frameon=False,
        handletextpad=0.30,
        columnspacing=0.75,
        handlelength=1.35,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(left=0.16, right=0.995, bottom=0.24, top=0.74)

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
    traces = load_prompt_length_traces(args.sweep_root)
    pdf_path, png_path = render_figure(traces, output_dir=args.output_dir)

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
