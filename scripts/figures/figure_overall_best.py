#!/usr/bin/env python3
"""
Draw the section 5.1 overall-results figure.

For each model family, the script scans the refreshed current-workload PPA
bucket, selects the single operating point with the highest projected
throughput, and compares it against:
- the measured GPU baseline stored in the separate baseline directory
- the projected ResSpec non-speculative K=0 baseline from the same sweep payload
- the calibrated X-Former decoder extension

The left panel reports throughput. The right panel reports tokens/J for the
same throughput-selected checkpoint instead of re-optimizing for energy. The
calibrated X-Former decoder extension is latency-only, so it is omitted from the
tokens/J panel.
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
FONT_SIZE_GENERAL = 8.0
FONT_SIZE_LABEL = 9.2
FONT_SIZE_TICK = 8.0
FONT_SIZE_LEGEND = 7.8
FONT_SIZE_PANEL = 8.5

AXES_LINEWIDTH = 1.5
BAR_EDGE_WIDTH = 1.1
BAR_FACECOLOR = "white"
BAR_EDGECOLOR = "black"
HATCH_LINEWIDTH = 0.8

GRID_MAJOR_STYLE = "--"
GRID_MAJOR_COLOR = "grey"
GRID_MAJOR_ALPHA = 0.65
TICK_DIRECTION = "in"
TICK_LENGTH_MAJOR = 3.9
TICK_ON_TOP = True
TICK_ON_RIGHT = True

FIG_SIZE = (3.35, 1.92)
OUTPUT_BASENAME = "fig_overall_best"

MODEL_ORDER = ["qwen0p6b", "llama3p2_1b", "qwen3_1p7b"]
MODEL_LABELS = {
    "qwen0p6b": "Q0.6B",
    "llama3p2_1b": "L1B",
    "qwen3_1p7b": "Q1.7B",
}

SERIES_ORDER = ["gpu", "k0", "xformer", "best"]
SERIES_STYLES = {
    "gpu": {"label": "GPU baseline", "hatch": "---", "hatch_color": "#7F7F7F"},
    "k0": {"label": "ResSpec K=0", "hatch": "///", "hatch_color": "#FFC000"},
    "xformer": {
        "label": "X-Former",
        "hatch": "xxx",
        "hatch_color": "#4472C4",
    },
    "best": {"label": "ResSpec best", "hatch": "\\\\\\", "hatch_color": "#00B050"},
}

BAR_WIDTH = 0.16
GROUP_SPACING = 0.96

SWEEP_PATTERN = re.compile(
    r"^k_sweep_(?P<model>.+?)_draftdelta_(?:approx|exact|predexact)adc(?P<bits>\d+)"
    r"_verify\d+_draftdac\d+_k\d+to\d+_s\d+(?:_rerun)?\.json$"
)


@dataclass(frozen=True)
class OverallRow:
    model_id: str
    model_label: str
    best_file: str
    best_adc_bits: int
    best_k: int
    best_throughput_tokens_per_s: float
    best_tokens_per_joule: float
    baseline_throughput_tokens_per_s: float
    baseline_tokens_per_joule: float
    gpu_throughput_tokens_per_s: float
    gpu_tokens_per_joule: float
    xformer_throughput_tokens_per_s: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the section 5.1 overall-results figure."
    )
    parser.add_argument(
        "--sweep-root",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "current_workload_ppa_L64_T32",
        help="Directory containing refreshed current-workload PPA JSON files.",
    )
    parser.add_argument(
        "--gpu-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "GPU_baseline",
        help="Directory containing the GPU baseline JSON files.",
    )
    parser.add_argument(
        "--xformer-root",
        type=Path,
        default=Path(__file__).resolve().parent
        / "data"
        / "xformer_stage_decoder_calibrated"
        / "decoder_stage_level_l64",
        help="Directory containing calibrated X-Former decoder-extension reports.",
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


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_sweep_filename(path: Path) -> tuple[str, int]:
    match = SWEEP_PATTERN.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognized sweep filename format: {path.name}")
    return match.group("model"), int(match.group("bits"))


def load_gpu_metrics(gpu_root: Path, model_id: str) -> tuple[float, float]:
    gpu_matches = sorted(gpu_root.glob(f"baseline_target_only_{model_id}_*.json"))
    if len(gpu_matches) != 1:
        raise ValueError(
            f"Expected one GPU baseline for {model_id}, found {len(gpu_matches)} in {gpu_root}"
        )
    gpu_summary = load_json(gpu_matches[0])["summary"]
    return (
        float(gpu_summary["tokens_per_sec_mean"]),
        float(gpu_summary["tokens_per_joule_mean"]),
    )


def load_xformer_metrics(xformer_root: Path, model_id: str) -> float:
    dir_names = {
        "qwen0p6b": "qwen3_0p6b",
        "llama3p2_1b": "llama3_2_1b",
        "qwen3_1p7b": "qwen3_1p7b",
    }
    path = xformer_root / dir_names[model_id] / "xformer_replica_report.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing X-Former decoder-extension report: {path}")

    payload = load_json(path)
    points = payload.get("points", [])
    l64_points = [
        point
        for point in points
        if point.get("workload_type") == "decoder"
        and int(point.get("context_length", -1)) == 64
        and int(point.get("decode_tokens", -1)) == 32
    ]
    if len(l64_points) != 1:
        raise ValueError(f"Expected one decoder L64/T32 point in {path}, found {len(l64_points)}")
    return float(l64_points[0]["metrics"]["tokens_per_s"])


def select_best_row_for_model(
    sweep_root: Path, gpu_root: Path, xformer_root: Path, model_id: str
) -> OverallRow:
    if not sweep_root.exists():
        raise FileNotFoundError(f"Missing sweep directory: {sweep_root}")

    best_candidate: dict[str, object] | None = None

    for path in sorted(sweep_root.glob("k_sweep_*.json")):
        parsed_model_id, adc_bits = parse_sweep_filename(path)
        if parsed_model_id != model_id:
            continue

        payload = load_json(path)
        best_entries = payload.get("best_by_prompt_length", [])
        if not best_entries:
            raise ValueError(f"Missing best_by_prompt_length content in {path}")

        best_throughput = best_entries[0]["best_throughput"]
        candidate = {
            "path": path,
            "adc_bits": adc_bits,
            "k": int(best_throughput["k"]),
            "throughput": float(best_throughput["speculative"]["throughput_tokens_per_s"]),
            "tokens_per_joule": float(best_throughput["speculative"]["tokens_per_joule"]),
            "baseline_throughput": float(best_throughput["baseline"]["throughput_tokens_per_s"]),
            "baseline_tokens_per_joule": float(best_throughput["baseline"]["tokens_per_joule"]),
        }

        if best_candidate is None or candidate["throughput"] > best_candidate["throughput"]:
            best_candidate = candidate

    if best_candidate is None:
        raise ValueError(f"No sweep points found for {model_id} in {sweep_root}")

    gpu_throughput, gpu_tokens_per_joule = load_gpu_metrics(gpu_root, model_id)
    xformer_throughput = load_xformer_metrics(xformer_root, model_id)

    return OverallRow(
        model_id=model_id,
        model_label=MODEL_LABELS[model_id],
        best_file=best_candidate["path"].name,
        best_adc_bits=int(best_candidate["adc_bits"]),
        best_k=int(best_candidate["k"]),
        best_throughput_tokens_per_s=float(best_candidate["throughput"]),
        best_tokens_per_joule=float(best_candidate["tokens_per_joule"]),
        baseline_throughput_tokens_per_s=float(best_candidate["baseline_throughput"]),
        baseline_tokens_per_joule=float(best_candidate["baseline_tokens_per_joule"]),
        gpu_throughput_tokens_per_s=gpu_throughput,
        gpu_tokens_per_joule=gpu_tokens_per_joule,
        xformer_throughput_tokens_per_s=xformer_throughput,
    )


def load_rows(sweep_root: Path, gpu_root: Path, xformer_root: Path) -> list[OverallRow]:
    rows = [
        select_best_row_for_model(sweep_root, gpu_root, xformer_root, model_id)
        for model_id in MODEL_ORDER
    ]
    return rows


def draw_series(
    ax: plt.Axes,
    positions: np.ndarray,
    values: np.ndarray,
    *,
    style_key: str,
) -> None:
    style = SERIES_STYLES[style_key]
    ax.bar(
        positions,
        values,
        BAR_WIDTH,
        facecolor=BAR_FACECOLOR,
        edgecolor="none",
        linewidth=0,
        zorder=1,
    )
    ax.bar(
        positions,
        values,
        BAR_WIDTH,
        facecolor="none",
        edgecolor=style["hatch_color"],
        linewidth=0,
        hatch=style["hatch"],
        zorder=2,
    )
    ax.bar(
        positions,
        values,
        BAR_WIDTH,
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
        pad=1.8,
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
        pad=1.8,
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
    ax.margins(x=0.05)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.045,
        0.92,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
    )


def build_xtick_labels(rows: list[OverallRow]) -> list[str]:
    return [f"{row.model_label}\nA{row.best_adc_bits},K{row.best_k}" for row in rows]


def draw_throughput_panel(ax: plt.Axes, rows: list[OverallRow], x_centers: np.ndarray) -> None:
    value_map = {
        "gpu": np.array([row.gpu_throughput_tokens_per_s for row in rows], dtype=float),
        "k0": np.array([row.baseline_throughput_tokens_per_s for row in rows], dtype=float),
        "xformer": np.array(
            [row.xformer_throughput_tokens_per_s for row in rows], dtype=float
        ),
        "best": np.array([row.best_throughput_tokens_per_s for row in rows], dtype=float),
    }

    offsets = np.array([-1.5 * BAR_WIDTH, -0.5 * BAR_WIDTH, 0.5 * BAR_WIDTH, 1.5 * BAR_WIDTH], dtype=float)
    for offset, style_key in zip(offsets, SERIES_ORDER):
        draw_series(ax, x_centers + offset, value_map[style_key], style_key=style_key)

    ax.set_yscale("log", base=10)
    style_axis(ax)
    add_panel_label(ax, "(a)")
    ax.set_ylabel("Tokens/s", labelpad=1.5)
    ax.yaxis.set_label_coords(-0.16, 0.5)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(build_xtick_labels(rows))
    ax.set_ylim(1.0, 100000.0)
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_yticklabels(["1", "10", "100", "1k", "10k", "100k"])

def draw_tokens_per_joule_panel(
    ax: plt.Axes, rows: list[OverallRow], x_centers: np.ndarray
) -> None:
    value_map = {
        "gpu": np.array([row.gpu_tokens_per_joule for row in rows], dtype=float),
        "k0": np.array([row.baseline_tokens_per_joule for row in rows], dtype=float),
        "best": np.array([row.best_tokens_per_joule for row in rows], dtype=float),
    }

    energy_series = ["gpu", "k0", "best"]
    offsets = np.array([-1.0 * BAR_WIDTH, 0.0, 1.0 * BAR_WIDTH], dtype=float)
    for offset, style_key in zip(offsets, energy_series):
        draw_series(ax, x_centers + offset, value_map[style_key], style_key=style_key)

    ax.set_yscale("log", base=10)
    style_axis(ax)
    add_panel_label(ax, "(b)")
    ax.yaxis.set_label_position("right")
    ax.set_ylabel("Tokens/J", rotation=270, labelpad=7.0)
    ax.yaxis.set_label_coords(1.12, 0.5)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(build_xtick_labels(rows))
    ax.set_ylim(0.09, 10000.0)
    ax.set_yticks([0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    ax.set_yticklabels(["0.1", "1", "10", "100", "1k", "10k"])


def build_legend_handles() -> list[mpatches.Patch]:
    handles: list[mpatches.Patch] = []
    for style_key in SERIES_ORDER:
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


def render_figure(rows: list[OverallRow], *, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    x_centers = np.arange(len(rows), dtype=float) * GROUP_SPACING
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE, sharex=False)

    draw_throughput_panel(axes[0], rows, x_centers)
    draw_tokens_per_joule_panel(axes[1], rows, x_centers)

    fig.legend(
        handles=build_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.865),
        ncol=4,
        frameon=False,
        handletextpad=0.28,
        columnspacing=0.42,
        handlelength=1.05,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(left=0.14, right=0.995, bottom=0.24, top=0.74, wspace=0.26)

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    return pdf_path, png_path


def print_summary(rows: list[OverallRow]) -> None:
    for row in rows:
        print(
            (
                f"{row.model_label}: best ADC{row.best_adc_bits}, K={row.best_k}, "
                f"thr={row.best_throughput_tokens_per_s:.2f} tok/s, "
                f"tok/J={row.best_tokens_per_joule:.2f}; "
                f"K=0 thr={row.baseline_throughput_tokens_per_s:.2f}, "
                f"tok/J={row.baseline_tokens_per_joule:.2f}; "
                f"X-Former thr={row.xformer_throughput_tokens_per_s:.2f}; "
                f"GPU thr={row.gpu_throughput_tokens_per_s:.2f}, "
                f"tok/J={row.gpu_tokens_per_joule:.4f}"
            )
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    configure_matplotlib()
    rows = load_rows(args.sweep_root, args.gpu_root, args.xformer_root)
    pdf_path, png_path = render_figure(rows, output_dir=args.output_dir)

    print_summary(rows)
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
