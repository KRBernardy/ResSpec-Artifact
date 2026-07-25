#!/usr/bin/env python3
"""
Draw panel (a) for the delta-readout motivation figure.

The plotting style follows the existing statistical figures in this repo:
- bold sans-serif labels
- boxed axes with top/right ticks
- dashed gray major grid
- compact legend above the plot

Input CSV (optional):
  absolute_mag_norm,delta_mag_norm

Each row should store one sampled absolute-response magnitude and the
corresponding inter-token delta magnitude, both normalized to the same full-scale
range and clipped to [0, 1].

With no input option, the script uses the checked-in measured decode statistics.
The deterministic illustrative distribution is available only through the
explicit ``--illustrative`` option.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# --- Figure style configuration ---
FONT_FAMILY = ["DejaVu Sans"]
FONT_SIZE_GENERAL = 12
FONT_SIZE_LABEL = 13
FONT_SIZE_TICK = 10
FONT_SIZE_LEGEND = 10
FONT_SIZE_ANNOTATION = 8
AXES_LINEWIDTH = 2.0

FIG_SIZE = (4.2, 1.48)
GRID_MAJOR_STYLE = "--"
GRID_MAJOR_COLOR = "grey"
GRID_MAJOR_ALPHA = 0.7
TICK_DIRECTION = "in"
TICK_LENGTH_MAJOR = 5
TICK_ON_TOP = True
TICK_ON_RIGHT = True

ABSOLUTE_COLOR = "#103674"
DELTA_COLOR = "#C00000"
ABSOLUTE_STYLE = "-"
DELTA_STYLE = "--"
LINE_WIDTH = 3.2
PERCENTILE_LINE_WIDTH = 1.8
PERCENTILE_TO_SHOW = 90

SAVE_BASENAME = "fig_delta_readout_panel_a"
DEFAULT_ZOOM_XMAX = 0.25
DEFAULT_INPUT_JSON = (
    Path(__file__).resolve().parent / "data" / "qwen0p6b_decode_stats.json"
)
CSV_COLUMNS = {
    "absolute": ("absolute_mag_norm", "absolute", "abs_mag_norm"),
    "delta": ("delta_mag_norm", "delta", "delta_mag"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the delta-readout motivation statistics panel."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional CSV containing absolute_mag_norm and delta_mag_norm columns.",
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help=(
            "JSON with precomputed CDF data and aggregate percentiles. "
            f"Defaults to {DEFAULT_INPUT_JSON}."
        ),
    )
    parser.add_argument(
        "--illustrative",
        action="store_true",
        help="Use the deterministic illustrative distribution instead of measurements.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "paper" / "figures",
        help="Directory used for the rendered PDF/PNG outputs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Seed used only with --illustrative.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4000,
        help="Number of samples to generate with --illustrative.",
    )
    parser.add_argument(
        "--zoom-xmax",
        type=float,
        default=DEFAULT_ZOOM_XMAX,
        help="Right edge of the x-axis zoom window.",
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


def generate_illustrative_data(seed: int, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Create deterministic placeholder statistics with the intended shape:
    absolute responses spread broadly over the full-scale range, while
    inter-token deltas cluster much closer to zero.
    """

    rng = np.random.default_rng(seed)

    absolute_mag = rng.beta(2.3, 2.0, size=num_samples)
    delta_mag = rng.beta(0.85, 7.0, size=num_samples)

    # Keep the top-end tail realistic but visibly narrower than the absolute case.
    absolute_mag = np.clip(absolute_mag, 0.0, 1.0)
    delta_mag = np.clip(delta_mag * 0.85, 0.0, 1.0)
    return absolute_mag, delta_mag


def resolve_column_name(available: tuple[str, ...], candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in available:
            return candidate
    raise ValueError(
        f"Missing expected CSV column. Looked for one of {candidates}, found {available}."
    )


def load_csv_data(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float, encoding=None)
    if raw.size == 0:
        raise ValueError(f"No rows found in CSV: {csv_path}")

    available_names = raw.dtype.names or ()
    absolute_key = resolve_column_name(available_names, CSV_COLUMNS["absolute"])
    delta_key = resolve_column_name(available_names, CSV_COLUMNS["delta"])

    absolute_mag = np.atleast_1d(raw[absolute_key]).astype(float)
    delta_mag = np.atleast_1d(raw[delta_key]).astype(float)

    valid_mask = np.isfinite(absolute_mag) & np.isfinite(delta_mag)
    absolute_mag = np.clip(absolute_mag[valid_mask], 0.0, 1.0)
    delta_mag = np.clip(delta_mag[valid_mask], 0.0, 1.0)

    if absolute_mag.size == 0:
        raise ValueError(f"No valid numeric rows found in CSV: {csv_path}")

    return absolute_mag, delta_mag


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(values)
    cumulative = np.linspace(0.0, 100.0, sorted_values.size, endpoint=True)
    return sorted_values, cumulative


def add_percentile_marker(ax: plt.Axes, x_value: float, color: str) -> None:
    ax.axvline(
        x_value,
        color=color,
        linestyle=":",
        linewidth=PERCENTILE_LINE_WIDTH,
        alpha=0.95,
        zorder=2,
    )


def load_json_cdf(json_path: Path) -> dict[str, object]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    cdf = payload["cdf"]
    aggregate = payload.get("aggregate", {})

    absolute_x = np.asarray(cdf["bin_centers"], dtype=float)
    absolute_y = np.asarray(cdf["absolute"], dtype=float) * 100.0
    delta_x = np.asarray(cdf["bin_centers"], dtype=float)
    delta_y = np.asarray(cdf["delta"], dtype=float) * 100.0

    return {
        "absolute_x": absolute_x,
        "absolute_y": absolute_y,
        "delta_x": delta_x,
        "delta_y": delta_y,
        "absolute_p": float(aggregate.get("p90_abs", np.nan)),
        "delta_p": float(aggregate.get("p90_delta", np.nan)),
        "absolute_p95": float(aggregate.get("p95_abs", np.nan)),
        "delta_p95": float(aggregate.get("p95_delta", np.nan)),
        "source_label": "",
    }


def draw_panel(
    output_dir: Path,
    data_source_label: str,
    zoom_xmax: float,
    *,
    absolute_mag: np.ndarray | None = None,
    delta_mag: np.ndarray | None = None,
    curve_bundle: dict[str, object] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if curve_bundle is not None:
        absolute_x = np.asarray(curve_bundle["absolute_x"], dtype=float)
        absolute_y = np.asarray(curve_bundle["absolute_y"], dtype=float)
        delta_x = np.asarray(curve_bundle["delta_x"], dtype=float)
        delta_y = np.asarray(curve_bundle["delta_y"], dtype=float)
        absolute_p = float(curve_bundle["absolute_p"])
        delta_p = float(curve_bundle["delta_p"])
        absolute_p95 = float(curve_bundle.get("absolute_p95", np.nan))
        delta_p95 = float(curve_bundle.get("delta_p95", np.nan))
    else:
        if absolute_mag is None or delta_mag is None:
            raise ValueError("Either raw arrays or a curve bundle must be provided.")
        absolute_x, absolute_y = empirical_cdf(absolute_mag)
        delta_x, delta_y = empirical_cdf(delta_mag)
        absolute_p = np.percentile(absolute_mag, PERCENTILE_TO_SHOW)
        delta_p = np.percentile(delta_mag, PERCENTILE_TO_SHOW)
        absolute_p95 = np.percentile(absolute_mag, 95)
        delta_p95 = np.percentile(delta_mag, 95)

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.plot(
        absolute_x,
        absolute_y,
        color=ABSOLUTE_COLOR,
        linestyle=ABSOLUTE_STYLE,
        linewidth=LINE_WIDTH,
        label=r"Absolute $|V_t|$",
        zorder=3,
    )
    ax.plot(
        delta_x,
        delta_y,
        color=DELTA_COLOR,
        linestyle=DELTA_STYLE,
        linewidth=LINE_WIDTH,
        label=r"Delta $|\Delta V_t|$",
        zorder=3,
    )

    if np.isfinite(absolute_p):
        add_percentile_marker(ax, absolute_p, ABSOLUTE_COLOR)
    if np.isfinite(delta_p):
        add_percentile_marker(ax, delta_p, DELTA_COLOR)

    x_max = float(zoom_xmax)
    if np.isfinite(absolute_p95) or np.isfinite(delta_p95):
        auto_focus = max(absolute_p95, delta_p95)
        if np.isfinite(auto_focus):
            x_max = max(x_max, np.ceil(auto_focus / 0.05) * 0.05)
    x_max = min(max(x_max, 0.12), 1.0)

    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks(np.linspace(0.0, x_max, 6))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Normalized Magnitude")
    ax.set_ylabel("CDF (%)", fontweight="bold")

    ax.tick_params(
        axis="x",
        which="major",
        direction=TICK_DIRECTION,
        length=TICK_LENGTH_MAJOR,
        top=TICK_ON_TOP,
        bottom=True,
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

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=2,
        frameon=False,
        handlelength=2.0,
        columnspacing=0.9,
        handletextpad=0.5,
    )

    if data_source_label:
        ax.text(
            0.015,
            0.94,
            data_source_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=FONT_SIZE_ANNOTATION,
        )

    if np.isfinite(delta_p):
        ax.text(
            delta_p,
            92.0,
            "delta",
            color=DELTA_COLOR,
            fontsize=FONT_SIZE_ANNOTATION - 1,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.15),
        )
    if np.isfinite(absolute_p):
        ax.text(
            absolute_p,
            84.0,
            "abs",
            color=ABSOLUTE_COLOR,
            fontsize=FONT_SIZE_ANNOTATION - 1,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.15),
        )

    fig.subplots_adjust(left=0.17, right=0.995, bottom=0.44, top=0.82)

    pdf_path = output_dir / f"{SAVE_BASENAME}.pdf"
    png_path = output_dir / f"{SAVE_BASENAME}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved panel PDF to: {pdf_path}")
    print(f"Saved panel PNG to: {png_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    configure_matplotlib()

    if args.input_csv is not None and args.input_json is not None:
        raise ValueError("Use either --input-csv or --input-json, not both.")
    if args.illustrative and (args.input_csv is not None or args.input_json is not None):
        raise ValueError("--illustrative cannot be combined with an input file.")

    if args.input_csv is None and args.input_json is None and not args.illustrative:
        args.input_json = DEFAULT_INPUT_JSON

    if args.input_json is not None:
        curve_bundle = load_json_cdf(args.input_json)
        data_source_label = str(curve_bundle["source_label"])
        draw_panel(
            output_dir=args.output_dir,
            data_source_label=data_source_label,
            zoom_xmax=args.zoom_xmax,
            curve_bundle=curve_bundle,
        )
        return

    if args.input_csv is not None:
        absolute_mag, delta_mag = load_csv_data(args.input_csv)
        data_source_label = "Measured statistics"
    elif args.illustrative:
        absolute_mag, delta_mag = generate_illustrative_data(
            seed=args.seed,
            num_samples=args.num_samples,
        )
        data_source_label = "Illustrative layout only"
    else:
        raise AssertionError("No delta-readout data source selected")

    draw_panel(
        output_dir=args.output_dir,
        data_source_label=data_source_label,
        zoom_xmax=args.zoom_xmax,
        absolute_mag=absolute_mag,
        delta_mag=delta_mag,
    )


if __name__ == "__main__":
    main()
