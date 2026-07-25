#!/usr/bin/env python3
"""
Draw the introduction roofline motivation figure.

The figure starts from the classic GPU roofline, then overlays a qualitative
ReRAM CIM ceiling for analog array evaluation, ADC, and peripheral readout.
The goal is to show why speculative decoding naturally helps GPUs by increasing
arithmetic intensity, while naive speculative verification on ReRAM CIM remains
limited by readout/peripheral exposure.
"""

from __future__ import annotations

import argparse
import html
import math
from dataclasses import dataclass
from pathlib import Path


OUTPUT_BASENAME = "fig_intro_roofline"
WIDTH = 510
HEIGHT = 305

MARGIN_LEFT = 63
MARGIN_RIGHT = 18
MARGIN_TOP = 18
MARGIN_BOTTOM = 57

FONT_FAMILY = "DejaVu Sans, sans-serif"
STROKE = "#202020"
GRID = "#D6D6D6"

GPU_MEMORY_COLOR = "#C05A21"
GPU_COMPUTE_COLOR = "#255F99"
GPU_POINT_COLOR = "#1B6E3C"
CIM_COLOR = "#6E4AA8"
CIM_POINT_COLOR = "#593A8F"
RESSPEC_COLOR = "#0D7C86"
POINT_EDGE = "white"

X_MIN = 0.1
X_MAX = 1000.0
Y_MIN = 0.1
Y_MAX = 1000.0

# Representative A100 80GB PCIe dense FP16 Tensor Core roof.
PEAK_TFLOPS = 312.0
HBM_TB_PER_S = 1.935
RIDGE_FLOP_PER_BYTE = PEAK_TFLOPS / HBM_TB_PER_S

# Schematic CIM ceilings. They are deliberately qualitative, so the figure does
# not imply measured ResSpec TFLOP/s values.
CIM_READOUT_ROOF = 58.0
RESSPEC_EFFECTIVE_ROOF = 118.0


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    label: str
    dx: float
    dy: float
    color: str
    anchor: str = "start"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the GPU plus ReRAM CIM roofline motivation figure."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "paper" / "figures",
        help="Directory for the rendered SVG output.",
    )
    return parser


def log_pos(value: float, min_value: float, max_value: float, lo: float, hi: float) -> float:
    log_min = math.log10(min_value)
    log_max = math.log10(max_value)
    return lo + (math.log10(value) - log_min) / (log_max - log_min) * (hi - lo)


def sx(x: float) -> float:
    return log_pos(x, X_MIN, X_MAX, MARGIN_LEFT, WIDTH - MARGIN_RIGHT)


def sy(y: float) -> float:
    return log_pos(y, Y_MIN, Y_MAX, HEIGHT - MARGIN_BOTTOM, MARGIN_TOP)


def fmt(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 10.5,
    weight: str = "400",
    anchor: str = "start",
    fill: str = STROKE,
    rotate: float | None = None,
) -> str:
    transform = f' transform="rotate({rotate} {fmt(x)} {fmt(y)})"' if rotate else ""
    escaped = html.escape(content)
    return (
        f'<text x="{fmt(x)}" y="{fmt(y)}" font-family="{FONT_FAMILY}" '
        f'font-size="{fmt(size)}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="{fill}"{transform}>{escaped}</text>'
    )


def multiline_text(
    x: float,
    y: float,
    lines: list[str],
    *,
    size: float = 9.0,
    weight_first: str = "700",
    anchor: str = "start",
    fill: str = STROKE,
    line_height: float = 10.5,
) -> list[str]:
    out = []
    for idx, line in enumerate(lines):
        out.append(
            text(
                x,
                y + idx * line_height,
                line,
                size=size,
                weight=weight_first if idx == 0 else "400",
                anchor=anchor,
                fill=fill,
            )
        )
    return out


def roofline_y(x: float) -> float:
    return min(PEAK_TFLOPS, HBM_TB_PER_S * x)


def path(points: list[tuple[float, float]]) -> str:
    commands = []
    for idx, (x, y) in enumerate(points):
        op = "M" if idx == 0 else "L"
        commands.append(f"{op}{fmt(sx(x))},{fmt(sy(y))}")
    return " ".join(commands)


def logspace(start: float, stop: float, count: int) -> list[float]:
    log_start = math.log10(start)
    log_stop = math.log10(stop)
    return [
        10 ** (log_start + (log_stop - log_start) * idx / (count - 1))
        for idx in range(count)
    ]


def marker(cx: float, cy: float, color: str, radius: float = 4.0) -> str:
    return (
        f'<circle cx="{fmt(sx(cx))}" cy="{fmt(sy(cy))}" r="{fmt(radius)}" '
        f'fill="{color}" stroke="{POINT_EDGE}" stroke-width="1.2"/>'
    )


def arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str,
    marker_id: str,
    *,
    width: float = 1.8,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{fmt(sx(x1))}" y1="{fmt(sy(y1))}" x2="{fmt(sx(x2))}" '
        f'y2="{fmt(sy(y2))}" stroke="{color}" stroke-width="{fmt(width)}" '
        f'stroke-linecap="round" marker-end="url(#{marker_id})"{dash_attr}/>'
    )


def label_point(point: Point) -> list[str]:
    px = sx(point.x)
    py = sy(point.y)
    lx = px + point.dx
    ly = py + point.dy
    items = [
        f'<line x1="{fmt(px)}" y1="{fmt(py)}" x2="{fmt(lx)}" y2="{fmt(ly - 5)}" '
        f'stroke="{point.color}" stroke-width="0.9"/>'
    ]
    items.extend(
        multiline_text(
            lx,
            ly,
            point.label.split("\\n"),
            size=8.6,
            anchor=point.anchor,
            fill=point.color,
            line_height=10,
        )
    )
    return items


def render_svg() -> str:
    plot_left = MARGIN_LEFT
    plot_right = WIDTH - MARGIN_RIGHT
    plot_top = MARGIN_TOP
    plot_bottom = HEIGHT - MARGIN_BOTTOM

    memory_roof = [(x, HBM_TB_PER_S * x) for x in logspace(X_MIN, RIDGE_FLOP_PER_BYTE, 80)]
    compute_roof = [(RIDGE_FLOP_PER_BYTE, PEAK_TFLOPS), (X_MAX, PEAK_TFLOPS)]

    gpu_decode = Point(
        1.0,
        roofline_y(1.0),
        "GPU decode\\nHBM-bound",
        12,
        2,
        GPU_POINT_COLOR,
    )
    gpu_verify = Point(
        30.0,
        roofline_y(30.0),
        "GPU spec verify\\nhigher reuse",
        -18,
        -31,
        GPU_POINT_COLOR,
        "end",
    )
    cim_decode = Point(
        8.0,
        42.0,
        "CIM decode\\nweights in array",
        -16,
        34,
        CIM_POINT_COLOR,
        "end",
    )
    cim_naive_spec = Point(
        85.0,
        51.0,
        "naive CIM\\nspeculation",
        12,
        39,
        CIM_POINT_COLOR,
    )
    resspec = Point(
        120.0,
        110.0,
        "ResSpec\\namortized readout",
        12,
        -18,
        RESSPEC_COLOR,
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        "<defs>",
        '<marker id="arrow-gpu" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">',
        f'<path d="M0,0 L7,3.5 L0,7 Z" fill="{GPU_POINT_COLOR}"/>',
        "</marker>",
        '<marker id="arrow-cim" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">',
        f'<path d="M0,0 L7,3.5 L0,7 Z" fill="{CIM_POINT_COLOR}"/>',
        "</marker>",
        '<marker id="arrow-resspec" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">',
        f'<path d="M0,0 L7,3.5 L0,7 Z" fill="{RESSPEC_COLOR}"/>',
        "</marker>",
        "</defs>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<rect x="{fmt(plot_left)}" y="{fmt(plot_top)}" width="{fmt(plot_right - plot_left)}" '
        f'height="{fmt(plot_bottom - plot_top)}" fill="white"/>',
    ]

    # GPU memory-bound and compute-bound regions.
    lines.append(
        f'<rect x="{fmt(plot_left)}" y="{fmt(plot_top)}" '
        f'width="{fmt(sx(RIDGE_FLOP_PER_BYTE) - plot_left)}" '
        f'height="{fmt(plot_bottom - plot_top)}" fill="#FFF1E7" opacity="0.72"/>'
    )
    lines.append(
        f'<rect x="{fmt(sx(RIDGE_FLOP_PER_BYTE))}" y="{fmt(plot_top)}" '
        f'width="{fmt(plot_right - sx(RIDGE_FLOP_PER_BYTE))}" '
        f'height="{fmt(plot_bottom - plot_top)}" fill="#EAF2FB" opacity="0.72"/>'
    )

    # Grid and ticks.
    x_ticks = [0.1, 1, 10, 100, 1000]
    y_ticks = [0.1, 1, 10, 100, 1000]
    for x in x_ticks:
        lines.append(
            f'<line x1="{fmt(sx(x))}" y1="{fmt(plot_top)}" x2="{fmt(sx(x))}" '
            f'y2="{fmt(plot_bottom)}" stroke="{GRID}" stroke-width="0.7" stroke-dasharray="3 4"/>'
        )
        label = "0.1" if x < 1 else f"{int(x)}"
        lines.append(text(sx(x), plot_bottom + 17, label, size=8.8, anchor="middle"))
    for y in y_ticks:
        lines.append(
            f'<line x1="{fmt(plot_left)}" y1="{fmt(sy(y))}" x2="{fmt(plot_right)}" '
            f'y2="{fmt(sy(y))}" stroke="{GRID}" stroke-width="0.7" stroke-dasharray="3 4"/>'
        )
        label = "0.1" if y < 1 else f"{int(y)}"
        lines.append(text(plot_left - 8, sy(y) + 4, label, size=8.8, anchor="end"))

    # Axes.
    lines.append(
        f'<line x1="{fmt(plot_left)}" y1="{fmt(plot_bottom)}" x2="{fmt(plot_right)}" '
        f'y2="{fmt(plot_bottom)}" stroke="{STROKE}" stroke-width="1.25"/>'
    )
    lines.append(
        f'<line x1="{fmt(plot_left)}" y1="{fmt(plot_bottom)}" x2="{fmt(plot_left)}" '
        f'y2="{fmt(plot_top)}" stroke="{STROKE}" stroke-width="1.25"/>'
    )
    lines.append(
        '<path d="M497,248 l-7,-4 v8 z" fill="#202020"/>'
        '<path d="M63,11 l-4,7 h8 z" fill="#202020"/>'
    )

    # GPU roofline.
    lines.append(
        f'<path d="{path(memory_roof)}" fill="none" stroke="{GPU_MEMORY_COLOR}" '
        'stroke-width="3.0" stroke-linecap="round"/>'
    )
    lines.append(
        f'<path d="{path(compute_roof)}" fill="none" stroke="{GPU_COMPUTE_COLOR}" '
        'stroke-width="3.0" stroke-linecap="round"/>'
    )
    lines.append(
        f'<line x1="{fmt(sx(RIDGE_FLOP_PER_BYTE))}" y1="{fmt(plot_top)}" '
        f'x2="{fmt(sx(RIDGE_FLOP_PER_BYTE))}" y2="{fmt(plot_bottom)}" '
        'stroke="#666666" stroke-width="0.9" stroke-dasharray="4 4"/>'
    )

    # ReRAM CIM readout/peripheral ceilings.
    lines.append(
        f'<line x1="{fmt(sx(0.7))}" y1="{fmt(sy(CIM_READOUT_ROOF))}" '
        f'x2="{fmt(sx(700))}" y2="{fmt(sy(CIM_READOUT_ROOF))}" '
        f'stroke="{CIM_COLOR}" stroke-width="2.6" stroke-dasharray="6 4" stroke-linecap="round"/>'
    )
    lines.append(
        f'<line x1="{fmt(sx(18))}" y1="{fmt(sy(RESSPEC_EFFECTIVE_ROOF))}" '
        f'x2="{fmt(sx(700))}" y2="{fmt(sy(RESSPEC_EFFECTIVE_ROOF))}" '
        f'stroke="{RESSPEC_COLOR}" stroke-width="2.2" stroke-dasharray="3 3" stroke-linecap="round"/>'
    )

    # Movement arrows.
    lines.append(arrow(gpu_decode.x, gpu_decode.y, gpu_verify.x, gpu_verify.y, GPU_POINT_COLOR, "arrow-gpu"))
    lines.append(
        arrow(
            cim_decode.x,
            cim_decode.y,
            cim_naive_spec.x,
            cim_naive_spec.y,
            CIM_POINT_COLOR,
            "arrow-cim",
            dash="4 3",
        )
    )
    lines.append(arrow(cim_naive_spec.x, cim_naive_spec.y, resspec.x, resspec.y, RESSPEC_COLOR, "arrow-resspec"))

    # Points and labels.
    for point in [gpu_decode, gpu_verify, cim_decode, cim_naive_spec, resspec]:
        lines.append(marker(point.x, point.y, point.color))
        lines.extend(label_point(point))

    # Labels and annotations.
    lines.append(text(WIDTH / 2, HEIGHT - 15, "Arithmetic intensity / effective reuse", size=10.8, anchor="middle"))
    lines.append(
        text(
            17,
            HEIGHT / 2 + 26,
            "Attainable throughput",
            size=10.8,
            anchor="middle",
            rotate=-90,
        )
    )
    lines.append(text(sx(0.52), sy(22), "GPU memory-bound", size=9.4, weight="700", fill=GPU_MEMORY_COLOR))
    lines.append(
        text(
            plot_right - 6,
            sy(PEAK_TFLOPS) - 12,
            "GPU compute roof",
            size=8.7,
            anchor="end",
            fill=GPU_COMPUTE_COLOR,
        )
    )
    lines.append(
        text(
            sx(RIDGE_FLOP_PER_BYTE) + 5,
            plot_bottom - 7,
            f"ridge ~{RIDGE_FLOP_PER_BYTE:.0f} FLOP/B",
            size=8.0,
            fill="#555555",
        )
    )
    lines.append(
        text(
            sx(680),
            sy(CIM_READOUT_ROOF) - 6,
            "CIM ADC/peripheral roof",
            size=8.7,
            anchor="end",
            fill=CIM_COLOR,
        )
    )

    # Border.
    lines.append(
        f'<rect x="{fmt(plot_left)}" y="{fmt(plot_top)}" width="{fmt(plot_right - plot_left)}" '
        f'height="{fmt(plot_bottom - plot_top)}" fill="none" stroke="{STROKE}" stroke-width="0.9"/>'
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = args.output_dir / f"{OUTPUT_BASENAME}.svg"
    svg_path.write_text(render_svg(), encoding="utf-8")

    print(f"Saved SVG: {svg_path}")
    print(
        "A100 roofline: "
        f"peak={PEAK_TFLOPS:.0f} TFLOP/s, "
        f"HBM={HBM_TB_PER_S:.3f} TB/s, "
        f"ridge={RIDGE_FLOP_PER_BYTE:.1f} FLOP/byte."
    )


if __name__ == "__main__":
    main()
