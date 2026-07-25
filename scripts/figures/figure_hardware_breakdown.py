#!/usr/bin/env python3
"""
Draw the section 5.6 hardware breakdown figure.

The figure uses one normalized panel with several stacked bars:
- latency: burst phase split, draft-token component split, verify-token component split,
  plus stage-level Td/Tv/Tp timing bars
- energy: total, dynamic, and leakage burst breakdowns
- area: on-chip area breakdown

The visual treatment follows the repo's existing statistic-reference style:
- white bars with colored hatches and black outlines
- boxed axes with top/right ticks
- dashed gray y-grid
- ACM-friendly PDF/PNG outputs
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
FONT_SIZE_LEGEND = 5.8
FONT_SIZE_PANEL = 7.5

AXES_LINEWIDTH = 1.4
BAR_WIDTH = 0.42
BAR_EDGE_WIDTH = 1.05
BAR_FACECOLOR = "white"
BAR_EDGECOLOR = "black"
HATCH_LINEWIDTH = 0.75

GRID_MAJOR_STYLE = "--"
GRID_MAJOR_COLOR = "grey"
GRID_MAJOR_ALPHA = 0.65
TICK_DIRECTION = "in"
TICK_LENGTH_MAJOR = 3.5
TICK_ON_TOP = True
TICK_ON_RIGHT = True

FIG_SIZE = (7.8, 2.62)
OUTPUT_BASENAME = "fig_hardware_breakdown"

LATENCY_STYLES = {
    "Draft phase": {"hatch": "///", "hatch_color": "#103674"},
    "Verify phase": {"hatch": "\\\\\\", "hatch_color": "#C00000"},
    "QKV": {"hatch": "xx", "hatch_color": "#FFC000"},
    "WO": {"hatch": "|||", "hatch_color": "#00B050"},
    "FFN": {"hatch": "---", "hatch_color": "#7030A0"},
    "Attn matmul": {"hatch": "++", "hatch_color": "#0070C0"},
    "Softmax": {"hatch": "oo", "hatch_color": "#ED7D31"},
    "Elementwise": {"hatch": "..", "hatch_color": "#A5A5A5"},
    "KV + misc.": {"hatch": "**", "hatch_color": "#7F6000"},
}

COMPONENT_STYLES = {
    "Arrays": {"hatch": "///", "hatch_color": "#103674"},
    "DAC": {"hatch": "\\\\\\", "hatch_color": "#C00000"},
    "Draft ADC": {"hatch": "xx", "hatch_color": "#FFC000"},
    "Verify ADC": {"hatch": "|||", "hatch_color": "#7030A0"},
    "Attention": {"hatch": "---", "hatch_color": "#00B050"},
    "Memory": {"hatch": "++", "hatch_color": "#0070C0"},
    "Data move": {"hatch": "oo", "hatch_color": "#ED7D31"},
    "Adder": {"hatch": "**", "hatch_color": "#C55A11"},
    "I/O regs": {"hatch": "--", "hatch_color": "#7F7F7F"},
    "Other": {"hatch": "..", "hatch_color": "#7F6000"},
}

LATENCY_PHASE_ORDER = ["Draft phase", "Verify phase"]
LATENCY_STAGE_ORDER = [
    "QKV",
    "WO",
    "FFN",
    "Attn matmul",
    "Softmax",
    "Elementwise",
    "KV + misc.",
]
LATENCY_COMPONENT_ORDER = [
    "Arrays",
    "DAC",
    "Draft ADC",
    "Verify ADC",
    "Attention",
    "Memory",
    "Data move",
    "Other",
]
COMPONENT_ORDER = [
    "Arrays",
    "DAC",
    "Draft ADC",
    "Verify ADC",
    "Attention",
    "Memory",
    "Data move",
    "Other",
]
ANALOG_ORDER = [
    "Arrays",
    "DAC",
    "Draft ADC",
    "Verify ADC",
    "Adder",
    "I/O regs",
]

LATENCY_STAGE_GROUPS = {
    "qkv_latency_ns": "QKV",
    "wo_latency_ns": "WO",
    "ffn_latency_ns": "FFN",
    "qk_latency_ns": "Attn matmul",
    "pv_latency_ns": "Attn matmul",
    "softmax_latency_ns": "Softmax",
    "elementwise_latency_ns": "Elementwise",
    "kv_cache_latency_ns": "KV + misc.",
    "buffers_add_latency_ns": "KV + misc.",
    "control_latency_ns": "KV + misc.",
}

STAGE_LATENCY_GROUPS = {
    "qkv": "QKV",
    "wo": "WO",
    "ffn": "FFN",
    "attention_matmul": "Attn matmul",
    "softmax": "Softmax",
    "elementwise": "Elementwise",
    "kv_misc": "KV + misc.",
}

LATENCY_COMPONENT_GROUPS = {
    "arrays_latency_ns": "Arrays",
    "dac_latency_ns": "DAC",
    "adc_draft_latency_ns": "Draft ADC",
    "adc_residual_latency_ns": "Verify ADC",
    "attention_engine_latency_ns": "Attention",
    "sram_latency_ns": "Memory",
    "hbm_latency_ns": "Memory",
    "fabric_latency_ns": "Data move",
    "buffers_add_latency_ns": "Data move",
    "softmax_unit_latency_ns": "Other",
    "elementwise_unit_latency_ns": "Other",
    "control_latency_ns": "Other",
}

COMPONENT_GROUPS = {
    "arrays_energy_pj": "Arrays",
    "arrays_mm2": "Arrays",
    "dac_energy_pj": "DAC",
    "dac_mm2": "DAC",
    "adc_draft_energy_pj": "Draft ADC",
    "adc_draft_mm2": "Draft ADC",
    "adc_residual_energy_pj": "Verify ADC",
    "adc_residual_mm2": "Verify ADC",
    "attention_cim_sram_energy_pj": "Attention",
    "attention_engine_energy_pj": "Attention",
    "attention_cim_sram_mm2": "Attention",
    "attention_cim_mac_mm2": "Attention",
    "hbm_energy_pj": "Memory",
    "kv_cache_energy_pj": "Memory",
    "sram_energy_pj": "Memory",
    "sram_mm2": "Memory",
    "buffers_add_energy_pj": "Data move",
    "fabric_energy_pj": "Data move",
    "fabric_mm2": "Data move",
    "input_registers_energy_pj": "Data move",
    "input_registers_mm2": "Data move",
    "output_registers_energy_pj": "Data move",
    "output_registers_mm2": "Data move",
    "control_energy_pj": "Other",
    "digital_overhead_mm2": "Other",
    "elementwise_unit_energy_pj": "Other",
    "mux_energy_pj": "Other",
    "snh_energy_pj": "Other",
    "snh_mm2": "Other",
    "softmax_unit_energy_pj": "Other",
    "tia_energy_pj": "Other",
}

ENERGY_COMPONENT_GROUPS = {
    "arrays": "Arrays",
    "dac": "DAC",
    "adc_draft": "Draft ADC",
    "adc_residual": "Verify ADC",
    "attention_cim_sram": "Attention",
    "attention_engine": "Attention",
    "hbm": "Memory",
    "kv_cache": "Memory",
    "sram": "Memory",
    "buffers_add": "Data move",
    "fabric": "Data move",
    "input_registers": "Data move",
    "output_registers": "Data move",
    "control": "Other",
    "elementwise_unit": "Other",
    "mux": "Other",
    "snh": "Other",
    "softmax_unit": "Other",
    "tia": "Other",
}
ANALOG_COMPONENT_GROUPS = {
    "arrays": "Arrays",
    "dac": "DAC",
    "adc_draft": "Draft ADC",
    "adc_residual": "Verify ADC",
    "buffers_add": "Adder",
    "input_registers": "I/O regs",
    "output_registers": "I/O regs",
}


def find_latest_data_file(pattern: str) -> Path:
    data_dir = Path(__file__).resolve().parent / "data"
    matches = sorted(data_dir.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"No data files match pattern: {pattern}")
    return matches[-1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw the section 5.6 hardware breakdown figure."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=find_latest_data_file("qwen3_1p7b_hyflexpim_6_10_k8_breakdown_tidy*.csv"),
        help="Tidy hardware breakdown CSV.",
    )
    parser.add_argument(
        "--energy-csv",
        type=Path,
        default=find_latest_data_file(
            "qwen3_1p7b_hyflexpim_6_10_k8_total_energy_components*.csv"
        ),
        help="Component-level total/dynamic/leakage energy CSV.",
    )
    parser.add_argument(
        "--stage-csv",
        type=Path,
        default=find_latest_data_file(
            "qwen3_1p7b_hyflexpim_6_10_k8_stage_latency*.csv"
        ),
        help="Stage-level Td/Tv/Tp latency CSV.",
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


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No data rows found in {csv_path}")
    return rows


def load_energy_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No energy rows found in {csv_path}")
    return rows


def load_stage_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No stage rows found in {csv_path}")
    return rows


def get_breakdown_map(
    rows: list[dict[str, str]], scope: str, breakdown_level: str
) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in rows:
        if row["scope"] != scope or row["breakdown_level"] != breakdown_level:
            continue
        values[row["category"]] = float(row["share_pct"])
    if not values:
        raise ValueError(f"Missing breakdown rows for scope={scope}, level={breakdown_level}")
    return values


def group_map(
    values: dict[str, float], group_lookup: dict[str, str], order: list[str]
) -> dict[str, float]:
    grouped = {label: 0.0 for label in order}
    leftovers: list[str] = []
    for key, value in values.items():
        label = group_lookup.get(key)
        if label is None:
            leftovers.append(key)
            continue
        grouped[label] += value
    if leftovers:
        missing = ", ".join(sorted(leftovers))
        raise ValueError(f"Missing group mapping for categories: {missing}")
    return grouped


def representative_k_source(rows: list[dict[str, str]]) -> int:
    values = {
        int(float(row["k_source"]))
        for row in rows
        if row.get("k_source") not in (None, "")
    }
    if not values:
        raise ValueError("Missing k_source in hardware breakdown rows")
    if len(values) != 1:
        raise ValueError(f"Expected one k_source value, found {sorted(values)}")
    k_source = values.pop()
    if k_source <= 0:
        raise ValueError(f"k_source must be positive, found {k_source}")
    return k_source


def stage_scope_values(
    rows: list[dict[str, str]], scope: str, *, latency_scale: float = 1.0
) -> tuple[dict[str, float], float]:
    grouped = {label: 0.0 for label in LATENCY_STAGE_ORDER}
    total_latency_us = 0.0
    leftovers: list[str] = []

    for row in rows:
        if row["scope"] != scope:
            continue
        stage = row["stage"]
        label = STAGE_LATENCY_GROUPS.get(stage)
        if label is None:
            leftovers.append(stage)
            continue
        grouped[label] += float(row["share_pct"])
        total_latency_us += float(row["latency_us"]) * latency_scale

    if leftovers:
        missing = ", ".join(sorted(set(leftovers)))
        raise ValueError(f"Missing stage latency mapping for stages: {missing}")
    if total_latency_us <= 0.0:
        raise ValueError(f"Missing stage latency rows for scope={scope}")
    return grouped, total_latency_us


def scope_stage_latency_us(rows: list[dict[str, str]], scope: str, stage: str) -> float:
    matches = [
        float(row["latency_us"])
        for row in rows
        if row["scope"] == scope and row["stage"] == stage
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one latency row for scope={scope}, stage={stage}; found {len(matches)}"
        )
    return matches[0]


def format_latency_us(value: float) -> str:
    if value >= 100.0:
        return f"{value:.0f} us"
    if value >= 10.0:
        return f"{value:.1f} us"
    return f"{value:.2f} us"


def build_latency_bars(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    phase_raw = get_breakdown_map(rows, "effective_burst", "phase")
    draft_raw = get_breakdown_map(rows, "one_draft_token", "component")
    verify_raw = get_breakdown_map(rows, "one_verify_drafted_token", "component")

    phase_values = {
        "Draft phase": phase_raw["draft_stage"],
        "Verify phase": phase_raw["verify_stage"],
    }
    draft_values = group_map(
        draft_raw, LATENCY_COMPONENT_GROUPS, LATENCY_COMPONENT_ORDER
    )
    verify_values = group_map(
        verify_raw, LATENCY_COMPONENT_GROUPS, LATENCY_COMPONENT_ORDER
    )

    return [
        {
            "label": "Phase\nsplit",
            "values": phase_values,
            "order": LATENCY_PHASE_ORDER,
            "styles": LATENCY_STYLES,
        },
        {
            "label": "Draft\ntoken",
            "values": draft_values,
            "order": LATENCY_COMPONENT_ORDER,
            "styles": COMPONENT_STYLES,
        },
        {
            "label": "Verify\ntoken",
            "values": verify_values,
            "order": LATENCY_COMPONENT_ORDER,
            "styles": COMPONENT_STYLES,
        },
    ]


def build_stage_latency_bars(
    rows: list[dict[str, str]], *, k_source: int
) -> list[dict[str, object]]:
    td_values, raw_td_burst_us = stage_scope_values(rows, "Td_burst_stage")
    exposed_td_burst_us = scope_stage_latency_us(rows, "exposed_burst", "draft_phase")
    # Raw draft-stage rows preserve composition; the displayed Td uses the
    # exposed phase because draft compute and KV traffic overlap in the schedule.
    td_us = exposed_td_burst_us / float(k_source)
    tv_values, tv_us = stage_scope_values(rows, "Tv_k0_stage")
    tp_values, tp_us = stage_scope_values(rows, "Tp_exposed")
    if raw_td_burst_us < exposed_td_burst_us:
        raise ValueError(
            "Raw draft substage latency should not be below exposed draft phase latency"
        )
    if td_us >= tv_us:
        raise ValueError(
            f"Per-token Td ({td_us:.3f} us) should be less than Tv ({tv_us:.3f} us)"
        )

    return [
        {
            "label": f"$T_d$\ntoken\n{format_latency_us(td_us)}",
            "values": td_values,
            "order": LATENCY_STAGE_ORDER,
            "styles": LATENCY_STYLES,
        },
        {
            "label": f"$T_v$\n$K=0$\n{format_latency_us(tv_us)}",
            "values": tv_values,
            "order": LATENCY_STAGE_ORDER,
            "styles": LATENCY_STYLES,
        },
        {
            "label": f"$T_p$\nsteady\n{format_latency_us(tp_us)}",
            "values": tp_values,
            "order": LATENCY_STAGE_ORDER,
            "styles": LATENCY_STYLES,
        },
    ]


def build_grouped_energy_map(
    energy_rows: list[dict[str, str]], value_key: str
) -> dict[str, float]:
    grouped = {label: 0.0 for label in COMPONENT_ORDER}
    total = 0.0
    leftovers: list[str] = []

    for row in energy_rows:
        component = row["component"]
        label = ENERGY_COMPONENT_GROUPS.get(component)
        if label is None:
            leftovers.append(component)
            continue
        value = float(row[value_key])
        grouped[label] += value
        total += value

    if leftovers:
        missing = ", ".join(sorted(set(leftovers)))
        raise ValueError(f"Missing energy group mapping for components: {missing}")
    if total <= 0.0:
        raise ValueError(f"Energy column has zero total: {value_key}")

    return {label: value * 100.0 / total for label, value in grouped.items()}


def build_grouped_analog_energy_map(
    energy_rows: list[dict[str, str]], value_key: str
) -> dict[str, float]:
    grouped = {label: 0.0 for label in ANALOG_ORDER}
    total = 0.0

    for row in energy_rows:
        label = ANALOG_COMPONENT_GROUPS.get(row["component"])
        if label is None:
            continue
        value = float(row[value_key])
        grouped[label] += value
        total += value

    if total <= 0.0:
        raise ValueError(f"Analog energy column has zero total: {value_key}")

    return {label: value * 100.0 / total for label, value in grouped.items()}


def build_energy_bars(energy_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    total_values = build_grouped_energy_map(energy_rows, "total_energy_pj")
    analog_total_values = build_grouped_analog_energy_map(energy_rows, "total_energy_pj")
    dynamic_values = build_grouped_energy_map(energy_rows, "dynamic_energy_pj")
    leakage_values = build_grouped_energy_map(energy_rows, "leakage_energy_pj")

    return [
        {
            "label": "Total",
            "values": total_values,
            "order": COMPONENT_ORDER,
            "styles": COMPONENT_STYLES,
        },
        {
            "label": "Analog\ntotal",
            "values": analog_total_values,
            "order": ANALOG_ORDER,
            "styles": COMPONENT_STYLES,
        },
        {
            "label": "Dynamic",
            "values": dynamic_values,
            "order": COMPONENT_ORDER,
            "styles": COMPONENT_STYLES,
        },
        {
            "label": "Leakage",
            "values": leakage_values,
            "order": COMPONENT_ORDER,
            "styles": COMPONENT_STYLES,
        },
    ]


def build_area_bars(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    on_chip_raw = get_breakdown_map(rows, "on_chip_total", "component")
    return [
        {
            "label": "On-chip",
            "values": group_map(on_chip_raw, COMPONENT_GROUPS, COMPONENT_ORDER),
            "order": COMPONENT_ORDER,
            "styles": COMPONENT_STYLES,
        }
    ]


def make_patch(style: dict[str, str], label: str) -> mpatches.Patch:
    return mpatches.Patch(
        facecolor=BAR_FACECOLOR,
        edgecolor=style["hatch_color"],
        hatch=style["hatch"],
        label=label,
        linewidth=BAR_EDGE_WIDTH,
    )


def draw_stacked_bar(
    ax: plt.Axes,
    x: float,
    values: dict[str, float],
    order: list[str],
    styles: dict[str, dict[str, str]],
) -> None:
    bottom = 0.0
    for label in order:
        height = float(values.get(label, 0.0))
        if height <= 0.0:
            continue
        style = styles[label]
        ax.bar(
            x,
            height,
            BAR_WIDTH,
            bottom=bottom,
            facecolor=BAR_FACECOLOR,
            edgecolor="none",
            linewidth=0,
            zorder=1,
        )
        ax.bar(
            x,
            height,
            BAR_WIDTH,
            bottom=bottom,
            facecolor="none",
            edgecolor=style["hatch_color"],
            linewidth=0,
            hatch=style["hatch"],
            zorder=2,
        )
        ax.bar(
            x,
            height,
            BAR_WIDTH,
            bottom=bottom,
            facecolor="none",
            edgecolor=BAR_EDGECOLOR,
            linewidth=BAR_EDGE_WIDTH,
            hatch=None,
            zorder=3,
        )
        bottom += height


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
    ax.margins(x=0.06)
    ax.set_ylim(0.0, 110.0)
    ax.set_yticks([0, 25, 50, 75, 100])


def add_panel_title(ax: plt.Axes, title: str) -> None:
    ax.text(
        0.5,
        -0.30,
        title,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
        clip_on=False,
    )


def add_group_title(ax: plt.Axes, x_center: float, title: str) -> None:
    ax.text(
        x_center,
        106.0,
        title,
        ha="center",
        va="center",
        fontsize=FONT_SIZE_PANEL,
        fontweight="bold",
        clip_on=False,
    )


def plot_panel(
    ax: plt.Axes,
    bars: list[dict[str, object]],
    *,
    title: str,
    styles: dict[str, dict[str, str]],
    ylabel: str | None = None,
) -> None:
    x_positions = np.arange(len(bars), dtype=float) * 0.92
    for x, bar in zip(x_positions, bars):
        draw_stacked_bar(
            ax,
            x,
            bar["values"],  # type: ignore[arg-type]
            bar["order"],  # type: ignore[arg-type]
            styles,
        )

    style_axis(ax)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(bar["label"]) for bar in bars], ha="center")
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    add_panel_title(ax, title)


def build_latency_legend_handles() -> list[mpatches.Patch]:
    labels = LATENCY_PHASE_ORDER
    return [make_patch(LATENCY_STYLES[label], label) for label in labels]


def build_stage_legend_handles() -> list[mpatches.Patch]:
    return [make_patch(LATENCY_STYLES[label], label) for label in LATENCY_STAGE_ORDER]


def build_component_legend_handles() -> list[mpatches.Patch]:
    legend_order = [
        "Arrays",
        "DAC",
        "Draft ADC",
        "Verify ADC",
        "Attention",
        "Memory",
        "Data move",
        "Adder",
        "I/O regs",
        "Other",
    ]
    return [make_patch(COMPONENT_STYLES[label], label) for label in legend_order]


def build_merged_legend_handles() -> list[mpatches.Patch]:
    return (
        build_latency_legend_handles()
        + build_stage_legend_handles()
        + build_component_legend_handles()
    )


def create_figure(
    rows: list[dict[str, str]],
    energy_rows: list[dict[str, str]],
    stage_rows: list[dict[str, str]],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    latency_bars = build_latency_bars(rows)
    k_source = representative_k_source(rows)
    stage_latency_bars = build_stage_latency_bars(stage_rows, k_source=k_source)
    energy_bars = build_energy_bars(energy_rows)
    area_bars = build_area_bars(rows)

    all_bars = latency_bars + stage_latency_bars + energy_bars + area_bars
    x_positions = np.array(
        [0.0, 0.62, 1.24, 1.98, 2.60, 3.22, 4.40, 5.02, 5.64, 6.26, 7.40],
        dtype=float,
    )

    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)

    for x, bar in zip(x_positions, all_bars):
        draw_stacked_bar(
            ax,
            x,
            bar["values"],  # type: ignore[arg-type]
            bar["order"],  # type: ignore[arg-type]
            bar["styles"],  # type: ignore[arg-type]
        )

    style_axis(ax)
    ax.set_ylabel("Share (%)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(bar["label"]) for bar in all_bars], ha="center")
    ax.axvline(3.82, color="black", linestyle=":", linewidth=1.0, alpha=0.55, zorder=0)
    ax.axvline(6.83, color="black", linestyle=":", linewidth=1.0, alpha=0.55, zorder=0)
    add_group_title(ax, np.mean(x_positions[:6]), "Latency")
    add_group_title(ax, np.mean(x_positions[6:10]), "Energy")
    add_group_title(ax, x_positions[10], "Area")

    merged_handles = build_merged_legend_handles()
    fig.legend(
        handles=merged_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=8,
        frameon=False,
        handletextpad=0.20,
        columnspacing=0.50,
        handlelength=1.0,
    )

    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.79])

    pdf_path = output_dir / f"{OUTPUT_BASENAME}.pdf"
    png_path = output_dir / f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    args = build_parser().parse_args()
    configure_matplotlib()
    rows = load_rows(args.input_csv)
    energy_rows = load_energy_rows(args.energy_csv)
    stage_rows = load_stage_rows(args.stage_csv)
    pdf_path, png_path = create_figure(rows, energy_rows, stage_rows, args.output_dir)
    print(f"Saved figure to {pdf_path}")
    print(f"Saved figure to {png_path}")


if __name__ == "__main__":
    main()
