from math import ceil

import pytest

from selfspec_calculator.config import HardwareConfig, ModelConfig
from selfspec_calculator.estimator import (
    _max_layer_compute_latencies_ns_knob,
    _memory_cost_from_traffic,
    _tile_counts,
    _total_leakage_power_nw,
    estimate_point,
    estimate_sweep,
)
from selfspec_calculator.report import MemoryTraffic
from selfspec_calculator.stats import SpeculationStats


BASE_MODEL = {
    "n_layers": 2,
    "d_model": 64,
    "n_heads": 8,
    "activation_bits": 12,
    "ffn_type": "mlp",
    "ffn_expansion": 4.0,
}


def _base_knob_hardware(**overrides) -> HardwareConfig:
    return HardwareConfig.model_validate(
        {
            "reuse_policy": "reuse",
            "library": "puma_like_v1",
            "analog": {
                "xbar_size": 128,
                "num_columns_per_adc": 16,
                "dac_bits": 4,
                "adc": {"draft_bits": 4, "residual_bits": 12},
            },
            **overrides,
        }
    )


def _memory_hardware(*, k: int, histogram: dict[int, float], l_prompt: int) -> tuple[ModelConfig, HardwareConfig, SpeculationStats, int]:
    model = ModelConfig.model_validate(BASE_MODEL)
    hardware = _base_knob_hardware(
        memory={
            "sram": {
                "read_energy_pj_per_byte": 0.1,
                "write_energy_pj_per_byte": 0.2,
                "read_bandwidth_GBps": 1000.0,
                "write_bandwidth_GBps": 1000.0,
            },
            "hbm": {
                "read_energy_pj_per_byte": 1.0,
                "write_energy_pj_per_byte": 2.0,
                "read_bandwidth_GBps": 1000.0,
                "write_bandwidth_GBps": 1000.0,
            },
            "fabric": {
                "read_energy_pj_per_byte": 0.01,
                "write_energy_pj_per_byte": 0.01,
                "read_bandwidth_GBps": 1000.0,
                "write_bandwidth_GBps": 1000.0,
            },
            "kv_cache": {
                "hbm": {"value_bytes_per_elem": 1, "scale_bytes": 2, "scales_per_token_per_head": 2},
            },
        }
    )
    stats = SpeculationStats(k=k, histogram=histogram)
    return model, hardware, stats, l_prompt


def test_backward_compatible_defaults_keep_new_fields_zero_or_null() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    hardware = _base_knob_hardware()
    stats = SpeculationStats(k=1, histogram={0: 1.0})

    _, breakdown = estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=64)

    assert breakdown.total.memory_traffic is None
    assert breakdown.total.stages.buffers_add_energy_pj == pytest.approx(0.0)
    assert breakdown.total.stages.control_energy_pj == pytest.approx(0.0)

    assert breakdown.total.components is not None
    assert breakdown.total.components.input_registers_energy_pj == pytest.approx(0.0)
    assert breakdown.total.components.output_registers_energy_pj == pytest.approx(0.0)
    assert breakdown.total.components.tia_energy_pj == pytest.approx(0.0)
    assert breakdown.total.components.attention_cim_sram_energy_pj == pytest.approx(0.0)
    assert breakdown.total.components.sram_energy_pj == pytest.approx(0.0)
    assert breakdown.total.components.hbm_energy_pj == pytest.approx(0.0)
    assert breakdown.total.components.fabric_energy_pj == pytest.approx(0.0)


def test_kv_hbm_read_bytes_increase_monotonically_with_l_prompt() -> None:
    model, hardware, stats, _ = _memory_hardware(k=2, histogram={0: 1.0, 2: 0.0}, l_prompt=0)

    _, b32 = estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=32)
    _, b64 = estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=64)

    assert b32.total.memory_traffic is not None
    assert b64.total.memory_traffic is not None
    assert b64.total.memory_traffic.hbm_read_bytes > b32.total.memory_traffic.hbm_read_bytes


def test_kv_traffic_increases_with_k() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    hardware = _base_knob_hardware(
        memory={
            "sram": {"read_energy_pj_per_byte": 0.1, "write_energy_pj_per_byte": 0.2},
            "hbm": {"read_energy_pj_per_byte": 1.0, "write_energy_pj_per_byte": 2.0},
            "fabric": {"read_energy_pj_per_byte": 0.01, "write_energy_pj_per_byte": 0.01},
        }
    )

    _, b1 = estimate_point(model=model, hardware=hardware, stats=SpeculationStats(k=1, histogram={0: 1.0}), l_prompt=64)
    _, b4 = estimate_point(model=model, hardware=hardware, stats=SpeculationStats(k=4, histogram={0: 1.0}), l_prompt=64)

    assert b1.total.memory_traffic is not None
    assert b4.total.memory_traffic is not None
    assert b4.total.memory_traffic.hbm_read_bytes > b1.total.memory_traffic.hbm_read_bytes
    assert b4.total.memory_traffic.sram_read_bytes > b1.total.memory_traffic.sram_read_bytes


def test_hbm_read_bytes_follow_mismatch_gated_verify_work() -> None:
    model, hardware, _, l_prompt = _memory_hardware(k=4, histogram={0: 1.0}, l_prompt=64)

    _, b_mismatch = estimate_point(
        model=model,
        hardware=hardware,
        stats=SpeculationStats(k=4, histogram={0: 1.0}),
        l_prompt=l_prompt,
    )
    _, b_accept = estimate_point(
        model=model,
        hardware=hardware,
        stats=SpeculationStats(k=4, histogram={4: 1.0}),
        l_prompt=l_prompt,
    )

    assert b_mismatch.total.memory_traffic is not None
    assert b_accept.total.memory_traffic is not None
    assert b_mismatch.total.memory_traffic.hbm_read_bytes < b_accept.total.memory_traffic.hbm_read_bytes


def test_grouped_query_attention_reduces_kv_cache_bytes() -> None:
    base_model, hardware, _stats, l_prompt = _memory_hardware(k=0, histogram={0: 1.0}, l_prompt=64)
    model = ModelConfig.model_validate({**base_model.model_dump(), "n_kv_heads": 2})

    _, breakdown = estimate_point(
        model=model,
        hardware=hardware,
        stats=SpeculationStats(k=0, histogram={0: 1.0}),
        l_prompt=l_prompt,
    )

    assert hardware.memory is not None
    assert breakdown.total.memory_traffic is not None
    fmt = hardware.memory.kv_cache.hbm
    bytes_per_token_per_layer = (
        2 * model.kv_dim * fmt.value_bytes_per_elem
        + model.effective_n_kv_heads * fmt.scales_per_token_per_head * fmt.scale_bytes
    )
    expected_hbm_read = float(l_prompt * model.n_layers * bytes_per_token_per_layer)

    assert breakdown.total.memory_traffic.hbm_read_bytes == pytest.approx(expected_hbm_read)


def test_kv_prompt_reuse_stages_prompt_hbm_read_once_per_burst() -> None:
    model, _hardware, _stats, l_prompt = _memory_hardware(k=4, histogram={0: 1.0}, l_prompt=64)
    fmt = {"value_bytes_per_elem": 1, "scale_bytes": 2, "scales_per_token_per_head": 2}
    normal_hw = _base_knob_hardware(
        memory={
            "sram": {"read_energy_pj_per_byte": 0.1, "write_energy_pj_per_byte": 0.2},
            "hbm": {"read_energy_pj_per_byte": 1.0, "write_energy_pj_per_byte": 2.0},
            "fabric": {"read_energy_pj_per_byte": 0.01, "write_energy_pj_per_byte": 0.01},
            "kv_cache": {"hbm": fmt},
        }
    )
    reuse_hw = _base_knob_hardware(
        soc={"kv_prompt_reuse_per_burst": True},
        memory={
            "sram": {"read_energy_pj_per_byte": 0.1, "write_energy_pj_per_byte": 0.2},
            "hbm": {"read_energy_pj_per_byte": 1.0, "write_energy_pj_per_byte": 2.0},
            "fabric": {"read_energy_pj_per_byte": 0.01, "write_energy_pj_per_byte": 0.01},
            "kv_cache": {"hbm": fmt},
        },
    )

    stats = SpeculationStats(k=4, histogram={0: 1.0})
    _, normal = estimate_point(model=model, hardware=normal_hw, stats=stats, l_prompt=l_prompt)
    _, reuse = estimate_point(model=model, hardware=reuse_hw, stats=stats, l_prompt=l_prompt)

    assert normal.total.memory_traffic is not None
    assert reuse.total.memory_traffic is not None
    bytes_per_token_per_layer = (
        2 * model.kv_dim * fmt["value_bytes_per_elem"]
        + model.effective_n_kv_heads * fmt["scales_per_token_per_head"] * fmt["scale_bytes"]
    )
    prompt_read_once = float(l_prompt * model.n_layers * bytes_per_token_per_layer)

    assert normal.total.memory_traffic.hbm_read_bytes == pytest.approx(5.0 * prompt_read_once)
    assert reuse.total.memory_traffic.hbm_read_bytes == pytest.approx(prompt_read_once)
    assert reuse.verify_drafted.memory_traffic is not None
    assert reuse.verify_bonus.memory_traffic is not None
    assert reuse.verify_drafted.memory_traffic.hbm_read_bytes == pytest.approx(0.0)
    assert reuse.verify_bonus.memory_traffic.hbm_read_bytes == pytest.approx(0.0)


def test_hbm_write_bytes_are_commit_only() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    d_model = model.d_model
    n_heads = model.n_heads
    n_layers = model.n_layers

    fmt = {"value_bytes_per_elem": 1, "scale_bytes": 2, "scales_per_token_per_head": 2}
    bytes_per_token_per_layer = 2 * d_model * fmt["value_bytes_per_elem"] + n_heads * fmt["scales_per_token_per_head"] * fmt["scale_bytes"]

    hardware = _base_knob_hardware(
        memory={
            "sram": {"read_energy_pj_per_byte": 0.1, "write_energy_pj_per_byte": 0.2},
            "hbm": {"read_energy_pj_per_byte": 1.0, "write_energy_pj_per_byte": 2.0},
            "fabric": {"read_energy_pj_per_byte": 0.01, "write_energy_pj_per_byte": 0.01},
            "kv_cache": {"hbm": fmt},
        }
    )

    k = 4
    _, b0 = estimate_point(model=model, hardware=hardware, stats=SpeculationStats(k=k, histogram={0: 1.0}), l_prompt=64)
    _, bK = estimate_point(model=model, hardware=hardware, stats=SpeculationStats(k=k, histogram={k: 1.0}), l_prompt=64)

    assert b0.draft.memory_traffic is not None
    assert b0.verify_drafted.memory_traffic is not None
    assert b0.verify_bonus.memory_traffic is not None
    assert b0.draft.memory_traffic.hbm_write_bytes == pytest.approx(0.0)
    assert b0.verify_drafted.memory_traffic.hbm_write_bytes == pytest.approx(0.0)

    assert bK.draft.memory_traffic is not None
    assert bK.verify_drafted.memory_traffic is not None
    assert bK.verify_bonus.memory_traffic is not None
    assert bK.draft.memory_traffic.hbm_write_bytes == pytest.approx(0.0)
    assert bK.verify_drafted.memory_traffic.hbm_write_bytes == pytest.approx(0.0)

    expected_mismatch = 1.0 * n_layers * bytes_per_token_per_layer
    expected_accept = float(k + 1) * n_layers * bytes_per_token_per_layer
    assert b0.verify_bonus.memory_traffic.hbm_write_bytes == pytest.approx(expected_mismatch)
    assert bK.verify_bonus.memory_traffic.hbm_write_bytes == pytest.approx(expected_accept)


def test_nonzero_periphery_buffers_control_increase_totals() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={1: 1.0})

    baseline_hw = _base_knob_hardware()
    enabled_hw = _base_knob_hardware(
        soc={
            "buffers_add": {"energy_pj_per_op": 0.01, "latency_ns_per_op": 0.02},
            "control": {"energy_pj_per_token": 1.0, "latency_ns_per_token": 2.0},
        },
        analog={
            "xbar_size": 128,
            "num_columns_per_adc": 16,
            "dac_bits": 4,
            "adc": {"draft_bits": 4, "residual_bits": 12},
            "periphery": {
                "input_registers": {"energy_pj_per_op": 0.001},
                "output_registers": {"energy_pj_per_op": 0.002},
                "tia": {"energy_pj_per_op": 0.001, "latency_ns_per_op": 0.002},
            },
        },
    )

    _, b0 = estimate_point(model=model, hardware=baseline_hw, stats=stats, l_prompt=64)
    _, b1 = estimate_point(model=model, hardware=enabled_hw, stats=stats, l_prompt=64)

    assert b0.total.components is not None
    assert b1.total.components is not None
    assert b0.total.components.input_registers_energy_pj == pytest.approx(0.0)
    assert b0.total.components.output_registers_energy_pj == pytest.approx(0.0)
    assert b1.total.components.input_registers_energy_pj > 0.0
    assert b1.total.components.output_registers_energy_pj > 0.0
    assert b0.total.components.tia_energy_pj == pytest.approx(0.0)
    assert b1.total.components.tia_energy_pj > 0.0
    assert b1.total.stages.buffers_add_energy_pj > 0.0
    assert b1.total.stages.control_energy_pj > 0.0
    assert b1.total.energy_pj > b0.total.energy_pj


def test_draft_buffers_add_latency_uses_stream_overlap() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})
    hardware = _base_knob_hardware(
        soc={"buffers_add": {"energy_pj_per_op": 0.01, "latency_ns_per_op": 1.0}},
    )

    _, breakdown = estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=64)

    specs = hardware.resolve_knob_specs()
    num_slices = ceil(model.activation_bits / hardware.analog.dac_bits)
    sequential_mvm_groups = 1 + 1 + 2
    draft_exec_latency = float(hardware.analog.draft_num_columns_per_adc) * hardware.soc.buffers_add.latency_ns_per_op
    draft_bottleneck = max(
        specs.array.latency_ns_per_activation,
        specs.dac.latency_ns_per_conversion,
        float(hardware.analog.draft_num_columns_per_adc) * specs.adc_draft.latency_ns_per_conversion,
    )
    expected_group_latency = draft_exec_latency + max(
        0.0,
        (num_slices - 1) * (draft_exec_latency - draft_bottleneck),
    )
    expected_per_layer = sequential_mvm_groups * expected_group_latency
    expected = model.n_layers * expected_per_layer

    assert breakdown.draft.components is not None
    assert breakdown.draft.components.buffers_add_latency_ns == pytest.approx(expected)


def test_verify_reuse_buffers_add_exceeds_draft_when_final_add_is_needed() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})
    hardware = _base_knob_hardware(
        soc={"buffers_add": {"energy_pj_per_op": 0.01, "latency_ns_per_op": 1.0}},
    )

    _, breakdown = estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=64)

    specs = hardware.resolve_knob_specs()
    num_slices = ceil(model.activation_bits / hardware.analog.dac_bits)
    sequential_mvm_groups = 1 + 1 + 2
    verify_exec_latency = float(hardware.analog.residual_num_columns_per_adc) * hardware.soc.buffers_add.latency_ns_per_op
    verify_bottleneck = max(
        specs.array.latency_ns_per_activation,
        specs.dac.latency_ns_per_conversion,
        float(hardware.analog.residual_num_columns_per_adc) * specs.adc_residual.latency_ns_per_conversion,
    )
    output_stage_waves_per_layer = 1 + 1 + 2
    final_add_steps = output_stage_waves_per_layer * hardware.analog.residual_num_columns_per_adc
    expected_group_latency = verify_exec_latency + max(
        0.0,
        (num_slices - 1) * (verify_exec_latency - verify_bottleneck),
    )
    expected_per_layer = (
        sequential_mvm_groups * expected_group_latency
        + final_add_steps * hardware.soc.buffers_add.latency_ns_per_op
    )
    expected = model.n_layers * expected_per_layer

    assert breakdown.draft.components is not None
    assert breakdown.verify_drafted.components is not None
    assert breakdown.verify_drafted.components.buffers_add_latency_ns == pytest.approx(expected)
    assert breakdown.verify_drafted.components.buffers_add_latency_ns > breakdown.draft.components.buffers_add_latency_ns


def test_output_stream_periphery_latency_does_not_stack_when_adc_is_slower() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=0, histogram={0: 1.0})

    base_hw = _base_knob_hardware()
    periph_hw = _base_knob_hardware(
        analog={
            "xbar_size": 128,
            "num_columns_per_adc": 16,
            "dac_bits": 4,
            "adc": {"draft_bits": 4, "residual_bits": 12},
            "periphery": {
                "tia": {"energy_pj_per_op": 0.001, "latency_ns_per_op": 0.02},
                "snh": {"energy_pj_per_op": 0.001, "latency_ns_per_op": 0.01},
                "mux": {"energy_pj_per_op": 0.001, "latency_ns_per_op": 0.01},
            },
        },
    )

    _, base_breakdown = estimate_point(model=model, hardware=base_hw, stats=stats, l_prompt=64)
    _, periph_breakdown = estimate_point(model=model, hardware=periph_hw, stats=stats, l_prompt=64)

    assert periph_breakdown.verify_bonus.components is not None
    assert periph_breakdown.verify_bonus.components.tia_latency_ns > 0.0
    assert periph_breakdown.verify_bonus.components.snh_latency_ns > 0.0
    assert periph_breakdown.verify_bonus.components.mux_latency_ns > 0.0
    assert periph_breakdown.verify_bonus.latency_ns == pytest.approx(base_breakdown.verify_bonus.latency_ns)


def test_analog_linear_latency_uses_parallel_tile_waves_not_tile_count() -> None:
    model = ModelConfig.model_validate(
        {
            "n_layers": 1,
            "d_model": 1024,
            "n_heads": 16,
            "activation_bits": 4,
            "ffn_type": "mlp",
            "d_ff": 512,
        }
    )
    stats = SpeculationStats(k=0, histogram={0: 1.0})
    hardware = _base_knob_hardware(
        analog={
            "xbar_size": 128,
            "num_columns_per_adc": 128,
            "dac_bits": 4,
            "adc": {"draft_bits": 4, "residual_bits": 4},
        },
    )

    _, breakdown = estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=64)

    specs = hardware.resolve_knob_specs()
    assert breakdown.verify_bonus.components is not None
    assert breakdown.verify_bonus.activation_counts is not None

    # QKV, WO, and the two sequential FFN matmuls are four dependent MVM waves.
    assert breakdown.verify_bonus.components.arrays_latency_ns == pytest.approx(
        4.0 * specs.array.latency_ns_per_activation
    )

    # Activity still charges all resident tiles: qkv=192, wo=64, ffn=32+32,
    # with four active arrays for a full verify read.
    assert breakdown.verify_bonus.activation_counts.array_activations == pytest.approx(1280.0)
    old_serial_tile_latency = 320.0 * specs.array.latency_ns_per_activation
    assert breakdown.verify_bonus.components.arrays_latency_ns < old_serial_tile_latency



def test_delta_readout_adds_extra_dac_cost_and_area() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})

    hw_base = _base_knob_hardware(
        analog={
            "xbar_size": 128,
            "num_columns_per_adc": 16,
            "dac_bits": 4,
            "adc": {"draft_bits": 4, "residual_bits": 12},
        }
    )
    hw_delta = _base_knob_hardware(
        analog={
            "xbar_size": 128,
            "num_columns_per_adc": 16,
            "dac_bits": 4,
            "adc": {"draft_bits": 4, "residual_bits": 12},
            "delta_readout": {
                "draft": {"enabled": True, "dac_bits": 8},
                "verify": {"enabled": True, "dac_bits": 8},
            },
        }
    )

    _, b0 = estimate_point(model=model, hardware=hw_base, stats=stats, l_prompt=64)
    _, b1 = estimate_point(model=model, hardware=hw_delta, stats=stats, l_prompt=64)

    assert b0.draft.components is not None
    assert b1.draft.components is not None
    assert b0.draft.activation_counts is not None
    assert b1.draft.activation_counts is not None
    assert b0.verify_drafted.components is not None
    assert b1.verify_drafted.components is not None
    assert b0.verify_drafted.activation_counts is not None
    assert b1.verify_drafted.activation_counts is not None

    assert hw_delta.analog is not None
    delta_spec = hw_delta.resolve_dac_spec_for_bits(8)
    expected_draft_delta_energy = (
        b1.draft.activation_counts.dac_conversions / float(hw_delta.analog.xbar_size)
    ) * delta_spec.energy_pj_per_conversion
    expected_verify_delta_energy = (
        b1.verify_drafted.activation_counts.dac_conversions / float(hw_delta.analog.xbar_size)
    ) * delta_spec.energy_pj_per_conversion

    assert b1.draft.components.dac_energy_pj == pytest.approx(
        b0.draft.components.dac_energy_pj + expected_draft_delta_energy
    )
    assert b1.verify_drafted.components.dac_energy_pj == pytest.approx(
        b0.verify_drafted.components.dac_energy_pj + expected_verify_delta_energy
    )

    r0 = estimate_sweep(model=model, hardware=hw_base, stats=stats, prompt_lengths=[64]).model_dump(mode="json")
    r1 = estimate_sweep(model=model, hardware=hw_delta, stats=stats, prompt_lengths=[64]).model_dump(mode="json")
    logical_tiles = float(model.n_layers) * float(sum(_tile_counts(model, hw_delta.analog.xbar_size).values()))
    expected_area_delta = logical_tiles * delta_spec.area_mm2_per_unit
    assert r1["area_breakdown_mm2"]["on_chip_components"]["dac_mm2"] == pytest.approx(
        r0["area_breakdown_mm2"]["on_chip_components"]["dac_mm2"] + expected_area_delta
    )

def test_memory_cost_uses_transfer_path_bottleneck_not_serial_sum() -> None:
    hardware = _base_knob_hardware(
        memory={
            "sram": {
                "read_energy_pj_per_byte": 0.1,
                "write_energy_pj_per_byte": 0.2,
                "read_bandwidth_GBps": 1000.0,
                "write_bandwidth_GBps": 1000.0,
                "read_latency_ns": 1.0,
                "write_latency_ns": 2.0,
            },
            "hbm": {
                "read_energy_pj_per_byte": 1.0,
                "write_energy_pj_per_byte": 2.0,
                "read_bandwidth_GBps": 1000.0,
                "write_bandwidth_GBps": 1000.0,
                "read_latency_ns": 10.0,
                "write_latency_ns": 20.0,
            },
            "fabric": {
                "read_energy_pj_per_byte": 0.01,
                "write_energy_pj_per_byte": 0.02,
                "read_bandwidth_GBps": 1000.0,
                "write_bandwidth_GBps": 1000.0,
                "read_latency_ns": 3.0,
                "write_latency_ns": 4.0,
            },
        }
    )
    traffic = MemoryTraffic(
        hbm_read_bytes=1000.0,
        hbm_write_bytes=500.0,
        fabric_read_bytes=1000.0,
        fabric_write_bytes=500.0,
    )

    energy, latency = _memory_cost_from_traffic(hardware=hardware, traffic=traffic)

    expected_energy = (1000.0 * 1.0) + (500.0 * 2.0) + (1000.0 * 0.01) + (500.0 * 0.02)
    expected_latency = max(1000.0 / 1000.0 + 10.0, 1000.0 / 1000.0 + 3.0) + max(
        500.0 / 1000.0 + 20.0,
        500.0 / 1000.0 + 4.0,
    )

    assert energy == pytest.approx(expected_energy)
    assert latency == pytest.approx(expected_latency)


def test_layer_pipelined_schedule_reduces_reported_latency() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    hardware_serial = _base_knob_hardware(soc={"schedule": "serialized"})
    hardware_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})
    stats = SpeculationStats(k=2, histogram={0: 1.0})

    m0, _ = estimate_point(model=model, hardware=hardware_serial, stats=stats, l_prompt=64)
    m1, _ = estimate_point(model=model, hardware=hardware_pipe, stats=stats, l_prompt=64)

    assert m1.energy_pj_per_token >= m0.energy_pj_per_token
    assert m1.latency_ns_per_token <= m0.latency_ns_per_token


def test_zero_leakage_matches_dynamic_only_energy() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=3, histogram={0: 0.6, 3: 0.4})

    hw_base = _base_knob_hardware(soc={"schedule": "layer-pipelined"})
    hw_zero = _base_knob_hardware(
        soc={"schedule": "layer-pipelined"},
        leakage_power={
            "arrays_nw": 0.0,
            "attention_engine_nw": 0.0,
            "sram_nw": 0.0,
            "hbm_nw": 0.0,
            "fabric_nw": 0.0,
        },
    )

    m_base, _ = estimate_point(model=model, hardware=hw_base, stats=stats, l_prompt=64)
    m_zero, _ = estimate_point(model=model, hardware=hw_zero, stats=stats, l_prompt=64)

    assert m_zero.energy_pj_per_token == pytest.approx(m_base.energy_pj_per_token)
    assert m_zero.latency_ns_per_token == pytest.approx(m_base.latency_ns_per_token)


def test_positive_leakage_adds_expected_energy_delta() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=2, histogram={0: 1.0})
    total_leakage_nw = 7_500_000.0

    hw_base = _base_knob_hardware(soc={"schedule": "serialized"})
    hw_leak = _base_knob_hardware(
        soc={"schedule": "serialized"},
        leakage_power={
            "arrays_nw": 5_000_000.0,
            "control_nw": 2_500_000.0,
        },
    )

    m_base, _ = estimate_point(model=model, hardware=hw_base, stats=stats, l_prompt=64)
    m_leak, _ = estimate_point(model=model, hardware=hw_leak, stats=stats, l_prompt=64)

    expected_delta = total_leakage_nw * m_base.latency_ns_per_token * 1e-6
    assert m_leak.latency_ns_per_token == pytest.approx(m_base.latency_ns_per_token)
    assert m_leak.energy_pj_per_token - m_base.energy_pj_per_token == pytest.approx(expected_delta)


def test_attention_cim_sram_leakage_scales_from_cacti_kv_sram_density() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    kv_sram_leakage_nw = 8_000.0
    hardware = _base_knob_hardware(
        soc={"attention_cim_units": 4},
        memory={
            "sram": {"area_mm2": 8.0, "capacity_bytes": 131072},
            "attention_cim_sram": {"area_mm2": 2.0, "capacity_bytes": 131072},
        },
        leakage_power={"kv_sram_nw": kv_sram_leakage_nw},
    )

    unit_sram_bytes = float(128 * 128 * ceil(model.activation_bits / 8))
    unit_sram_area = unit_sram_bytes * (2.0 / 131072.0)
    attention_sram_area = float(model.n_layers) * 4.0 * unit_sram_area
    expected_attention_leakage = kv_sram_leakage_nw * attention_sram_area / 8.0

    assert _total_leakage_power_nw(hardware, model=model) == pytest.approx(
        kv_sram_leakage_nw + expected_attention_leakage
    )

    explicit_zero = _base_knob_hardware(
        soc={"attention_cim_units": 4},
        memory={
            "sram": {"area_mm2": 8.0, "capacity_bytes": 131072},
            "attention_cim_sram": {"area_mm2": 2.0, "capacity_bytes": 131072},
        },
        leakage_power={"kv_sram_nw": kv_sram_leakage_nw, "attention_cim_sram_nw": 0.0},
    )
    assert _total_leakage_power_nw(explicit_zero, model=model) == pytest.approx(kv_sram_leakage_nw)

    explicit = _base_knob_hardware(
        soc={"attention_cim_units": 4},
        memory={
            "sram": {"area_mm2": 8.0, "capacity_bytes": 131072},
            "attention_cim_sram": {"area_mm2": 2.0, "capacity_bytes": 131072},
        },
        leakage_power={"kv_sram_nw": kv_sram_leakage_nw, "attention_cim_sram_nw": 1_234.0},
    )
    assert _total_leakage_power_nw(explicit, model=model) == pytest.approx(kv_sram_leakage_nw + 1_234.0)


def test_leakage_energy_uses_schedule_aware_burst_latency() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=3, histogram={0: 1.0})
    total_leakage_nw = 4_000_000.0

    hw_serial = _base_knob_hardware(soc={"schedule": "serialized"})
    hw_serial_leak = _base_knob_hardware(
        soc={"schedule": "serialized"},
        leakage_power={"arrays_nw": total_leakage_nw},
    )
    hw_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})
    hw_pipe_leak = _base_knob_hardware(
        soc={"schedule": "layer-pipelined"},
        leakage_power={"arrays_nw": total_leakage_nw},
    )

    m_serial, _ = estimate_point(model=model, hardware=hw_serial, stats=stats, l_prompt=64)
    m_serial_leak, _ = estimate_point(model=model, hardware=hw_serial_leak, stats=stats, l_prompt=64)
    m_pipe, _ = estimate_point(model=model, hardware=hw_pipe, stats=stats, l_prompt=64)
    m_pipe_leak, _ = estimate_point(model=model, hardware=hw_pipe_leak, stats=stats, l_prompt=64)

    delta_serial = m_serial_leak.energy_pj_per_token - m_serial.energy_pj_per_token
    delta_pipe = m_pipe_leak.energy_pj_per_token - m_pipe.energy_pj_per_token

    assert delta_serial == pytest.approx(total_leakage_nw * m_serial.latency_ns_per_token * 1e-6)
    assert delta_pipe == pytest.approx(total_leakage_nw * m_pipe.latency_ns_per_token * 1e-6)
    assert m_pipe.latency_ns_per_token <= m_serial.latency_ns_per_token
    assert delta_pipe <= delta_serial + 1e-9


def test_layer_pipelined_can_be_memory_bottlenecked_and_is_not_naive_divide_by_layers() -> None:
    model = ModelConfig.model_validate(
        {
            "n_layers": 4,
            "d_model": 64,
            "n_heads": 8,
            "activation_bits": 12,
            "ffn_type": "mlp",
            "ffn_expansion": 4.0,
        }
    )
    stats = SpeculationStats(k=2, histogram={0: 1.0})

    base_hw = {
        "reuse_policy": "reuse",
        "costs": {
            "analog_draft": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "analog_full": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "analog_verify_reuse": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "digital_attention": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "digital_softmax": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "digital_elementwise": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "kv_cache": {"energy_pj_per_mac": 0.0, "latency_ns_per_mac": 0.0},
            "analog_weight_area": {"area_mm2_per_weight": 0.0},
            "digital_overhead_area_mm2_per_layer": 0.0,
        },
        "memory": {
            "sram": {"read_bandwidth_GBps": 1e12, "write_bandwidth_GBps": 1e12},
            "hbm": {"read_bandwidth_GBps": 1e12, "write_bandwidth_GBps": 1e12, "read_latency_ns": 1000.0},
            "fabric": {"read_bandwidth_GBps": 1e12, "write_bandwidth_GBps": 1e12},
        },
    }

    hw_serial = HardwareConfig.model_validate({**base_hw, "soc": {"schedule": "serialized"}})
    hw_pipe = HardwareConfig.model_validate({**base_hw, "soc": {"schedule": "layer-pipelined"}})

    m0, _ = estimate_point(model=model, hardware=hw_serial, stats=stats, l_prompt=64)
    m1, _ = estimate_point(model=model, hardware=hw_pipe, stats=stats, l_prompt=64)

    assert m1.energy_pj_per_token >= m0.energy_pj_per_token
    assert m1.latency_ns_per_token > (m0.latency_ns_per_token / model.n_layers) * 2.0
    assert m1.latency_ns_per_token > 0.0


def test_layer_pipelined_k0_matches_stop_and_go_full_precision_baseline() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=0, histogram={0: 1.0})

    hw_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})
    hw_serial = _base_knob_hardware(soc={"schedule": "serialized"})

    m_pipe, b_pipe = estimate_point(model=model, hardware=hw_pipe, stats=stats, l_prompt=64)
    m_serial, b_serial = estimate_point(model=model, hardware=hw_serial, stats=stats, l_prompt=64)

    assert m_pipe.latency_ns_per_token == pytest.approx(m_serial.latency_ns_per_token)
    assert m_pipe.energy_pj_per_token == pytest.approx(m_serial.energy_pj_per_token)
    assert b_pipe.verify_bonus.energy_pj == pytest.approx(b_serial.verify_bonus.energy_pj)
    assert b_pipe.verify_bonus.latency_ns == pytest.approx(b_serial.verify_bonus.latency_ns)


def test_layer_pipelined_verify_burst_latency_follows_early_stop_outcomes() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    hw_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})

    k = 5
    m0, _ = estimate_point(model=model, hardware=hw_pipe, stats=SpeculationStats(k=k, histogram={0: 1.0}), l_prompt=64)
    m5, _ = estimate_point(model=model, hardware=hw_pipe, stats=SpeculationStats(k=k, histogram={k: 1.0}), l_prompt=64)

    burst0 = m0.latency_ns_per_token * 1.0
    burst5 = m5.latency_ns_per_token * float(k + 1)

    assert burst0 < burst5


def test_layer_pipelined_verify_work_and_commit_writes_follow_acceptance() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    d_model = model.d_model
    n_heads = model.n_heads
    n_layers = model.n_layers

    fmt = {"value_bytes_per_elem": 1, "scale_bytes": 2, "scales_per_token_per_head": 2}
    bytes_per_token_per_layer = 2 * d_model * fmt["value_bytes_per_elem"] + n_heads * fmt["scales_per_token_per_head"] * fmt["scale_bytes"]
    k = 4

    hw_pipe = _base_knob_hardware(
        soc={"schedule": "layer-pipelined"},
        memory={
            "sram": {"read_energy_pj_per_byte": 0.1, "write_energy_pj_per_byte": 0.2},
            "hbm": {"read_energy_pj_per_byte": 1.0, "write_energy_pj_per_byte": 2.0},
            "fabric": {"read_energy_pj_per_byte": 0.01, "write_energy_pj_per_byte": 0.01},
            "kv_cache": {"hbm": fmt},
        },
    )
    _, b_mismatch = estimate_point(model=model, hardware=hw_pipe, stats=SpeculationStats(k=k, histogram={0: 1.0}), l_prompt=64)
    _, b_accept = estimate_point(model=model, hardware=hw_pipe, stats=SpeculationStats(k=k, histogram={k: 1.0}), l_prompt=64)

    assert b_mismatch.verify_drafted.energy_pj < b_accept.verify_drafted.energy_pj
    assert b_mismatch.verify_drafted.latency_ns < b_accept.verify_drafted.latency_ns
    assert b_mismatch.verify_bonus.stages.qkv_energy_pj == pytest.approx(0.0)
    assert b_mismatch.verify_bonus.stages.qk_energy_pj == pytest.approx(0.0)
    assert b_accept.verify_bonus.stages.qkv_energy_pj > 0.0
    assert b_accept.verify_bonus.stages.qk_energy_pj > 0.0

    assert b_mismatch.verify_bonus.memory_traffic is not None
    assert b_accept.verify_bonus.memory_traffic is not None
    expected_mismatch_write = 1.0 * n_layers * bytes_per_token_per_layer
    expected_accept_write = float(k + 1) * n_layers * bytes_per_token_per_layer
    assert b_mismatch.verify_bonus.memory_traffic.hbm_write_bytes == pytest.approx(expected_mismatch_write)
    assert b_accept.verify_bonus.memory_traffic.hbm_write_bytes == pytest.approx(expected_accept_write)
    assert b_mismatch.verify_bonus.memory_traffic.hbm_read_bytes < b_accept.verify_bonus.memory_traffic.hbm_read_bytes


def test_layer_pipelined_verify_work_charges_partial_inflight_suffix() -> None:
    model = ModelConfig.model_validate({**BASE_MODEL, "n_layers": 4})
    k = 3
    stats = SpeculationStats(k=k, histogram={0: 1.0})
    hw_serial = _base_knob_hardware(soc={"schedule": "serialized"})
    hw_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})
    hw_accept = _base_knob_hardware(soc={"schedule": "layer-pipelined"})

    _, b_serial = estimate_point(model=model, hardware=hw_serial, stats=stats, l_prompt=64)
    _, b_pipe = estimate_point(model=model, hardware=hw_pipe, stats=stats, l_prompt=64)
    _, b_accept = estimate_point(
        model=model,
        hardware=hw_accept,
        stats=SpeculationStats(k=k, histogram={k: 1.0}),
        l_prompt=64,
    )

    assert b_pipe.verify_drafted.energy_pj > b_serial.verify_drafted.energy_pj
    assert b_pipe.verify_drafted.energy_pj < b_accept.verify_drafted.energy_pj
    assert b_pipe.verify_bonus.energy_pj > b_serial.verify_bonus.energy_pj
    assert b_pipe.verify_bonus.energy_pj < b_accept.verify_bonus.energy_pj


def test_layer_pipelined_verify_burst_includes_first_token_fill_latency() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    k = 3
    l_prompt = 64
    hw_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})
    hw_serial = _base_knob_hardware(soc={"schedule": "serialized"})

    m_pipe, b_pipe = estimate_point(model=model, hardware=hw_pipe, stats=SpeculationStats(k=k, histogram={k: 1.0}), l_prompt=l_prompt)
    _, b_first = estimate_point(
        model=model,
        hardware=hw_serial,
        stats=SpeculationStats(k=1, histogram={0: 1.0}),
        l_prompt=l_prompt,
    )

    specs = hw_pipe.resolve_knob_specs()
    verify_periods = []
    for i in range(k):
        _draft, verify_drafted, _bonus = _max_layer_compute_latencies_ns_knob(
            model=model,
            hardware=hw_pipe,
            specs=specs,
            l_prompt=l_prompt + i,
        )
        verify_periods.append(verify_drafted)

    _draft, _verify_drafted, verify_bonus_period = _max_layer_compute_latencies_ns_knob(
        model=model,
        hardware=hw_pipe,
        specs=specs,
        l_prompt=l_prompt + k,
    )

    expected_burst = (
        b_pipe.draft.latency_ns
        + b_first.verify_drafted.latency_ns
        + sum(verify_periods[1:])
        + verify_bonus_period
    )
    assert m_pipe.latency_ns_per_token * float(k + 1) == pytest.approx(expected_burst)


def test_layer_pipelined_keeps_draft_phase_serialized() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=4, histogram={0: 0.4, 2: 0.3, 4: 0.3})
    hw_serial = _base_knob_hardware(soc={"schedule": "serialized"})
    hw_pipe = _base_knob_hardware(soc={"schedule": "layer-pipelined"})

    _, b_serial = estimate_point(model=model, hardware=hw_serial, stats=stats, l_prompt=64)
    _, b_pipe = estimate_point(model=model, hardware=hw_pipe, stats=stats, l_prompt=64)

    assert b_pipe.draft.energy_pj == pytest.approx(b_serial.draft.energy_pj)
    assert b_pipe.draft.latency_ns == pytest.approx(b_serial.draft.latency_ns)


def test_layer_pipelined_can_overlap_draft_kv_memory_with_existing_compute() -> None:
    model, normal_hw, stats, l_prompt = _memory_hardware(k=2, histogram={2: 1.0}, l_prompt=64)
    normal_hw.soc.schedule = "layer-pipelined"

    overlap_hw = normal_hw.model_copy(deep=True)
    overlap_hw.soc.draft_kv_memory_overlap = "full"

    m_normal, b_normal = estimate_point(model=model, hardware=normal_hw, stats=stats, l_prompt=l_prompt)
    m_overlap, b_overlap = estimate_point(model=model, hardware=overlap_hw, stats=stats, l_prompt=l_prompt)

    committed = float(stats.k + 1)
    draft_compute_latency = b_overlap.draft.latency_ns - b_overlap.draft.stages.kv_cache_latency_ns
    expected_reduction = b_overlap.draft.latency_ns - max(
        draft_compute_latency,
        b_overlap.draft.stages.kv_cache_latency_ns,
    )

    assert b_overlap.draft.energy_pj == pytest.approx(b_normal.draft.energy_pj)
    assert b_overlap.draft.memory_traffic == b_normal.draft.memory_traffic
    assert b_overlap.draft.latency_ns == pytest.approx(b_normal.draft.latency_ns)
    assert m_overlap.latency_ns_per_token == pytest.approx(m_normal.latency_ns_per_token - expected_reduction / committed)
    assert m_overlap.energy_pj_per_token == pytest.approx(m_normal.energy_pj_per_token)
    assert m_overlap.throughput_tokens_per_s > m_normal.throughput_tokens_per_s


def test_verify_setup_is_charged_once_per_burst() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    hardware = _base_knob_hardware(
        soc={
            "verify_setup": {"energy_pj_per_burst": 10.0, "latency_ns_per_burst": 100.0},
        }
    )

    _, b1 = estimate_point(model=model, hardware=hardware, stats=SpeculationStats(k=1, histogram={0: 1.0}), l_prompt=64)
    _, b4 = estimate_point(model=model, hardware=hardware, stats=SpeculationStats(k=4, histogram={0: 1.0}), l_prompt=64)

    assert b1.verify_bonus.stages.control_latency_ns == pytest.approx(b4.verify_bonus.stages.control_latency_ns)
    assert b1.verify_bonus.stages.control_latency_ns == pytest.approx(model.n_layers * 100.0)


def test_attention_cim_units_scale_qk_pv_latency_and_area() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})

    # Attention SRAM-CIM unit split:
    # - SRAM storage area from CACTI-style memory area/capacity ratio
    # - MAC logic area from a separate per-unit knob (to be replaced by DC later)
    hw1 = _base_knob_hardware(
        soc={"attention_cim_units": 1, "attention_cim_mac_area_mm2_per_unit": 0.25},
        memory={"attention_cim_sram": {"area_mm2": 2.0, "capacity_bytes": 131072}},
    )
    hw8 = _base_knob_hardware(
        soc={"attention_cim_units": 8, "attention_cim_mac_area_mm2_per_unit": 0.25},
        memory={"attention_cim_sram": {"area_mm2": 2.0, "capacity_bytes": 131072}},
    )

    _, b1 = estimate_point(model=model, hardware=hw1, stats=stats, l_prompt=64)
    _, b8 = estimate_point(model=model, hardware=hw8, stats=stats, l_prompt=64)

    # QK/PV are mapped to SRAM-CIM attention units: latency scales with unit count,
    # while energy remains per-MAC.
    assert b8.draft.stages.qk_latency_ns == pytest.approx(b1.draft.stages.qk_latency_ns / 8.0)
    assert b8.draft.stages.pv_latency_ns == pytest.approx(b1.draft.stages.pv_latency_ns / 8.0)
    assert b8.draft.stages.qk_energy_pj == pytest.approx(b1.draft.stages.qk_energy_pj)
    assert b8.draft.stages.pv_energy_pj == pytest.approx(b1.draft.stages.pv_energy_pj)

    assert hw1.analog is not None
    # activation_bits=12 -> 2 bytes/element, logical array = 128x128 elements
    unit_sram_bytes = float(hw1.analog.xbar_size * hw1.analog.xbar_size * 2)
    unit_sram_area = unit_sram_bytes * (2.0 / 131072.0)
    unit_mac_area = 0.25
    expected_delta_sram = float(model.n_layers) * (8.0 - 1.0) * unit_sram_area
    expected_delta_mac = float(model.n_layers) * (8.0 - 1.0) * unit_mac_area

    r1 = estimate_sweep(model=model, hardware=hw1, stats=stats, prompt_lengths=[64]).model_dump(mode="json")
    r8 = estimate_sweep(model=model, hardware=hw8, stats=stats, prompt_lengths=[64]).model_dump(mode="json")
    c1 = r1["area_breakdown_mm2"]["on_chip_components"]
    c8 = r8["area_breakdown_mm2"]["on_chip_components"]
    assert c8["attention_cim_sram_mm2"] - c1["attention_cim_sram_mm2"] == pytest.approx(expected_delta_sram)
    assert c8["attention_cim_mac_mm2"] - c1["attention_cim_mac_mm2"] == pytest.approx(expected_delta_mac)
    # Base digital overhead remains separate from attention-CIM split components.
    assert c8["digital_overhead_mm2"] == pytest.approx(c1["digital_overhead_mm2"])


def test_attention_cim_sram_energy_is_charged_separately_from_attention_mac_logic() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})
    l_prompt = 64
    energy_pj_per_byte = 2.5

    hw0 = _base_knob_hardware(soc={"attention_cim_units": 4})
    hw1 = _base_knob_hardware(
        soc={"attention_cim_units": 4},
        memory={
            "attention_cim_sram": {
                "read_energy_pj_per_byte": energy_pj_per_byte,
                "read_bandwidth_GBps": 1_000.0,
                "read_latency_ns": 0.0,
            }
        },
    )

    _, b0 = estimate_point(model=model, hardware=hw0, stats=stats, l_prompt=l_prompt)
    _, b1 = estimate_point(model=model, hardware=hw1, stats=stats, l_prompt=l_prompt)

    qk_pv_ops = model.n_heads * l_prompt * model.d_head
    bytes_per_element = ceil(model.activation_bits / 8)
    expected_per_stage = float(model.n_layers) * float(qk_pv_ops) * float(bytes_per_element) * energy_pj_per_byte

    assert b1.draft.components.attention_cim_sram_energy_pj - b0.draft.components.attention_cim_sram_energy_pj == (
        pytest.approx(2.0 * expected_per_stage)
    )
    assert b1.draft.stages.qk_energy_pj - b0.draft.stages.qk_energy_pj == pytest.approx(expected_per_stage)
    assert b1.draft.stages.pv_energy_pj - b0.draft.stages.pv_energy_pj == pytest.approx(expected_per_stage)
    assert b1.draft.components.attention_engine_energy_pj == pytest.approx(b0.draft.components.attention_engine_energy_pj)


def test_draft_attention_kv_bits_scale_draft_attention_sram_traffic() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})

    base = _base_knob_hardware(
        soc={"attention_kv_bits": 8, "attention_cim_units": 1},
        memory={"attention_cim_sram": {"read_energy_pj_per_byte": 2.0, "read_bandwidth_GBps": 1.0}},
    )
    draft4 = _base_knob_hardware(
        soc={"attention_kv_bits": 8, "draft_attention_kv_bits": 4, "attention_cim_units": 1},
        memory={"attention_cim_sram": {"read_energy_pj_per_byte": 2.0, "read_bandwidth_GBps": 1.0}},
    )

    _, b_base = estimate_point(model=model, hardware=base, stats=stats, l_prompt=64)
    _, b_draft4 = estimate_point(model=model, hardware=draft4, stats=stats, l_prompt=64)

    assert b_base.draft.components is not None
    assert b_draft4.draft.components is not None
    assert b_base.verify_drafted.components is not None
    assert b_draft4.verify_drafted.components is not None
    assert b_draft4.draft.components.attention_cim_sram_energy_pj == pytest.approx(
        b_base.draft.components.attention_cim_sram_energy_pj / 2.0
    )
    assert b_draft4.draft.components.attention_cim_sram_latency_ns == pytest.approx(
        b_base.draft.components.attention_cim_sram_latency_ns / 2.0
    )
    assert b_draft4.verify_drafted.components.attention_cim_sram_energy_pj == pytest.approx(
        b_base.verify_drafted.components.attention_cim_sram_energy_pj
    )
    assert b_draft4.verify_drafted.components.attention_cim_sram_latency_ns == pytest.approx(
        b_base.verify_drafted.components.attention_cim_sram_latency_ns
    )


def test_split_draft_attention_k_and_v_bits_scale_attention_sram_traffic_independently() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=1, histogram={0: 1.0})

    base = _base_knob_hardware(
        soc={"attention_kv_bits": 16, "attention_cim_units": 1},
        memory={"attention_cim_sram": {"read_energy_pj_per_byte": 2.0, "read_bandwidth_GBps": 1.0}},
    )
    split = _base_knob_hardware(
        soc={"attention_kv_bits": 16, "draft_attention_k_bits": 8, "draft_attention_v_bits": 4, "attention_cim_units": 1},
        memory={"attention_cim_sram": {"read_energy_pj_per_byte": 2.0, "read_bandwidth_GBps": 1.0}},
    )

    _, b_base = estimate_point(model=model, hardware=base, stats=stats, l_prompt=64)
    _, b_split = estimate_point(model=model, hardware=split, stats=stats, l_prompt=64)

    assert b_split.draft.dpu_features.attention_qk_energy_pj == pytest.approx(
        b_base.draft.dpu_features.attention_qk_energy_pj / 2.0
    )
    assert b_split.draft.dpu_features.attention_pv_energy_pj == pytest.approx(
        b_base.draft.dpu_features.attention_pv_energy_pj / 4.0
    )
    assert b_split.verify_drafted.dpu_features.attention_qk_energy_pj == pytest.approx(
        b_base.verify_drafted.dpu_features.attention_qk_energy_pj
    )
    assert b_split.verify_drafted.dpu_features.attention_pv_energy_pj == pytest.approx(
        b_base.verify_drafted.dpu_features.attention_pv_energy_pj
    )


def test_max_context_tokens_enforced_when_set() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=4, histogram={0: 1.0})

    hardware = _base_knob_hardware(
        memory={
            "kv_cache": {"max_context_tokens": 64},
        }
    )

    with pytest.raises(ValueError, match=r"max_context_tokens"):
        estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=61)


def test_max_context_tokens_not_enforced_when_unset() -> None:
    model = ModelConfig.model_validate(BASE_MODEL)
    stats = SpeculationStats(k=4, histogram={0: 1.0})

    hardware = _base_knob_hardware(
        memory={
            "kv_cache": {},
        }
    )

    estimate_point(model=model, hardware=hardware, stats=stats, l_prompt=61)
