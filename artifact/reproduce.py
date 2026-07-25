#!/usr/bin/env python3
"""Run the ResSpec simulator, calculator, figures, and paper pipeline."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import queue
import shlex
import shutil
import subprocess
import sys
import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments import ExperimentJob, discover_jobs, validate_output


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifact"
ASSET_MANIFEST = ARTIFACT / "assets.json"
FIGURE_MANIFEST = ARTIFACT / "manifest.json"
DEFAULT_OUTPUT = ROOT / "artifact-output"
OUTPUT_MARKER = ".resspec-artifact-output"
GPU_PYTHON = os.environ.get("RESSPEC_GPU_PYTHON", sys.executable)
AE_JOB_IDS = {
    "main/k_sweep_qwen3_1p7b_draftdelta_exactadc6_verify12_draftdac8_k1to10_s100"
}
AE_FROZEN_DRAFT = (
    "checkpoints/Qwen/Qwen3-1.7B/"
    "model_wikitext_noise_ft_rel10_write_cons_step400_frozen_noise_seed1234_sm80.pth"
)
AE_FROZEN_DRAFT_METADATA = AE_FROZEN_DRAFT + ".meta.json"
AE_REFERENCE_RESULT = {
    "model": "Qwen3-1.7B",
    "draft_adc_bits": 6,
    "verify_adc_bits": 10,
    "k": 4,
    "expected_accepted_tokens": 3.899830220713073,
    "throughput_tokens_per_s": 28180.473269008653,
    "throughput_speedup_vs_baseline": 2.1105383754583737,
}


class ArtifactError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_sha256(root: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix == ".pyc" or path.name == ".DS_Store":
            continue
        if any(part.endswith(".egg-info") for part in path.parts):
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
        count += 1
    return count, digest.hexdigest()


def validate_source_snapshots() -> dict[str, Any]:
    manifest = read_json(ARTIFACT / "src" / "snapshot.json")
    records = {}
    for key, directory in (("simulator", "selfspec-gpt"), ("calculator", "selfspec-calculator")):
        count, actual = source_tree_sha256(ARTIFACT / "src" / directory)
        expected = manifest[key]["tree_sha256"]
        if actual != expected or count != int(manifest[key]["file_count"]):
            raise ArtifactError(
                f"{key} snapshot mismatch: expected {manifest[key]['file_count']} files/{expected}, "
                f"found {count}/{actual}"
            )
        records[key] = {"files": count, "tree_sha256": actual}
    return records


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare_output(path: Path, *, clean: bool) -> None:
    path = path.resolve()
    if path == ROOT or path.is_relative_to(ROOT / "artifact") or path.is_relative_to(ROOT / ".git"):
        raise ArtifactError(f"unsafe output path: {path}")
    marker = path / OUTPUT_MARKER
    if clean and path.exists():
        if not marker.is_file():
            raise ArtifactError(f"refusing to remove unowned output directory: {path}")
        shutil.rmtree(path)
    elif path.exists() and not marker.is_file() and any(path.iterdir()):
        raise ArtifactError(
            f"refusing to claim nonempty output directory without {OUTPUT_MARKER}: {path}"
        )
    path.mkdir(parents=True, exist_ok=True)
    marker.write_text("ResSpec artifact output\n", encoding="ascii")


def run_command(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    env: dict[str, str] | None = None,
    quiet: bool = False,
) -> None:
    display = shlex.join(command)
    print(f"+ {display}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {display}\n\n")
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            if not quiet:
                print(line, end="", flush=True)
        code = process.wait()
    if code:
        raise ArtifactError(f"command exited {code}; see {log_path}")


def validate_assets(asset_root: Path, *, require_checkpoints: bool) -> dict[str, Any]:
    manifest = read_json(ASSET_MANIFEST)
    checked = []
    missing = []
    mismatched = []
    for record in manifest["files"]:
        if record["tier"] == "core" and not require_checkpoints:
            continue
        path = asset_root / record["destination"]
        if not path.is_file():
            missing.append(record["destination"])
            continue
        actual_size = path.stat().st_size
        if actual_size != int(record["bytes"]):
            mismatched.append(
                f"{record['destination']}: expected {record['bytes']} bytes, found {actual_size}"
            )
            continue
        actual_hash = sha256(path)
        if actual_hash != record["sha256"]:
            mismatched.append(
                f"{record['destination']}: expected {record['sha256']}, found {actual_hash}"
            )
            continue
        checked.append(record["destination"])
    if missing or mismatched:
        details = [*(f"missing: {item}" for item in missing), *mismatched]
        raise ArtifactError("asset validation failed:\n  " + "\n  ".join(details))
    return {
        "asset_root": str(asset_root),
        "files_checked": len(checked),
        "checkpoints_required": require_checkpoints,
        "checkpoint_payload_bytes": manifest["checkpoint_payload_bytes"],
    }


def validate_job_assets(
    jobs: list[ExperimentJob], asset_root: Path
) -> dict[str, Any]:
    manifest = read_json(ASSET_MANIFEST)
    records = {record["destination"]: record for record in manifest["files"]}
    checked = []
    for path in sorted({path for job in jobs for path in job.required_assets(asset_root)}):
        try:
            destination = path.relative_to(asset_root).as_posix()
        except ValueError as exc:
            raise ArtifactError(f"job asset is outside the asset root: {path}") from exc
        record = records.get(destination)
        if record is None:
            raise ArtifactError(f"job asset is not recorded in assets.json: {destination}")
        if not path.is_file():
            raise ArtifactError(f"job asset is missing: {destination}")
        actual_size = path.stat().st_size
        if actual_size != int(record["bytes"]):
            raise ArtifactError(
                f"job asset size mismatch for {destination}: "
                f"expected {record['bytes']}, found {actual_size}"
            )
        actual_hash = sha256(path)
        if actual_hash != record["sha256"]:
            raise ArtifactError(
                f"job asset hash mismatch for {destination}: "
                f"expected {record['sha256']}, found {actual_hash}"
            )
        checked.append(destination)
    return {"files_checked": len(checked), "files": checked}


def validate_reference_bundle() -> dict[str, int]:
    jobs = discover_jobs(ROOT, paper_only=True)
    counts: dict[str, int] = {}
    failures = []
    for job in jobs:
        # Main reference files carry post-hoc projection metadata, so their
        # histogram integrity is checked here and historical knobs are restored
        # only when commands are reconstructed.
        payload = read_json(job.template_path)
        if job.kind == "sweep":
            for k_text, record in payload["results_by_k"].items():
                k = int(k_text)
                counts_row = record.get("counts")
                if not isinstance(counts_row, list) or len(counts_row) != k + 1:
                    failures.append(f"{job.template_path}: invalid K={k} histogram")
                    break
                total = sum(counts_row)
                if total <= 0 or total != int(record["total_bursts"]):
                    failures.append(f"{job.template_path}: inconsistent K={k} total")
                    break
        counts[job.category] = counts.get(job.category, 0) + 1
    if failures:
        raise ArtifactError("reference validation failed:\n  " + "\n  ".join(failures))
    return counts


def _histogram_mean_and_variance(counts: list[float]) -> tuple[float, float, float]:
    total = sum(counts)
    if total <= 0:
        raise ArtifactError("acceptance histogram must contain at least one observation")
    mean = sum(index * count for index, count in enumerate(counts)) / total
    if total <= 1:
        return total, mean, 0.0
    variance = (
        sum(count * (index - mean) ** 2 for index, count in enumerate(counts))
        / (total - 1.0)
    )
    return total, mean, variance


def _standardized_excess(delta: float, floor: float, standard_error: float) -> float:
    excess = max(0.0, delta - floor)
    if excess == 0.0:
        return 0.0
    if standard_error == 0.0:
        return math.inf
    return excess / standard_error


def compare_acceptance(
    job: ExperimentJob,
    output: Path,
    tolerance: float,
    standard_error_multiplier: float = 4.0,
) -> dict[str, float]:
    if job.kind != "sweep":
        return {
            "max_mean_delta": 0.0,
            "max_bin_probability_delta": 0.0,
            "max_mean_standardized_excess": 0.0,
            "max_bin_probability_standardized_excess": 0.0,
        }
    actual = read_json(output)["results_by_k"]
    expected = job.payload["results_by_k"]
    maximum_mean = 0.0
    maximum_bin = 0.0
    maximum_mean_excess = 0.0
    maximum_bin_excess = 0.0
    failures = []
    for k in expected:
        actual_counts = [float(value) for value in actual[k]["counts"]]
        expected_counts = [float(value) for value in expected[k]["counts"]]
        actual_total, actual_mean, actual_variance = _histogram_mean_and_variance(
            actual_counts
        )
        expected_total, expected_mean, expected_variance = _histogram_mean_and_variance(
            expected_counts
        )

        mean_delta = abs(actual_mean - expected_mean)
        mean_standard_error = math.sqrt(
            actual_variance / actual_total + expected_variance / expected_total
        )
        mean_excess = _standardized_excess(
            mean_delta, tolerance, mean_standard_error
        )
        maximum_mean = max(maximum_mean, mean_delta)
        maximum_mean_excess = max(maximum_mean_excess, mean_excess)
        if mean_excess > standard_error_multiplier:
            failures.append(
                f"K={k} mean delta={mean_delta:.6f}, allowed="
                f"{tolerance + standard_error_multiplier * mean_standard_error:.6f}"
            )

        for index, (actual_count, expected_count) in enumerate(
            zip(actual_counts, expected_counts, strict=True)
        ):
            actual_probability = actual_count / actual_total
            expected_probability = expected_count / expected_total
            bin_delta = abs(actual_probability - expected_probability)
            bin_standard_error = math.sqrt(
                actual_probability * (1.0 - actual_probability) / actual_total
                + expected_probability
                * (1.0 - expected_probability)
                / expected_total
            )
            bin_excess = _standardized_excess(
                bin_delta, tolerance, bin_standard_error
            )
            maximum_bin = max(maximum_bin, bin_delta)
            maximum_bin_excess = max(maximum_bin_excess, bin_excess)
            if bin_excess > standard_error_multiplier:
                failures.append(
                    f"K={k} bin={index} delta={bin_delta:.6f}, allowed="
                    f"{tolerance + standard_error_multiplier * bin_standard_error:.6f}"
                )

    if failures:
        raise ArtifactError(
            f"{job.job_id}: acceptance drift exceeds the {tolerance:.6f} "
            f"absolute floor plus {standard_error_multiplier:.1f} standard errors "
            f"({'; '.join(failures[:4])})"
        )
    return {
        "max_mean_delta": maximum_mean,
        "max_bin_probability_delta": maximum_bin,
        "max_mean_standardized_excess": maximum_mean_excess,
        "max_bin_probability_standardized_excess": maximum_bin_excess,
        "acceptance_absolute_tolerance_floor": tolerance,
        "acceptance_standard_error_multiplier": standard_error_multiplier,
    }


def run_gpu_jobs(
    jobs: list[ExperimentJob],
    *,
    asset_root: Path,
    job_root: Path,
    logs: Path,
    devices: list[str],
    tolerance: float,
    standard_error_multiplier: float,
) -> list[dict[str, Any]]:
    pending: queue.Queue[ExperimentJob] = queue.Queue()
    records: list[dict[str, Any]] = []
    records_lock = threading.Lock()
    stop = threading.Event()
    for job in jobs:
        final = job.output_path(job_root)
        partial = final.with_suffix(final.suffix + ".partial")
        recovered = False
        for candidate, status in ((final, "reused"), (partial, "recovered-partial")):
            validation = validate_output(job, candidate)
            if not validation.ok:
                continue
            try:
                drift = compare_acceptance(
                    job, candidate, tolerance, standard_error_multiplier
                )
            except ArtifactError:
                continue
            if candidate == partial:
                partial.replace(final)
            records.append(
                {
                    "job_id": job.job_id,
                    "status": status,
                    "output": str(final),
                    **drift,
                }
            )
            recovered = True
            break
        if not recovered:
            pending.put(job)

    print(
        f"GPU schedule: {len(records)} complete, {pending.qsize()} pending, "
        f"{len(devices)} worker(s). Outputs are resumable.",
        flush=True,
    )
    errors: list[str] = []

    def worker(device: str) -> None:
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            final = job.output_path(job_root)
            partial = final.with_suffix(final.suffix + ".partial")
            final.parent.mkdir(parents=True, exist_ok=True)
            partial.unlink(missing_ok=True)
            command = job.command(
                asset_root=asset_root,
                output_root=job_root,
                device=device,
                simulator_root=ARTIFACT / "src" / "selfspec-gpt",
                python_executable=GPU_PYTHON,
            )
            command[-1] = str(partial)
            try:
                run_command(
                    command,
                    cwd=ARTIFACT / "src" / "selfspec-gpt",
                    log_path=logs / "gpu" / f"{job.category}-{Path(job.output_name).stem}.log",
                    env={"PYTHONHASHSEED": "0"},
                    quiet=True,
                )
                validation = validate_output(job, partial)
                if not validation.ok:
                    raise ArtifactError("; ".join(validation.errors))
                drift = compare_acceptance(
                    job, partial, tolerance, standard_error_multiplier
                )
                partial.replace(final)
                with records_lock:
                    records.append(
                        {
                            "job_id": job.job_id,
                            "status": "completed",
                            "device": device,
                            "output": str(final),
                            **drift,
                        }
                    )
                print(f"[{device}] complete {job.job_id}", flush=True)
            except Exception as exc:  # noqa: BLE001
                with records_lock:
                    errors.append(f"{job.job_id} on {device}: {exc}")
                stop.set()
            finally:
                pending.task_done()

    threads = [threading.Thread(target=worker, args=(device,), daemon=False) for device in devices]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise ArtifactError("GPU experiment failed:\n  " + "\n  ".join(errors))
    return sorted(records, key=lambda row: row["job_id"])


def materialize_calculator_inputs(job_root: Path, sim_root: Path) -> None:
    sim_root.mkdir(parents=True, exist_ok=True)
    mapping = {
        "main": "main",
        "mt": "mt_bench",
        "verify_adc": "verify_adc",
        "prompt_length": "prompt_length",
        "delta": "delta_ablation",
        "no_delta": "no_delta_ablation",
        "standalone": "standalone",
        "gpu_baseline": "gpu_baseline",
    }
    for source_name, destination_name in mapping.items():
        source = job_root / source_name
        destination = sim_root / destination_name
        if destination.exists():
            shutil.rmtree(destination)
        if source.is_dir():
            shutil.copytree(source, destination)


def overlay_job_results(
    jobs: list[ExperimentJob], job_root: Path, sim_root: Path
) -> list[dict[str, str]]:
    mapping = {
        "main": "main",
        "mt": "mt_bench",
        "verify_adc": "verify_adc",
        "prompt_length": "prompt_length",
        "delta": "delta_ablation",
        "no_delta": "no_delta_ablation",
        "standalone": "standalone",
        "gpu_baseline": "gpu_baseline",
    }
    records = []
    for job in jobs:
        source = job.output_path(job_root)
        destination_dir = sim_root / mapping[job.category]
        reference = destination_dir / job.reference_output_name
        destination = destination_dir / job.output_name
        reference.unlink(missing_ok=True)
        if destination != reference:
            destination.unlink(missing_ok=True)
        shutil.copy2(source, destination)
        records.append(
            {
                "job_id": job.job_id,
                "fresh_output": str(source),
                "calculator_input": str(destination),
                "replaced_reference": str(reference),
            }
        )
    return records


def stage_replay_inputs(sim_root: Path) -> None:
    if sim_root.exists():
        shutil.rmtree(sim_root)
    references = ARTIFACT / "reference"
    mapping = {
        references / "raw" / "main": sim_root / "main",
        references / "raw" / "mt_bench": sim_root / "mt_bench",
        references / "raw" / "verify_adc": sim_root / "verify_adc",
        references / "raw" / "prompt_length": sim_root / "prompt_length",
        references / "raw" / "delta_ablation": sim_root / "delta_ablation",
        references / "raw" / "no_delta_ablation": sim_root / "no_delta_ablation",
        references / "raw" / "standalone": sim_root / "standalone",
        references / "raw" / "gpu_baseline": sim_root / "gpu_baseline",
        references / "measurements": sim_root / "measurements",
        references / "clean_vs_noise": sim_root / "clean_vs_noise",
    }
    for source, destination in mapping.items():
        shutil.copytree(source, destination)


def select_ae_jobs(jobs: list[ExperimentJob]) -> list[ExperimentJob]:
    selected = [job for job in jobs if job.job_id in AE_JOB_IDS]
    selected_ids = {job.job_id for job in selected}
    if selected_ids != AE_JOB_IDS:
        missing = sorted(AE_JOB_IDS - selected_ids)
        unexpected = sorted(selected_ids - AE_JOB_IDS)
        raise ArtifactError(
            "AE profile does not match the experiment inventory: "
            f"missing={missing}, unexpected={unexpected}"
        )
    portable = []
    for job in selected:
        payload = copy.deepcopy(job.payload)
        # CUDA RNG streams differ across GPU architectures. Load the paper's
        # exact SM80-generated write-noise realization instead of resampling it.
        payload["model"]["draft_checkpoint_path"] = AE_FROZEN_DRAFT
        payload["model"]["draft_checkpoint_metadata_path"] = (
            AE_FROZEN_DRAFT_METADATA
        )
        payload["knobs"]["draft_noise_std"] = [0.0, 0.0, 0.0]
        portable.append(replace(job, payload=payload))
    return portable


def stage_checked_figure_data(destination: Path) -> Path:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(ROOT / "scripts" / "figures" / "data", destination)
    stable_sources = {
        "qwen3_1p7b_hyflexpim_6_10_k8_breakdown_tidy.csv": (
            "qwen3_1p7b_hyflexpim_6_10_k8_breakdown_tidy_*.csv"
        ),
        "qwen3_1p7b_hyflexpim_6_10_k8_total_energy_components.csv": (
            "qwen3_1p7b_hyflexpim_6_10_k8_total_energy_components_*.csv"
        ),
        "qwen3_1p7b_hyflexpim_6_10_k8_stage_latency.csv": (
            "qwen3_1p7b_hyflexpim_6_10_k8_stage_latency_*.csv"
        ),
    }
    for stable_name, pattern in stable_sources.items():
        matches = sorted(destination.glob(pattern))
        if not matches:
            raise ArtifactError(f"checked figure data is missing {pattern}")
        shutil.copy2(matches[-1], destination / stable_name)
    return destination


def valid_delta_measurement(path: Path) -> bool:
    try:
        payload = read_json(path)
        cdf = payload["cdf"]
        aggregate = payload["aggregate"]
        return (
            payload["prompt_len"] == 64
            and payload["generated_tokens_per_prompt"] == 32
            and payload["num_prompts"] == 8
            and len(cdf["bin_centers"]) == 400
            and len(cdf["absolute"]) == 400
            and len(cdf["delta"]) == 400
            and int(aggregate["abs_count"]) > 0
            and int(aggregate["delta_count"]) > 0
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def valid_quality_measurement(path: Path) -> bool:
    try:
        payload = read_json(path)
        models = payload["models"]
        expected_models = {"qwen0p6b", "llama3p2_1b", "qwen3_1p7b"}
        expected_modes = {
            "fp",
            "verify8_delta_dac8",
            "verify9_delta_dac8",
            "verify10_delta_dac8",
        }
        return (
            payload["limit"] == 100
            and payload["seq_len"] == 96
            and {row["model_id"] for row in models} == expected_models
            and all(
                {mode["mode"] for mode in row["modes"]} == expected_modes
                and all(
                    int(mode["total_tokens"]) == 9600
                    and math.isfinite(float(mode["loss"]))
                    and math.isfinite(float(mode["ppl"]))
                    for mode in row["modes"]
                )
                for row in models
            )
        )
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def valid_clean_result(path: Path, model_id: str) -> bool:
    try:
        payload = read_json(path)
        quality = payload["quality"]
        acceptance = payload["acceptance"]
        if payload["model_id"] != model_id:
            return False
        for condition in ("clean", "noisy"):
            if not all(
                math.isfinite(float(quality[condition][key])) and float(quality[condition][key]) > 0
                for key in ("loss", "ppl")
            ):
                return False
            for experiment in ("write_noise_only", "adc_hardware"):
                mean = acceptance[experiment][condition]["stats"]["mean_accepted"]
                if not math.isfinite(float(mean)) or float(mean) < 0:
                    return False
        return True
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def run_secondary_gpu_measurements(
    *, asset_root: Path, sim_root: Path, devices: list[str], logs: Path
) -> None:
    device = devices[0]
    measurements = sim_root / "measurements"
    measurements.mkdir(parents=True, exist_ok=True)
    delta_output = measurements / "qwen0p6b_decode_stats.json"
    if not valid_delta_measurement(delta_output):
        run_command(
            [
                GPU_PYTHON,
                str(ARTIFACT / "experiments" / "measure_delta_cdf.py"),
                "--simulator-root",
                str(ARTIFACT / "src" / "selfspec-gpt"),
                "--checkpoint",
                str(
                    asset_root
                    / "checkpoints/Qwen/Qwen3-0.6B/model_wikitext_clean_ft_ceonly_step50.pth"
                ),
                "--prompts",
                str(asset_root / "prompts/wikitext103_test_prompts_300.txt"),
                "--device",
                device,
                "--output",
                str(delta_output),
            ],
            cwd=ROOT,
            log_path=logs / "gpu" / "delta-cdf.log",
        )
    quality_output = measurements / "verify_quality_adc_sensitivity.json"
    if not valid_quality_measurement(quality_output):
        run_command(
            [
                GPU_PYTHON,
                str(ARTIFACT / "experiments" / "verify_quality_adc.py"),
                "--simulator-root",
                str(ARTIFACT / "src" / "selfspec-gpt"),
                "--asset-root",
                str(asset_root),
                "--device",
                device,
                "--output",
                str(quality_output),
            ],
            cwd=ROOT,
            log_path=logs / "gpu" / "verify-quality.log",
        )
    clean_root = sim_root / "clean_vs_noise"
    clean_root.mkdir(parents=True, exist_ok=True)
    clean_errors: list[str] = []

    def run_clean_model(model_id: str, model_device: str) -> None:
        result = clean_root / model_id / "result.json"
        if valid_clean_result(result, model_id):
            return
        try:
            run_command(
                [
                    GPU_PYTHON,
                    str(ARTIFACT / "experiments" / "clean_vs_noise.py"),
                    "run-model",
                    "--model",
                    model_id,
                    "--simulator-root",
                    str(ARTIFACT / "src" / "selfspec-gpt"),
                    "--asset-root",
                    str(asset_root),
                    "--output-dir",
                    str(clean_root / model_id),
                    "--device",
                    model_device,
                ],
                cwd=ROOT,
                log_path=logs / "gpu" / f"clean-vs-noise-{model_id}.log",
                quiet=True,
            )
        except Exception as exc:  # noqa: BLE001
            clean_errors.append(f"{model_id}: {exc}")

    clean_queue: queue.Queue[str] = queue.Queue()
    for model_id in ("qwen0p6b", "llama3p2_1b", "qwen3_1p7b"):
        clean_queue.put(model_id)

    def clean_worker(model_device: str) -> None:
        while True:
            try:
                model_id = clean_queue.get_nowait()
            except queue.Empty:
                return
            try:
                run_clean_model(model_id, model_device)
            finally:
                clean_queue.task_done()

    clean_threads = []
    for model_device in devices:
        thread = threading.Thread(target=clean_worker, args=(model_device,), daemon=False)
        thread.start()
        clean_threads.append(thread)
    for thread in clean_threads:
        thread.join()
    if clean_errors:
        raise ArtifactError("clean/noise evaluation failed:\n  " + "\n  ".join(clean_errors))
    run_command(
        [
            GPU_PYTHON,
            str(ARTIFACT / "experiments" / "clean_vs_noise.py"),
            "aggregate",
            "--input-root",
            str(clean_root),
            "--output",
            str(clean_root / "paper_clean_vs_noise_resistance_main_table.csv"),
        ],
        cwd=ROOT,
        log_path=logs / "clean-vs-noise-aggregate.log",
    )


def write_dry_run(
    jobs: list[ExperimentJob], *, asset_root: Path, job_root: Path, devices: list[str], path: Path
) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -Eeuo pipefail",
        'GPU_PYTHON="${RESSPEC_GPU_PYTHON:-python3}"',
        "",
    ]
    for index, job in enumerate(jobs):
        command = job.command(
            asset_root=asset_root,
            output_root=job_root,
            device=devices[index % len(devices)],
            simulator_root=ARTIFACT / "src" / "selfspec-gpt",
            python_executable=GPU_PYTHON,
        )
        lines.append(f"# {job.job_id} [{job.runtime_tier}]")
        if job.calculator_projection:
            lines.append("# " + job.calculator_projection["note"])
        lines.append('"$GPU_PYTHON" ' + shlex.join(command[1:]))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)


def calculate(sim_root: Path, data_root: Path, logs: Path) -> None:
    run_command(
        [
            sys.executable,
            str(ARTIFACT / "calculate.py"),
            "--sim-root",
            str(sim_root),
            "--output-data-root",
            str(data_root),
        ],
        cwd=ROOT,
        log_path=logs / "calculator.log",
    )


def render_figures(data_root: Path, output_dir: Path, logs: Path) -> list[dict[str, Any]]:
    manifest = read_json(FIGURE_MANIFEST)
    source_date_epoch = str(manifest["source_date_epoch"])
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, figure in enumerate(manifest["figures"], start=1):
        substitutions = {
            "root": str(ROOT),
            "data_root": str(data_root),
            "output_dir": str(output_dir),
        }
        command = [
            sys.executable,
            str(ROOT / figure["script"]),
            *(part.format(**substitutions) for part in figure["arguments"]),
        ]
        run_command(
            command,
            cwd=ROOT,
            log_path=logs / f"figure-{index:02d}.log",
            env={
                "MPLBACKEND": "Agg",
                "PYTHONHASHSEED": "0",
                "SOURCE_DATE_EPOCH": source_date_epoch,
            },
        )
        outputs = []
        for name in figure["outputs"]:
            path = output_dir / name
            if not path.is_file() or path.stat().st_size < 1024:
                raise ArtifactError(f"figure script did not create {path}")
            outputs.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
        records.append({"paper_id": figure["paper_id"], "outputs": outputs})
    return records


def render_table_fragments(data_root: Path, output_dir: Path, logs: Path) -> list[dict[str, Any]]:
    names = (
        "attention_cim_provisioning_mt.tex",
        "standalone_draft_legacy.tex",
        "verify_adc_sensitivity.tex",
        "long_context_attention_cim_sensitivity.tex",
    )
    run_command(
        [
            sys.executable,
            str(ARTIFACT / "render_tables.py"),
            "--data-root",
            str(data_root),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        log_path=logs / "result-tables.log",
    )
    records = []
    for name in names:
        path = output_dir / name
        if not path.is_file() or path.stat().st_size < 64:
            raise ArtifactError(f"table renderer did not create {path}")
        records.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
    return records


def render_results(data_root: Path, output_root: Path, logs: Path) -> dict[str, Any]:
    results_root = output_root / "results"
    if results_root.exists():
        shutil.rmtree(results_root)
    table_records = render_table_fragments(data_root, results_root / "tables", logs)
    figure_records = render_figures(data_root, results_root / "figures", logs)
    return {
        "status": "complete",
        "root": str(results_root),
        "figures": figure_records,
        "tables": table_records,
    }


def validate_ae_key_result(data_root: Path) -> dict[str, Any]:
    result_path = (
        data_root
        / "current_workload_ppa_L64_T32"
        / "k_sweep_qwen3_1p7b_draftdelta_exactadc6_verify10_draftdac8_k1to10_s100.json"
    )
    payload = read_json(result_path)
    matches = [
        row["best_throughput"]
        for row in payload["best_by_prompt_length"]
        if int(row["l_prompt"]) == 64
    ]
    if len(matches) != 1:
        raise ArtifactError(f"AE key result is missing from {result_path}")
    best = matches[0]
    actual = {
        "k": int(best["k"]),
        "expected_accepted_tokens": float(best["expected_accepted_tokens"]),
        "throughput_tokens_per_s": float(
            best["speculative"]["throughput_tokens_per_s"]
        ),
        "throughput_speedup_vs_baseline": float(
            best["throughput_speedup_vs_baseline"]
        ),
    }
    if actual["k"] != int(AE_REFERENCE_RESULT["k"]):
        raise ArtifactError(
            f"AE key result selected K={actual['k']}; expected K={AE_REFERENCE_RESULT['k']}"
        )
    tolerances = {
        "expected_accepted_tokens": 0.02,
        "throughput_tokens_per_s": 0.03,
        "throughput_speedup_vs_baseline": 0.03,
    }
    deltas = {}
    for key, tolerance in tolerances.items():
        expected = float(AE_REFERENCE_RESULT[key])
        observed = actual[key]
        relative_delta = abs(observed - expected) / abs(expected)
        deltas[key] = relative_delta
        if relative_delta > tolerance:
            raise ArtifactError(
                f"AE key result {key} differs from the paper by {relative_delta:.2%}; "
                f"allowed {tolerance:.2%}"
            )
    return {
        "source": str(result_path),
        "actual": actual,
        "paper_reference": AE_REFERENCE_RESULT,
        "relative_deltas": deltas,
        "relative_tolerances": tolerances,
        "status": "within_tolerance",
    }


def run_calculator_tests(logs: Path) -> None:
    run_command(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ARTIFACT / "src" / "selfspec-calculator",
        log_path=logs / "calculator-tests.log",
        quiet=True,
    )
    run_command(
        [sys.executable, "-m", "pytest", "-q", str(ARTIFACT / "tests")],
        cwd=ROOT,
        log_path=logs / "artifact-tests.log",
        quiet=True,
    )


def gpu_environment_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "python_executable": GPU_PYTHON,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
    }
    probe = subprocess.run(
        [
            GPU_PYTHON,
            "-c",
            (
                "import json,platform,torch; "
                "print(json.dumps({'python':platform.python_version(),"
                "'torch':torch.__version__,'cuda_runtime':torch.version.cuda,"
                "'cudnn':torch.backends.cudnn.version(),'device_count':torch.cuda.device_count(),"
                "'devices':[{'logical_index':i,'name':torch.cuda.get_device_name(i),"
                "'uuid':str(getattr(torch.cuda.get_device_properties(i),'uuid','')),"
                "'total_memory_bytes':torch.cuda.get_device_properties(i).total_memory} "
                "for i in range(torch.cuda.device_count())]}))"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if probe.returncode == 0:
        try:
            record["runtime"] = json.loads(probe.stdout)
        except json.JSONDecodeError:
            record["runtime_probe_error"] = f"non-JSON output: {probe.stdout.strip()}"
    else:
        record["runtime_probe_error"] = probe.stderr.strip()
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version,power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
    )
    if smi.returncode == 0:
        record["nvidia_smi"] = [line.strip() for line in smi.stdout.splitlines() if line.strip()]
    else:
        record["nvidia_smi_error"] = smi.stderr.strip()
    return record


def environment_record(*, include_gpu: bool) -> dict[str, Any]:
    packages = {}
    for name in ("matplotlib", "numpy", "pydantic", "PyYAML"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    record = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }
    if include_gpu:
        record["gpu"] = gpu_environment_record()
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("ae", "full", "replay", "figures", "validate", "dry-run", "smoke"),
        default="ae",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--asset-root", type=Path, default=ARTIFACT / "assets")
    parser.add_argument("--devices", default=os.environ.get("RESSPEC_GPUS", "0"))
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--acceptance-tolerance", type=float, default=0.02)
    parser.add_argument(
        "--acceptance-standard-errors",
        type=float,
        default=4.0,
        help=(
            "Allowed empirical-distribution uncertainty in standard errors, "
            "in addition to --acceptance-tolerance"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mode = args.mode
    output_root = (args.output_dir or DEFAULT_OUTPUT / mode).expanduser().resolve()
    asset_root = args.asset_root.expanduser().resolve()
    devices = [
        value.strip() if value.strip().startswith("cuda:") else f"cuda:{value.strip()}"
        for value in args.devices.split(",")
        if value.strip()
    ]
    if args.acceptance_tolerance < 0:
        raise ArtifactError("--acceptance-tolerance must be non-negative")
    if args.acceptance_standard_errors < 0:
        raise ArtifactError("--acceptance-standard-errors must be non-negative")
    if mode in {"ae", "full", "smoke", "dry-run"} and not devices:
        raise ArtifactError("at least one CUDA device is required")
    paper_jobs = discover_jobs(ROOT, paper_only=True)
    selected_jobs = select_ae_jobs(paper_jobs) if mode == "ae" else []
    if mode == "smoke":
        selected_jobs = [job for job in paper_jobs if job.category == "standalone"]
    prepare_output(output_root, clean=args.clean)
    logs = output_root / "logs"
    report: dict[str, Any] = {
        "schema_version": 2,
        "mode": mode,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "environment": environment_record(include_gpu=mode in {"ae", "full", "smoke"}),
        "source_snapshots": validate_source_snapshots(),
        "assets": validate_assets(asset_root, require_checkpoints=mode == "full"),
        "reference_jobs": validate_reference_bundle(),
    }
    if selected_jobs:
        report["assets"]["selected_job_assets"] = validate_job_assets(
            selected_jobs, asset_root
        )
    if mode == "ae":
        report["ae_profile"] = {
            "write_noise_realization": "frozen paper realization",
            "draft_checkpoint": AE_FROZEN_DRAFT,
            "draft_checkpoint_metadata": AE_FROZEN_DRAFT_METADATA,
            "runtime_draft_noise_std": [0.0, 0.0, 0.0],
            "reason": (
                "CUDA random-number streams are GPU-architecture dependent; "
                "freezing the original SM80 realization makes the paper experiment "
                "portable to the reviewer RTX 4090 host"
            ),
            "acceptance_validation": {
                "absolute_tolerance_floor": args.acceptance_tolerance,
                "standard_error_multiplier": args.acceptance_standard_errors,
                "headline_relative_tolerances": {
                    "expected_accepted_tokens": 0.02,
                    "throughput_tokens_per_s": 0.03,
                    "throughput_speedup_vs_baseline": 0.03,
                },
            },
        }
    if mode == "validate":
        run_calculator_tests(logs)
    elif mode == "figures":
        checked_data = stage_checked_figure_data(output_root / "checked-data")
        report["figures"] = render_figures(
            checked_data, output_root / "figures", logs
        )
    elif mode in {"ae", "dry-run", "smoke", "full"}:
        jobs = selected_jobs if mode in {"ae", "smoke"} else paper_jobs
        job_root = output_root / "simulator-jobs"
        write_dry_run(jobs, asset_root=asset_root, job_root=job_root, devices=devices, path=output_root / "commands.sh")
        if mode == "dry-run":
            report["jobs"] = [job.as_dict(asset_root=asset_root, output_root=job_root) for job in jobs]
        else:
            if mode == "ae":
                print(
                    "AE profile: one paper-key simulator sweep, calculator tests, "
                    "then all result tables and figures.",
                    flush=True,
                )
                run_calculator_tests(logs)
            if mode == "full":
                print(
                    "Full paper sweep: about 500 A100-equivalent GPU-hours sequential. "
                    "Use RESSPEC_GPUS=0,1,...; rerunning resumes completed JSON files.",
                    flush=True,
                )
            report["jobs"] = run_gpu_jobs(
                jobs,
                asset_root=asset_root,
                job_root=job_root,
                logs=logs,
                devices=devices,
                tolerance=args.acceptance_tolerance,
                standard_error_multiplier=args.acceptance_standard_errors,
            )
            if mode in {"ae", "full"}:
                sim_root = output_root / "calculator-inputs"
                if mode == "ae":
                    stage_replay_inputs(sim_root)
                    report["fresh_inputs"] = overlay_job_results(
                        jobs, job_root, sim_root
                    )
                else:
                    materialize_calculator_inputs(job_root, sim_root)
                    run_secondary_gpu_measurements(
                        asset_root=asset_root,
                        sim_root=sim_root,
                        devices=devices,
                        logs=logs,
                    )
                data_root = output_root / "data"
                calculate(sim_root, data_root, logs)
                report["calculator"] = read_json(data_root / "calculator_manifest.json")
                if mode == "ae":
                    report["key_result"] = validate_ae_key_result(data_root)
                report["results"] = render_results(data_root, output_root, logs)
    elif mode == "replay":
        sim_root = output_root / "calculator-inputs"
        stage_replay_inputs(sim_root)
        data_root = output_root / "data"
        calculate(sim_root, data_root, logs)
        report["calculator"] = read_json(data_root / "calculator_manifest.json")
        report["results"] = render_results(data_root, output_root, logs)

    report["status"] = "complete"
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(output_root / "artifact-report.json", report)
    print(f"Artifact {mode} complete: {output_root / 'artifact-report.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ArtifactError as exc:
        print(f"artifact error: {exc}", file=sys.stderr)
        raise SystemExit(2)
