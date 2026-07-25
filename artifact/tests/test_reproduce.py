import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT_ROOT))

import reproduce  # noqa: E402
from reproduce import ArtifactError, compare_acceptance  # noqa: E402


def _job(counts):
    total = sum(counts)
    mean = sum(index * count for index, count in enumerate(counts)) / total
    return SimpleNamespace(
        kind="sweep",
        job_id="test/sweep",
        payload={
            "results_by_k": {
                "2": {
                    "counts": counts,
                    "total_bursts": total,
                    "mean_accepted": mean,
                }
            }
        },
    )


def _write_result(path, counts):
    total = sum(counts)
    mean = sum(index * count for index, count in enumerate(counts)) / total
    path.write_text(
        json.dumps(
            {
                "results_by_k": {
                    "2": {
                        "counts": counts,
                        "total_bursts": total,
                        "mean_accepted": mean,
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def test_compare_acceptance_allows_sampling_scale_drift(tmp_path):
    output = tmp_path / "result.json"
    _write_result(output, [22, 23, 55])

    result = compare_acceptance(_job([20, 30, 50]), output, 0.02, 4.0)

    assert result["max_mean_delta"] == pytest.approx(0.03)
    assert result["max_bin_probability_delta"] == pytest.approx(0.07)
    assert result["max_bin_probability_standardized_excess"] < 4.0


def test_compare_acceptance_rejects_material_distribution_shift(tmp_path):
    output = tmp_path / "result.json"
    _write_result(output, [80, 10, 10])

    with pytest.raises(ArtifactError, match="acceptance drift exceeds"):
        compare_acceptance(_job([10, 10, 80]), output, 0.02, 4.0)


def test_compare_acceptance_keeps_absolute_floor_for_exact_histograms(tmp_path):
    output = tmp_path / "result.json"
    _write_result(output, [0, 0, 100])

    result = compare_acceptance(_job([0, 0, 100]), output, 0.02, 4.0)

    assert result["max_mean_delta"] == 0.0
    assert result["max_bin_probability_delta"] == 0.0


def test_run_gpu_jobs_recovers_completed_partial(tmp_path, monkeypatch):
    job_root = tmp_path / "jobs"
    final = job_root / "result.json"
    partial = final.with_suffix(".json.partial")
    partial.parent.mkdir(parents=True)
    _write_result(partial, [20, 30, 50])
    job = _job([20, 30, 50])
    job.output_path = lambda root: root / "result.json"
    monkeypatch.setattr(
        reproduce,
        "validate_output",
        lambda _job, path: SimpleNamespace(ok=path.is_file()),
    )

    records = reproduce.run_gpu_jobs(
        [job],
        asset_root=tmp_path / "assets",
        job_root=job_root,
        logs=tmp_path / "logs",
        devices=["cuda:0"],
        tolerance=0.02,
        standard_error_multiplier=4.0,
    )

    assert records[0]["status"] == "recovered-partial"
    assert final.is_file()
    assert not partial.exists()
