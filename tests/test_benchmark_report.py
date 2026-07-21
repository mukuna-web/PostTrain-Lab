from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from posttrain_lab.benchmark import (
    BenchmarkOutcome,
    BenchmarkPlan,
    BenchmarkProvenance,
    BenchmarkVariant,
    TrainOutcome,
    build_variant_result,
    correctness_gate,
)
from posttrain_lab.benchmark_report import (
    format_bytes,
    render_markdown,
    write_benchmark_artifacts,
)
from posttrain_lab.environment import EnvironmentInfo

BASELINE = BenchmarkVariant("baseline", 2, 8, gradient_checkpointing=False)
CHECKPOINT = BenchmarkVariant("grad-ckpt", 2, 8, gradient_checkpointing=True)


def _env(cuda: bool = True) -> EnvironmentInfo:
    return EnvironmentInfo(
        python_version="3.11.0",
        python_implementation="CPython",
        platform="Linux-x86_64",
        packages={"torch": "2.5.0", "trl": "0.22.0"},
        cuda_available=cuda,
        cuda_runtime_version="12.4" if cuda else None,
        gpu_name="Tesla T4" if cuda else None,
        gpu_total_memory_bytes=16 * 1024**3 if cuda else None,
        gpu_capability="7.5" if cuda else None,
        device_count=1 if cuda else 0,
    )


def _outcome(**overrides: Any) -> TrainOutcome:
    base = dict(
        train_loss=1.2,
        base_eval_loss=2.0,
        tuned_eval_loss=1.5,
        wall_time_s=12.5,
        train_samples=6,
        eval_sample_count=2,
        peak_allocated_bytes=3 * 1024**3,
        peak_reserved_bytes=4 * 1024**3,
        timing_synchronized=True,
    )
    base.update(overrides)
    return TrainOutcome(**base)  # type: ignore[arg-type]


def _built_outcome(cuda: bool = True) -> BenchmarkOutcome:
    provenance = BenchmarkProvenance(
        model_revision="a" * 40,
        dataset_name="databricks/databricks-dolly-15k",
        dataset_config="closed_qa",
        dataset_revision="b" * 40,
        dataset_license="CC BY-SA 3.0",
        dataset_source="https://huggingface.co/datasets/databricks/databricks-dolly-15k",
    )
    plan = BenchmarkPlan(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        variants=(BASELINE, CHECKPOINT),
        subset_size=8,
        provenance=provenance,
    )
    results = [
        build_variant_result(BASELINE, _outcome(peak_allocated_bytes=5 * 1024**3)),
        build_variant_result(CHECKPOINT, _outcome(peak_allocated_bytes=3 * 1024**3)),
    ]
    gate = correctness_gate(_env(cuda), results, holdout_leakage_count=0)
    return BenchmarkOutcome(
        environment=_env(cuda),
        plan=plan,
        dataset_fingerprint="f" * 64,
        sample_count=8,
        train_count=6,
        eval_count=2,
        holdout_leakage=0,
        results=results,
        gate=gate,
    )


def test_format_bytes_units() -> None:
    assert format_bytes(None) == "n/a"
    assert format_bytes(3 * 1024**3) == "3.00 GiB"
    assert format_bytes(512 * 1024**2) == "512.0 MiB"


def test_render_markdown_contains_sections_and_verdict() -> None:
    text = render_markdown(_built_outcome(cuda=True))
    assert "# PostTrain Lab — Colab benchmark report" in text
    assert "Runtime environment" in text
    assert "Tesla T4" in text
    assert "Correctness / evaluation gate" in text
    assert "Gate: PASSED" in text
    assert "CC BY-SA 3.0" in text
    assert "a" * 40 in text
    assert "CUDA-synchronized timing: True" in text


def test_render_markdown_warns_when_gate_fails() -> None:
    text = render_markdown(_built_outcome(cuda=False))
    assert "Gate: FAILED" in text
    assert "do not promote" in text


def test_write_benchmark_artifacts_creates_all_files(tmp_path: Path) -> None:
    outcome = _built_outcome(cuda=True)
    paths = write_benchmark_artifacts(outcome, tmp_path / "benchmark")

    assert set(paths) == {"environment", "benchmark", "csv", "report"}
    for path in paths.values():
        assert path.is_file()

    environment = json.loads(paths["environment"].read_text(encoding="utf-8"))
    assert environment["gpu_name"] == "Tesla T4"

    payload = json.loads(paths["benchmark"].read_text(encoding="utf-8"))
    assert payload["gate_passed"] is True
    assert len(payload["results"]) == 2

    csv_lines = paths["csv"].read_text(encoding="utf-8").strip().splitlines()
    assert csv_lines[0].startswith("variant,")
    assert len(csv_lines) == 3  # header + two variants


def test_csv_neutralizes_spreadsheet_formula_injection(tmp_path: Path) -> None:
    # A variant name is free text; a leading '=' must not become a live spreadsheet
    # formula when the CSV is opened.
    hostile = BenchmarkVariant("=cmd|calc", 2, 8, gradient_checkpointing=False)
    plan = BenchmarkPlan(model_name="m", variants=(hostile,), subset_size=8)
    results = [build_variant_result(hostile, _outcome())]
    outcome = BenchmarkOutcome(
        environment=_env(cuda=True),
        plan=plan,
        dataset_fingerprint="f" * 64,
        sample_count=8,
        train_count=6,
        eval_count=2,
        holdout_leakage=0,
        results=results,
        gate=correctness_gate(_env(True), results, holdout_leakage_count=0),
    )

    paths = write_benchmark_artifacts(outcome, tmp_path / "benchmark")
    body = paths["csv"].read_text(encoding="utf-8").strip().splitlines()[1]
    assert body.startswith("'=cmd|calc") or body.startswith('"\'=cmd|calc')
