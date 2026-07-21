from __future__ import annotations

import csv
import json
from pathlib import Path

from posttrain_lab.benchmark import BenchmarkOutcome, VariantResult

_SPREADSHEET_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")

_CSV_COLUMNS = (
    "variant",
    "gradient_checkpointing",
    "effective_batch_size",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "wall_time_s",
    "timing_synchronized",
    "throughput_samples_per_s",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "train_loss",
    "base_eval_loss",
    "tuned_eval_loss",
    "eval_loss_delta",
    "tuned_perplexity",
    "eval_sample_count",
)


def _csv_cell(value: object) -> object:
    if isinstance(value, str) and value.startswith(_SPREADSHEET_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def format_bytes(value: int | None) -> str:
    if value is None:
        return "n/a"
    gib = value / (1024**3)
    if gib >= 1:
        return f"{gib:.2f} GiB"
    return f"{value / (1024**2):.1f} MiB"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _row_values(result: VariantResult) -> tuple[object, ...]:
    return (
        result.name,
        result.gradient_checkpointing,
        result.effective_batch_size,
        result.per_device_train_batch_size,
        result.gradient_accumulation_steps,
        round(result.wall_time_s, 4),
        result.timing_synchronized,
        round(result.throughput_samples_per_s, 4),
        result.peak_allocated_bytes,
        result.peak_reserved_bytes,
        round(result.train_loss, 6),
        round(result.base_eval_loss, 6),
        round(result.tuned_eval_loss, 6),
        round(result.eval_loss_delta, 6),
        round(result.tuned_perplexity, 4),
        result.eval_sample_count,
    )


def render_markdown(outcome: BenchmarkOutcome) -> str:
    env = outcome.environment
    lines: list[str] = []
    lines.append("# PostTrain Lab — Colab benchmark report")
    lines.append("")
    lines.append(
        "Performance is measured independently of model-quality claims. A leaner or "
        "faster variant is only promotable when the correctness gate below passes."
    )
    lines.append("")
    lines.append("## Runtime environment (captured, not assumed)")
    lines.append("")
    lines.append(f"- GPU: `{env.gpu_name}`  (CUDA available: {env.cuda_available})")
    lines.append(f"- GPU memory: {format_bytes(env.gpu_total_memory_bytes)}")
    lines.append(f"- CUDA runtime: `{env.cuda_runtime_version}`  capability `{env.gpu_capability}`")
    lines.append(f"- Python: `{env.python_version}` ({env.python_implementation})")
    lines.append(f"- Platform: `{env.platform}`")
    versions = ", ".join(f"{name}={value}" for name, value in env.packages.items())
    lines.append(f"- Packages: {versions}")
    lines.append("")
    lines.append("## Dataset")
    lines.append("")
    lines.append(f"- Fingerprint: `{outcome.dataset_fingerprint}`")
    lines.append(
        f"- Samples: {outcome.sample_count}  (train {outcome.train_count} / eval {outcome.eval_count})"
    )
    lines.append(f"- Held-out leakage (train∩eval prompts): {outcome.holdout_leakage}")
    lines.append(f"- Model: `{outcome.plan.model_name}`")
    provenance = outcome.plan.provenance
    if provenance is None:
        lines.append("- Immutable model/dataset provenance: not recorded")
    else:
        lines.append(f"- Model revision: `{provenance.model_revision}`")
        lines.append(
            f"- Dataset source: `{provenance.dataset_name}` / `{provenance.dataset_config}`"
        )
        lines.append(f"- Dataset revision: `{provenance.dataset_revision}`")
        lines.append(f"- Dataset license: {provenance.dataset_license}")
        lines.append(f"- Dataset URL/source: `{provenance.dataset_source}`")
    lines.append(f"- Constant effective batch size: {outcome.plan.effective_batch_size}")
    synchronized = bool(outcome.results) and all(
        result.timing_synchronized for result in outcome.results
    )
    lines.append(f"- CUDA-synchronized timing: {synchronized}")
    lines.append("")
    lines.append("## Variant measurements")
    lines.append("")
    lines.append(
        "| Variant | Grad ckpt | Peak alloc | Peak reserved | Throughput (samp/s) | "
        "Wall (s) | Train loss | Tuned eval loss | Δ eval loss |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for result in outcome.results:
        lines.append(
            f"| {result.name} | {result.gradient_checkpointing} "
            f"| {format_bytes(result.peak_allocated_bytes)} "
            f"| {format_bytes(result.peak_reserved_bytes)} "
            f"| {result.throughput_samples_per_s:.3f} "
            f"| {result.wall_time_s:.2f} "
            f"| {result.train_loss:.4f} "
            f"| {result.tuned_eval_loss:.4f} "
            f"| {result.eval_loss_delta:+.4f} |"
        )
    lines.append("")
    lines.append("## Correctness / evaluation gate")
    lines.append("")
    for check in outcome.gate:
        mark = "PASS" if check.passed else "FAIL"
        lines.append(f"- [{mark}] **{check.name}** — {check.detail}")
    lines.append("")
    verdict = "PASSED" if outcome.gate_passed else "FAILED"
    lines.append(f"**Gate: {verdict}.**")
    if not outcome.gate_passed:
        lines.append("")
        lines.append(
            "> Gate failed: do not promote any performance number from this run into "
            "a claim until the failing checks are resolved and the run is repeated."
        )
    lines.append("")
    return "\n".join(lines)


def write_benchmark_artifacts(outcome: BenchmarkOutcome, output_dir: str | Path) -> dict[str, Path]:
    """Write machine- and human-readable benchmark artifacts.

    Produces ``environment.json``, ``benchmark.json``, ``benchmark.csv``, and
    ``benchmark_report.md`` and returns their resolved paths. Writing is separate from
    measuring so nothing is ever recorded unless a real measurement produced it.
    """

    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)

    environment_path = directory / "environment.json"
    _write_text_atomic(
        environment_path,
        json.dumps(outcome.environment.to_dict(), indent=2, sort_keys=True) + "\n",
    )

    benchmark_path = directory / "benchmark.json"
    _write_text_atomic(
        benchmark_path,
        json.dumps(outcome.to_dict(), indent=2, sort_keys=True) + "\n",
    )

    csv_path = directory / "benchmark.csv"
    directory.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(_CSV_COLUMNS)
        for result in outcome.results:
            writer.writerow(tuple(_csv_cell(value) for value in _row_values(result)))

    report_path = directory / "benchmark_report.md"
    _write_text_atomic(report_path, render_markdown(outcome))

    return {
        "environment": environment_path,
        "benchmark": benchmark_path,
        "csv": csv_path,
        "report": report_path,
    }
