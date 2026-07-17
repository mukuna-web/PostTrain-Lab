from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from posttrain_lab.config import ExperimentConfig, load_config
from posttrain_lab.dataset import (
    fingerprint_records,
    load_and_validate_dataset,
    split_records,
)
from posttrain_lab.mock_backend import BackendResult, run_mock
from posttrain_lab.trl_backend import run_training

RUN_SCHEMA = "posttrain-lab.run.v1"


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    run_directory: Path
    manifest: dict[str, Any]


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return normalized or "experiment"


def _identity(config: ExperimentConfig, fingerprint: str) -> str:
    payload = {
        "name": config.name,
        "algorithm": config.algorithm,
        "seed": config.seed,
        "model": config.model_name,
        "dataset_fingerprint": fingerprint,
        "train_ratio": config.train_ratio,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "backend": config.backend,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _existing_result(run_directory: Path) -> RunResult | None:
    manifest_path = run_directory / "run.json"
    if not manifest_path.is_file():
        return None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != RUN_SCHEMA or payload.get("status") != "completed":
        return None
    return RunResult(
        run_id=str(payload["run_id"]),
        run_directory=run_directory,
        manifest=payload,
    )


def _execute_backend(
    config: ExperimentConfig,
    train_records: list[dict[str, Any]],
    evaluation_records: list[dict[str, Any]],
) -> BackendResult:
    if config.backend == "mock":
        return run_mock(config, train_records, evaluation_records)
    return run_training(config, train_records, evaluation_records)


def run_experiment(
    config_path: str | Path,
    *,
    run_root: str | Path,
) -> RunResult:
    config = load_config(config_path)
    records = load_and_validate_dataset(config.dataset_path, config.algorithm)
    fingerprint = fingerprint_records(records)
    split = split_records(records, train_ratio=config.train_ratio, seed=config.seed)
    run_id = f"{_slug(config.name)}-{_identity(config, fingerprint)}"
    run_directory = Path(run_root).expanduser().resolve() / run_id

    existing = _existing_result(run_directory)
    if existing is not None:
        return existing

    backend_result = _execute_backend(config, split.train, split.evaluation)
    manifest: dict[str, Any] = {
        "schema_version": RUN_SCHEMA,
        "run_id": run_id,
        "experiment_name": config.name,
        "algorithm": config.algorithm,
        "model": config.model_name,
        "backend": config.backend,
        "status": "completed",
        "created_at": datetime.now(UTC).isoformat(),
        "config": config.to_dict(),
        "dataset": {
            "fingerprint": fingerprint,
            "sample_count": len(records),
            "train_count": len(split.train),
            "evaluation_count": len(split.evaluation),
        },
        "metrics": backend_result.metrics,
    }
    _write_json_atomic(run_directory / "run.json", manifest)
    _write_jsonl_atomic(run_directory / "predictions.jsonl", backend_result.predictions)
    return RunResult(run_id=run_id, run_directory=run_directory, manifest=manifest)
