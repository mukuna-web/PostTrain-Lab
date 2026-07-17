from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMAS: dict[str, tuple[str, ...]] = {
    "sft": ("prompt", "response"),
    "dpo": ("prompt", "chosen", "rejected"),
    "grpo": ("prompt", "answer"),
}


class DatasetError(ValueError):
    """Raised when JSONL data does not match its training algorithm."""


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    train: list[dict[str, Any]]
    evaluation: list[dict[str, Any]]


def _canonical(record: Mapping[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def load_and_validate_dataset(path: str | Path, algorithm: str) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    required_fields = SCHEMAS.get(algorithm)
    if required_fields is None:
        raise DatasetError(f"unsupported algorithm: {algorithm}")

    records: list[dict[str, Any]] = []
    try:
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise DatasetError(f"could not read dataset: {dataset_path}") from error

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"line {line_number} is not valid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise DatasetError(f"line {line_number} must contain a JSON object")

        for field in required_fields:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise DatasetError(f"line {line_number} field '{field}' must be a non-empty string")
        if algorithm == "dpo" and record["chosen"].strip() == record["rejected"].strip():
            raise DatasetError(
                f"line {line_number} chosen and rejected responses must be different"
            )
        records.append(record)

    if not records:
        raise DatasetError("dataset must contain at least one valid record")
    return records


def fingerprint_records(records: Iterable[Mapping[str, Any]]) -> str:
    canonical_records = sorted(_canonical(record) for record in records)
    digest = hashlib.sha256()
    for record in canonical_records:
        digest.update(record.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def split_records(
    records: list[dict[str, Any]],
    *,
    train_ratio: float,
    seed: int,
) -> DatasetSplit:
    if not records:
        raise DatasetError("cannot split an empty dataset")
    if not 0 < train_ratio < 1:
        raise DatasetError("train_ratio must be between 0 and 1")

    ranked = sorted(
        records,
        key=lambda record: hashlib.sha256(f"{seed}:{_canonical(record)}".encode()).hexdigest(),
    )
    if len(ranked) == 1:
        return DatasetSplit(train=list(ranked), evaluation=list(ranked))

    split_at = round(len(ranked) * train_ratio)
    split_at = max(1, min(len(ranked) - 1, split_at))
    return DatasetSplit(train=ranked[:split_at], evaluation=ranked[split_at:])


def reference_for(record: Mapping[str, Any], algorithm: str) -> str:
    field = {"sft": "response", "dpo": "chosen", "grpo": "answer"}.get(algorithm)
    if field is None:
        raise DatasetError(f"unsupported algorithm: {algorithm}")
    value = record.get(field)
    if not isinstance(value, str):
        raise DatasetError(f"record does not contain a valid '{field}' reference")
    return value
