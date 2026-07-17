from __future__ import annotations

from pathlib import Path

import pytest

from posttrain_lab.dataset import (
    DatasetError,
    fingerprint_records,
    load_and_validate_dataset,
    split_records,
)
from tests.helpers import write_jsonl


@pytest.mark.parametrize(
    ("algorithm", "row"),
    [
        ("sft", {"prompt": "Question", "response": "Answer"}),
        ("dpo", {"prompt": "Question", "chosen": "Good", "rejected": "Bad"}),
        ("grpo", {"prompt": "Question", "answer": "Answer"}),
    ],
)
def test_load_and_validate_dataset_accepts_algorithm_schema(
    tmp_path: Path,
    algorithm: str,
    row: dict[str, str],
) -> None:
    dataset_path = write_jsonl(tmp_path / "data.jsonl", [row])

    records = load_and_validate_dataset(dataset_path, algorithm)

    assert records == [row]


def test_dataset_rejects_missing_required_field(tmp_path: Path) -> None:
    dataset_path = write_jsonl(tmp_path / "data.jsonl", [{"prompt": "Question"}])

    with pytest.raises(DatasetError, match="response"):
        load_and_validate_dataset(dataset_path, "sft")


def test_dpo_rejects_identical_preferences(tmp_path: Path) -> None:
    row = {"prompt": "Question", "chosen": "same", "rejected": "same"}
    dataset_path = write_jsonl(tmp_path / "data.jsonl", [row])

    with pytest.raises(DatasetError, match="different"):
        load_and_validate_dataset(dataset_path, "dpo")


def test_dataset_fingerprint_is_order_independent() -> None:
    first = [{"prompt": "b", "response": "2"}, {"prompt": "a", "response": "1"}]
    second = list(reversed(first))

    assert fingerprint_records(first) == fingerprint_records(second)


def test_split_is_deterministic_and_preserves_all_records() -> None:
    records = [{"prompt": str(index), "response": str(index)} for index in range(8)]

    first = split_records(records, train_ratio=0.75, seed=42)
    second = split_records(records, train_ratio=0.75, seed=42)

    assert first == second
    assert len(first.train) == 6
    assert len(first.evaluation) == 2
    assert sorted(first.train + first.evaluation, key=lambda row: row["prompt"]) == records
