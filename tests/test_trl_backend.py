from __future__ import annotations

import sys
from importlib import util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from posttrain_lab.config import load_config
from posttrain_lab.trl_backend import (
    TrainingDependencyError,
    _completion_text,
    _exact_reward,
    run_training,
    trainer_kind,
)
from tests.helpers import write_config, write_jsonl


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [("sft", "SFTTrainer"), ("dpo", "DPOTrainer"), ("grpo", "GRPOTrainer")],
)
def test_trainer_kind_maps_supported_algorithms(algorithm: str, expected: str) -> None:
    assert trainer_kind(algorithm) == expected


def test_trl_backend_reports_actionable_missing_dependency(tmp_path: Path) -> None:
    dataset = write_jsonl(tmp_path / "train.jsonl", [{"prompt": "p", "response": "r"}])
    config = load_config(write_config(tmp_path / "experiment.toml", dataset, backend="trl"))

    from posttrain_lab import trl_backend

    with pytest.raises(TrainingDependencyError, match="training"):
        trl_backend.ensure_training_dependencies(config)


def test_trainer_kind_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        trainer_kind("unknown")


def test_reward_normalizes_plain_and_chat_completions() -> None:
    assert _completion_text("Answer") == "Answer"
    assert _completion_text([{"role": "assistant", "content": "Answer"}]) == "Answer"
    assert _completion_text(42) == "42"
    assert _exact_reward(["Answer!", "wrong"], ["answer", "right"]) == [1.0, 0.0]


@pytest.mark.parametrize(
    ("algorithm", "row"),
    [
        ("sft", {"prompt": "p", "response": "r"}),
        ("dpo", {"prompt": "p", "chosen": "yes", "rejected": "no"}),
        ("grpo", {"prompt": "p", "answer": "a"}),
    ],
)
def test_run_training_builds_each_trainer_without_real_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    row: dict[str, str],
) -> None:
    class FakeDataset:
        @classmethod
        def from_list(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return rows

    class FakeConfig:
        def __init__(self, **values: Any) -> None:
            self.values = values

    class FakeTrainer:
        def __init__(self, **values: Any) -> None:
            self.values = values

        def train(self) -> SimpleNamespace:
            return SimpleNamespace(metrics={"train_loss": 0.25, "status": "ignored"})

        def save_model(self, path: str) -> None:
            assert path

    datasets_module = ModuleType("datasets")
    datasets_module.Dataset = FakeDataset  # type: ignore[attr-defined]
    trl_module = ModuleType("trl")
    for name in ("SFTConfig", "DPOConfig", "GRPOConfig"):
        setattr(trl_module, name, FakeConfig)
    for name in ("SFTTrainer", "DPOTrainer", "GRPOTrainer"):
        setattr(trl_module, name, FakeTrainer)

    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.setitem(sys.modules, "trl", trl_module)
    monkeypatch.setattr(util, "find_spec", lambda _: object())

    dataset = write_jsonl(tmp_path / "train.jsonl", [row])
    config = load_config(
        write_config(tmp_path / "experiment.toml", dataset, algorithm=algorithm, backend="trl")
    )

    result = run_training(config, [row], [row])

    assert result.metrics == {
        "train_loss": 0.25,
        "train_samples": 1,
        "evaluation_samples": 1,
    }
    assert result.predictions == []
