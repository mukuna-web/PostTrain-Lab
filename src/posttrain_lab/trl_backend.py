from __future__ import annotations

import importlib.util
from collections.abc import Callable
from typing import Any

from posttrain_lab.config import ExperimentConfig
from posttrain_lab.evaluation import normalize_text
from posttrain_lab.mock_backend import BackendResult


class TrainingDependencyError(RuntimeError):
    """Raised when the optional Hugging Face training stack is unavailable."""


def trainer_kind(algorithm: str) -> str:
    trainers = {"sft": "SFTTrainer", "dpo": "DPOTrainer", "grpo": "GRPOTrainer"}
    try:
        return trainers[algorithm]
    except KeyError as error:
        raise ValueError(f"unsupported algorithm: {algorithm}") from error


def ensure_training_dependencies(config: ExperimentConfig) -> None:
    del config
    missing = [
        package
        for package in ("datasets", "transformers", "trl", "peft", "accelerate")
        if importlib.util.find_spec(package) is None
    ]
    if missing:
        names = ", ".join(missing)
        raise TrainingDependencyError(
            "TRL training dependencies are missing "
            f"({names}). Install the training extra: pip install -e '.[training]'"
        )


def _completion_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[-1], dict):
        return str(value[-1].get("content", ""))
    return str(value)


def _exact_reward(completions: list[Any], answer: list[str], **_: Any) -> list[float]:
    return [
        1.0 if normalize_text(_completion_text(completion)) == normalize_text(reference) else 0.0
        for completion, reference in zip(completions, answer, strict=True)
    ]


def run_training(
    config: ExperimentConfig,
    train_records: list[dict[str, Any]],
    evaluation_records: list[dict[str, Any]],
) -> BackendResult:
    ensure_training_dependencies(config)
    from datasets import Dataset
    from trl import (
        DPOConfig,
        DPOTrainer,
        GRPOConfig,
        GRPOTrainer,
        SFTConfig,
        SFTTrainer,
    )

    common: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "num_train_epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "seed": config.seed,
        "report_to": "none",
    }

    trainer: Any
    if config.algorithm == "sft":
        rows = [
            {"text": f"User: {row['prompt']}\nAssistant: {row['response']}"}
            for row in train_records
        ]
        trainer = SFTTrainer(
            model=config.model_name,
            args=SFTConfig(dataset_text_field="text", **common),
            train_dataset=Dataset.from_list(rows),
        )
    elif config.algorithm == "dpo":
        trainer = DPOTrainer(
            model=config.model_name,
            args=DPOConfig(**common),
            train_dataset=Dataset.from_list(train_records),
        )
    else:
        reward: Callable[..., list[float]] = _exact_reward
        trainer = GRPOTrainer(
            model=config.model_name,
            args=GRPOConfig(**common),
            reward_funcs=reward,
            train_dataset=Dataset.from_list(train_records),
        )

    result = trainer.train()
    trainer.save_model(str(config.output_dir))
    numeric_metrics = {
        key: value
        for key, value in result.metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    numeric_metrics["train_samples"] = len(train_records)
    numeric_metrics["evaluation_samples"] = len(evaluation_records)
    return BackendResult(metrics=numeric_metrics, predictions=[])
