from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from posttrain_lab.config import ExperimentConfig
from posttrain_lab.dataset import reference_for
from posttrain_lab.evaluation import evaluate_pairs


@dataclass(frozen=True, slots=True)
class BackendResult:
    metrics: dict[str, int | float]
    predictions: list[dict[str, str]]


def _predict(prompt: str, reference: str, seed: int) -> str:
    score = int(hashlib.sha256(f"{seed}:{prompt}".encode()).hexdigest()[:8], 16)
    if score % 4:
        return reference
    tokens = reference.split()
    return " ".join(tokens[:-1]) if len(tokens) > 1 else "[mock-miss]"


def run_mock(
    config: ExperimentConfig,
    train_records: list[dict[str, Any]],
    evaluation_records: list[dict[str, Any]],
) -> BackendResult:
    predictions: list[str] = []
    references: list[str] = []
    rows: list[dict[str, str]] = []
    for record in evaluation_records:
        prompt = str(record["prompt"])
        reference = reference_for(record, config.algorithm)
        prediction = _predict(prompt, reference, config.seed)
        predictions.append(prediction)
        references.append(reference)
        rows.append({"prompt": prompt, "prediction": prediction, "reference": reference})

    metrics = evaluate_pairs(predictions, references)
    algorithm_factor = {"sft": 1.0, "dpo": 0.9, "grpo": 0.8}[config.algorithm]
    metrics["train_loss"] = round(
        algorithm_factor / (1 + config.epochs * math.sqrt(len(train_records))),
        6,
    )
    metrics["train_samples"] = len(train_records)
    return BackendResult(metrics=metrics, predictions=rows)
