from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUPPORTED_ALGORITHMS = frozenset({"sft", "dpo", "grpo"})
SUPPORTED_BACKENDS = frozenset({"mock", "trl"})


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    algorithm: str
    seed: int
    model_name: str
    dataset_path: Path
    train_ratio: float
    epochs: int
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    output_dir: Path
    backend: str
    source_path: Path

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("dataset_path", "output_dir", "source_path"):
            payload[key] = str(payload[key])
        return payload


def _section(document: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = document.get(name)
    if not isinstance(section, Mapping):
        raise ConfigError(f"missing or invalid [{name}] section")
    return section


def _string(section: Mapping[str, Any], key: str, label: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _integer(section: Mapping[str, Any], key: str, label: str, default: int) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer")
    return int(value)


def _number(section: Mapping[str, Any], key: str, label: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be numeric")
    return float(value)


def load_config(path: str | Path) -> ExperimentConfig:
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise ConfigError(f"configuration file does not exist: {source_path}")

    try:
        with source_path.open("rb") as handle:
            document = tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML: {error}") from error

    experiment = _section(document, "experiment")
    model = _section(document, "model")
    dataset = _section(document, "dataset")
    training = _section(document, "training")
    backend_section = _section(document, "backend")

    name = _string(experiment, "name", "experiment.name")
    algorithm = _string(experiment, "algorithm", "experiment.algorithm").lower()
    if algorithm not in SUPPORTED_ALGORITHMS:
        supported = ", ".join(sorted(SUPPORTED_ALGORITHMS))
        raise ConfigError(f"experiment.algorithm must be one of: {supported}")

    backend = _string(backend_section, "name", "backend.name").lower()
    if backend not in SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise ConfigError(f"backend.name must be one of: {supported}")

    seed = _integer(experiment, "seed", "experiment.seed", 42)
    model_name = _string(model, "name", "model.name")
    dataset_value = _string(dataset, "path", "dataset.path")
    dataset_path = (source_path.parent / dataset_value).resolve()
    if not dataset_path.is_file():
        raise ConfigError(f"dataset.path does not exist: {dataset_path}")

    train_ratio = _number(dataset, "train_ratio", "dataset.train_ratio", 0.8)
    if not 0 < train_ratio < 1:
        raise ConfigError("dataset.train_ratio must be between 0 and 1")

    epochs = _integer(training, "epochs", "training.epochs", 1)
    batch_size = _integer(training, "batch_size", "training.batch_size", 1)
    gradient_steps = _integer(
        training,
        "gradient_accumulation_steps",
        "training.gradient_accumulation_steps",
        1,
    )
    learning_rate = _number(
        training,
        "learning_rate",
        "training.learning_rate",
        2e-5,
    )
    if epochs <= 0:
        raise ConfigError("training.epochs must be greater than zero")
    if batch_size <= 0:
        raise ConfigError("training.batch_size must be greater than zero")
    if gradient_steps <= 0:
        raise ConfigError("training.gradient_accumulation_steps must be greater than zero")
    if learning_rate <= 0:
        raise ConfigError("training.learning_rate must be greater than zero")

    output_value = _string(training, "output_dir", "training.output_dir")
    output_dir = (source_path.parent / output_value).resolve()

    return ExperimentConfig(
        name=name,
        algorithm=algorithm,
        seed=seed,
        model_name=model_name,
        dataset_path=dataset_path,
        train_ratio=train_ratio,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_steps,
        output_dir=output_dir,
        backend=backend,
        source_path=source_path,
    )
