from __future__ import annotations

from pathlib import Path

import pytest

from posttrain_lab.config import ConfigError, load_config
from tests.helpers import write_config, write_jsonl


def test_load_config_resolves_dataset_and_output_paths(tmp_path: Path) -> None:
    dataset = write_jsonl(
        tmp_path / "train.jsonl",
        [{"prompt": "2+2", "response": "4"}],
    )
    config_path = write_config(tmp_path / "experiment.toml", dataset)

    config = load_config(config_path)

    assert config.algorithm == "sft"
    assert config.dataset_path == dataset.resolve()
    assert config.output_dir == (tmp_path / "artifacts/demo-sft").resolve()
    assert config.backend == "mock"


@pytest.mark.parametrize("algorithm", ["sft", "dpo", "grpo"])
def test_load_config_accepts_supported_algorithms(
    tmp_path: Path,
    algorithm: str,
) -> None:
    dataset = write_jsonl(tmp_path / "train.jsonl", [{"prompt": "p"}])
    config = load_config(write_config(tmp_path / "experiment.toml", dataset, algorithm=algorithm))

    assert config.algorithm == algorithm


def test_load_config_rejects_unknown_algorithm(tmp_path: Path) -> None:
    dataset = write_jsonl(tmp_path / "train.jsonl", [{"prompt": "p"}])
    config_path = write_config(tmp_path / "experiment.toml", dataset, algorithm="magic")

    with pytest.raises(ConfigError, match="algorithm"):
        load_config(config_path)


def test_load_config_rejects_invalid_training_values(tmp_path: Path) -> None:
    dataset = write_jsonl(tmp_path / "train.jsonl", [{"prompt": "p"}])
    config_path = write_config(tmp_path / "experiment.toml", dataset)
    text = config_path.read_text(encoding="utf-8").replace("epochs = 2", "epochs = 0")
    config_path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="epochs"):
        load_config(config_path)
