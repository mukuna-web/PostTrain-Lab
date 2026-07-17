from __future__ import annotations

import json
from pathlib import Path

from posttrain_lab.runner import run_experiment
from tests.helpers import write_config, write_jsonl


def test_mock_run_writes_reproducible_versioned_artifacts(tmp_path: Path) -> None:
    rows = [{"prompt": f"Question {index}", "response": f"Answer {index}"} for index in range(8)]
    dataset = write_jsonl(tmp_path / "train.jsonl", rows)
    config_path = write_config(tmp_path / "experiment.toml", dataset)
    run_root = tmp_path / "runs"

    first = run_experiment(config_path, run_root=run_root)
    second = run_experiment(config_path, run_root=run_root)

    assert first.run_id == second.run_id
    assert first.run_directory == second.run_directory
    assert (first.run_directory / "run.json").is_file()
    assert (first.run_directory / "predictions.jsonl").is_file()

    manifest = json.loads((first.run_directory / "run.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "posttrain-lab.run.v1"
    assert manifest["status"] == "completed"
    assert manifest["algorithm"] == "sft"
    assert manifest["dataset"]["sample_count"] == 8
    assert manifest["dataset"]["train_count"] == 6
    assert manifest["dataset"]["evaluation_count"] == 2
    assert 0 <= manifest["metrics"]["exact_match"] <= 1
