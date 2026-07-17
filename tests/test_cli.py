from __future__ import annotations

import json
from pathlib import Path

from posttrain_lab.cli import main
from tests.helpers import write_config, write_jsonl


def test_main_validate_run_and_compare(tmp_path: Path, capsys: object) -> None:
    del capsys
    dataset = write_jsonl(
        tmp_path / "train.jsonl",
        [{"prompt": f"Question {index}", "response": f"Answer {index}"} for index in range(4)],
    )
    config = write_config(tmp_path / "experiment.toml", dataset)
    runs = tmp_path / "runs"
    report = tmp_path / "report.html"

    assert main(["validate", str(config)]) == 0
    assert main(["run", str(config), "--runs", str(runs)]) == 0
    assert main(["compare", str(runs), "--output", str(report)]) == 0
    assert report.is_file()


def test_main_prints_machine_readable_run_result(
    tmp_path: Path,
    capsys: object,
) -> None:
    dataset = write_jsonl(
        tmp_path / "train.jsonl",
        [{"prompt": "Question", "response": "Answer"}],
    )
    config = write_config(tmp_path / "experiment.toml", dataset)

    assert main(["run", str(config), "--runs", str(tmp_path / "runs")]) == 0

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["run_id"].startswith("demo-sft-")


def test_main_returns_two_and_explains_validation_error(
    tmp_path: Path,
    capsys: object,
) -> None:
    missing = tmp_path / "missing.toml"

    assert main(["validate", str(missing)]) == 2

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "error:" in captured.err
