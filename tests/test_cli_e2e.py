from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.helpers import write_config, write_jsonl


def _run_cli(project_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project_root / "src")
    return subprocess.run(
        [sys.executable, "-m", "posttrain_lab", *args],
        cwd=project_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )


def test_cli_validate_run_and_compare_workflow(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    rows = [{"prompt": f"Question {index}", "response": f"Answer {index}"} for index in range(8)]
    dataset = write_jsonl(tmp_path / "train.jsonl", rows)
    config = write_config(tmp_path / "experiment.toml", dataset)
    runs = tmp_path / "runs"
    report = tmp_path / "comparison.html"

    validated = _run_cli(project_root, "validate", str(config))
    executed = _run_cli(project_root, "run", str(config), "--runs", str(runs))
    compared = _run_cli(project_root, "compare", str(runs), "--output", str(report))

    assert validated.returncode == 0, validated.stderr
    assert "valid" in validated.stdout.lower()
    assert executed.returncode == 0, executed.stderr
    run_payload = json.loads(executed.stdout)
    assert Path(run_payload["run_directory"]).is_dir()
    assert compared.returncode == 0, compared.stderr
    assert report.is_file()


def test_cli_returns_nonzero_for_invalid_config(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    invalid = tmp_path / "invalid.toml"
    invalid.write_text("[experiment]\nalgorithm = 'unknown'\n", encoding="utf-8")

    result = _run_cli(project_root, "validate", str(invalid))

    assert result.returncode == 2
    assert "error" in result.stderr.lower()
