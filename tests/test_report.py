from __future__ import annotations

import json
from pathlib import Path

import pytest

from posttrain_lab.report import build_report


def _write_run(path: Path, name: str, exact_match: float) -> None:
    path.mkdir(parents=True)
    payload = {
        "schema_version": "posttrain-lab.run.v1",
        "run_id": name,
        "experiment_name": name,
        "algorithm": "sft",
        "model": "tiny-model",
        "backend": "mock",
        "dataset": {"fingerprint": "abc", "sample_count": 4},
        "metrics": {"exact_match": exact_match, "token_f1": exact_match, "train_loss": 0.5},
        "status": "completed",
    }
    (path / "run.json").write_text(json.dumps(payload), encoding="utf-8")


def test_report_ranks_runs_and_writes_html_and_summary(tmp_path: Path) -> None:
    _write_run(tmp_path / "runs/slow", "slow", 0.25)
    _write_run(tmp_path / "runs/best", "best", 0.75)
    report_path = tmp_path / "report.html"

    summary = build_report(tmp_path / "runs", report_path)

    assert [row["run_id"] for row in summary] == ["best", "slow"]
    assert report_path.is_file()
    assert report_path.with_suffix(".json").is_file()
    html = report_path.read_text(encoding="utf-8")
    assert "PostTrain Lab" in html
    assert html.index("best") < html.index("slow")


def test_report_rejects_directory_without_completed_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no completed"):
        build_report(tmp_path, tmp_path / "report.html")
