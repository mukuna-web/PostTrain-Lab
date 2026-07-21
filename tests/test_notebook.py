from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK = Path("notebooks/posttrain_colab_benchmark.ipynb")


def _cell_sources() -> list[str]:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell.get("source", [])) for cell in payload["cells"]]


def test_notebook_embeds_current_benchmark_modules() -> None:
    cells = _cell_sources()
    benchmark_cell = next(cell for cell in cells if cell.startswith("%%writefile posttrain_lab/benchmark.py"))
    report_cell = next(
        cell for cell in cells if cell.startswith("%%writefile posttrain_lab/benchmark_report.py")
    )

    assert benchmark_cell == "%%writefile posttrain_lab/benchmark.py\n" + Path(
        "src/posttrain_lab/benchmark.py"
    ).read_text(encoding="utf-8")
    assert report_cell == "%%writefile posttrain_lab/benchmark_report.py\n" + Path(
        "src/posttrain_lab/benchmark_report.py"
    ).read_text(encoding="utf-8")


def test_notebook_resolves_public_immutable_revisions_without_tokens() -> None:
    source = "\n".join(_cell_sources())

    assert "BenchmarkProvenance" in source
    assert "HfApi" in source
    assert "model_info(MODEL_NAME, token=False)" in source
    assert "dataset_info(DATASET_NAME, token=False)" in source
    assert "revision=DATASET_REVISION" in source
    assert "token=False" in source


def test_notebook_packages_complete_confirmation_evidence() -> None:
    source = "\n".join(_cell_sources())

    assert "posttrain_t4_benchmark_run2" in source
    assert "nvidia-smi.txt" in source
    assert "benchmark.json" in source
