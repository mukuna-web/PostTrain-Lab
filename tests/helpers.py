from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def write_config(
    path: Path,
    dataset_path: Path,
    *,
    algorithm: str = "sft",
    backend: str = "mock",
) -> Path:
    relative_dataset = dataset_path.relative_to(path.parent)
    path.write_text(
        f"""
[experiment]
name = "demo-{algorithm}"
algorithm = "{algorithm}"
seed = 17

[model]
name = "Qwen/Qwen2.5-0.5B-Instruct"

[dataset]
path = "{relative_dataset.as_posix()}"
train_ratio = 0.75

[training]
epochs = 2
learning_rate = 0.00002
batch_size = 1
gradient_accumulation_steps = 4
output_dir = "artifacts/demo-{algorithm}"

[backend]
name = "{backend}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return path
