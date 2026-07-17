from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from posttrain_lab.config import ConfigError, load_config
from posttrain_lab.dataset import (
    DatasetError,
    fingerprint_records,
    load_and_validate_dataset,
)
from posttrain_lab.report import build_report
from posttrain_lab.runner import run_experiment
from posttrain_lab.trl_backend import TrainingDependencyError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="posttrain-lab",
        description="Run and compare reproducible SFT, DPO, and GRPO experiments.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    validate = subcommands.add_parser("validate", help="validate a config and dataset")
    validate.add_argument("config", type=Path)

    run = subcommands.add_parser("run", help="execute an experiment")
    run.add_argument("config", type=Path)
    run.add_argument("--runs", type=Path, default=Path("runs"))

    compare = subcommands.add_parser("compare", help="build a comparison report")
    compare.add_argument("runs", type=Path)
    compare.add_argument("--output", type=Path, default=Path("comparison.html"))
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(arguments)
    try:
        if args.command == "validate":
            config = load_config(args.config)
            records = load_and_validate_dataset(config.dataset_path, config.algorithm)
            print(
                json.dumps(
                    {
                        "status": "valid",
                        "algorithm": config.algorithm,
                        "backend": config.backend,
                        "samples": len(records),
                        "fingerprint": fingerprint_records(records),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "run":
            result = run_experiment(args.config, run_root=args.runs)
            print(
                json.dumps(
                    {
                        "run_id": result.run_id,
                        "run_directory": str(result.run_directory),
                        "metrics": result.manifest["metrics"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        runs = build_report(args.runs, args.output)
        print(json.dumps({"report": str(args.output.resolve()), "runs": len(runs)}, indent=2))
        return 0
    except (ConfigError, DatasetError, TrainingDependencyError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
