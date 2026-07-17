# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make verify
```

Contributions should add or update tests before production code. The required local gates
are Ruff, strict mypy, pytest with at least 80% branch coverage, package build, and
`pip-audit`.

## Pull requests

Keep changes focused and explain:

1. The user-visible behavior being added or corrected.
2. The RED test that demonstrated the gap.
3. The GREEN command and coverage result.
4. Any dataset, model-license, compute, privacy, or safety implications.

Do not submit model weights, credentials, private data, large generated artifacts, or
benchmark claims that cannot be reproduced from committed configuration and metadata.

