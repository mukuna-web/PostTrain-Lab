.PHONY: build coverage demo lint security test typecheck verify

test:
	python -m pytest -q

coverage:
	python -m pytest --cov=posttrain_lab --cov-branch --cov-report=term-missing

lint:
	ruff check .

typecheck:
	mypy src/posttrain_lab

build:
	python -m build

security:
	pip-audit

demo:
	posttrain-lab validate configs/sft-demo.toml
	posttrain-lab run configs/sft-demo.toml --runs runs
	posttrain-lab run configs/dpo-demo.toml --runs runs
	posttrain-lab run configs/grpo-demo.toml --runs runs
	posttrain-lab compare runs --output comparison.html

verify: lint typecheck coverage build security demo

