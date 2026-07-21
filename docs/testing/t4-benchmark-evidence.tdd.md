# T4 benchmark evidence - TDD record

## Source and user journey

No external plan file was used. The implementation follows this user journey:

> As a reviewer, I want PostTrain Lab's GPU timing and data/model identity to be recorded
> reproducibly, so that a benchmark claim can be audited and repeated without credentials.

## RED evidence

### Synchronized timing and provenance

Command:

```bash
.venv/bin/pytest -q tests/test_benchmark.py tests/test_benchmark_report.py
```

Observed result: collection failed because `BenchmarkProvenance` did not exist. This was the
intended compile-time RED signal for the missing provenance schema and timing behavior.

Checkpoint: `a946ee4 test: require synchronized benchmark provenance`

### Self-contained confirmation notebook

Command:

```bash
.venv/bin/pytest -q tests/test_notebook.py
```

Observed result: three intended failures. The notebook embedded stale modules, did not resolve
immutable public revisions with `token=False`, and did not package a complete run-2 ZIP.

Checkpoint: `a642615 test: require reproducible confirmation notebook`

## GREEN evidence

The implementation now:

- validates 40-64 character immutable hexadecimal model and dataset revisions;
- serializes model/dataset provenance into the benchmark plan and report;
- pins the model revision through TRL model initialization;
- calls `torch.cuda.synchronize()` immediately before and after the timed training region;
- records whether each timing measurement was synchronized and gates promotion on it;
- keeps the notebook's embedded modules byte-equal to the tested package modules;
- resolves public Hugging Face repository SHAs with `token=False`;
- fails closed instead of substituting a different dataset;
- validates and downloads a complete five-file confirmation evidence bundle.

Targeted GREEN commands:

```bash
.venv/bin/pytest -q tests/test_benchmark.py tests/test_benchmark_report.py
# 42 passed

.venv/bin/pytest -q tests/test_notebook.py
# 3 passed
```

## Test specification

| # | Guarantee | Evidence | Type | Result |
|---|---|---|---|---|
| 1 | Mutable or missing model/dataset revisions are rejected | `test_provenance_rejects_mutable_or_empty_fields` | Unit | PASS |
| 2 | Provenance is serialized and included in the promotion gate | `test_run_benchmark_end_to_end_passes_gate` | Integration | PASS |
| 3 | Missing provenance fails promotion | `test_run_benchmark_fails_promotion_gate_without_provenance` | Integration | PASS |
| 4 | CUDA timing synchronizes exactly before and after training | `test_trl_train_and_eval_records_gpu_metrics` | Unit with faked GPU stack | PASS |
| 5 | CPU execution does not claim synchronized CUDA timing | `test_trl_train_and_eval_without_cuda_reports_no_vram` | Unit with faked stack | PASS |
| 6 | Notebook modules stay byte-equal to tested source | `test_notebook_embeds_current_benchmark_modules` | Integration | PASS |
| 7 | Notebook resolves public immutable revisions without tokens | `test_notebook_resolves_public_immutable_revisions_without_tokens` | Integration | PASS |
| 8 | Notebook packages all confirmation evidence | `test_notebook_packages_complete_confirmation_evidence` | Integration | PASS |

## Coverage and known gap

Full local verification:

```bash
.venv/bin/ruff check .
.venv/bin/mypy src/posttrain_lab
.venv/bin/pytest -q --cov=posttrain_lab --cov-branch
```

Result at implementation GREEN: **90 passed**, **94.15% total coverage**, above the enforced
80% floor. The remaining intentional gap is the real confirmation execution: local tests fake
the GPU stack, so the updated notebook still must run once in a user-controlled Colab T4
session before run-2 measurements exist.
