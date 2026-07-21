# Colab post-training benchmark

A reproducible, GPU-backed micro-benchmark that produces *defensible* performance and
evaluation evidence for PostTrain Lab. It is deliberately small so a full run fits inside
a free Colab GPU session (target: under 30 minutes of accelerator time).

## What it measures

One hypothesis, isolated at a **constant effective batch size**:

> Does gradient checkpointing reduce peak allocated VRAM (trading some throughput) while
> preserving held-out loss? The loss comparison is a correctness guard, not a claim of broad
> model equivalence.

| Variant | per-device batch | grad accum | effective batch | gradient checkpointing |
|---|---:|---:|---:|---|
| `baseline` | 2 | 8 | 16 | off |
| `grad-checkpointing` | 2 | 8 | 16 | on |

Per variant the harness records: CUDA-synchronized wall time, throughput (samples/s), peak
allocated and reserved VRAM, training loss, and held-out evaluation loss/perplexity **before
and after** training (so the base→tuned delta is explicit).

## Evidence captured (machine- and human-readable)

Written to `benchmark/` at runtime — never committed with prefilled numbers:

- `nvidia-smi.txt` — raw accelerator report (actual hardware).
- `environment.json` — Python, platform, and exact `torch/transformers/trl/peft/accelerate/datasets` versions plus GPU name, VRAM, and CUDA runtime.
- `benchmark.json` — full outcome: immutable model/dataset revisions, plan, dataset
  fingerprint, per-variant results, timing method, and gate.
- `benchmark.csv` — per-variant rows for spreadsheets (spreadsheet-formula-injection safe).
- `benchmark_report.md` — the human-readable summary and gate verdict.

## Preserved reviewed runs

- [`benchmarks/t4-2026-07-21-run1/`](../benchmarks/t4-2026-07-21-run1/) — first completed
  Tesla T4 comparison. The directory contains the original downloaded ZIP, extracted
  machine-readable artifacts, a checksum manifest, exact recomputed deltas, and the review
  limitations. It is validated **single-run evidence**; repeat the comparison before treating
  its timing percentages as a stable performance distribution.

## Model and dataset

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` — ungated, Apache-2.0, fits a T4. The notebook
  resolves and pins its immutable public Hub SHA with `token=False`.
- **Dataset:** `databricks/databricks-dolly-15k` (CC BY-SA 3.0), `closed_qa` subset, mapped to
  the harness `{prompt, response}` SFT schema. Deterministic, content-addressed subset via a
  seeded hash; SHA-256 fingerprinted. The notebook resolves and pins the dataset Hub SHA and
  fails closed instead of silently substituting a different corpus.

## Correctness / evaluation gate

A performance number is only promotable when **every** check passes:

- `hardware_recorded` — a CUDA device was actually observed.
- `provenance_recorded` — immutable model and dataset revisions are in the plan.
- `results_present` — at least one variant produced a result.
- `no_holdout_leakage` — no evaluation prompt appears in training.
- `losses_finite` — all train/eval losses are finite (no NaN/Inf).
- `evaluation_nonempty` — each variant scored ≥1 held-out sample.
- `timing_synchronized` — every variant synchronized CUDA at both timing boundaries.
- `variant_equivalence` — tuned eval-loss spread across variants ≤ tolerance (default 0.05).

## How to run

1. Open `notebooks/posttrain_colab_benchmark.ipynb` in Colab from the repository root.
2. `Runtime > Change runtime type > GPU`.
3. Run all cells top to bottom. Do not paste any credential into the notebook.
4. The last code cell validates all five expected artifacts, prints the authoritative JSON,
   creates `posttrain_t4_benchmark_run2.zip`, and starts the browser download.
5. Preserve and review the ZIP before the runtime recycles. Compare the confirmation run
   against run 1 before treating timing percentages as stable.

## Reproducing locally without a GPU

The measurement math, gate, subset construction, and report writer are all pure Python and
covered by `tests/test_benchmark.py`, `tests/test_environment.py`,
`tests/test_benchmark_report.py`, and `tests/test_notebook.py`. The real training call
(`benchmark.trl_train_and_eval`) is the only GPU-dependent function; tests exercise its CUDA
synchronization and measurement behavior with faked dependencies. Run `make verify` for the
full local gate.
