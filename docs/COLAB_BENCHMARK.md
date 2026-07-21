# Colab post-training benchmark

A reproducible, GPU-backed micro-benchmark that produces *defensible* performance and
evaluation evidence for PostTrain Lab. It is deliberately small so a full run fits inside
a free Colab GPU session (target: under 30 minutes of accelerator time).

## What it measures

One hypothesis, isolated at a **constant effective batch size**:

> Does gradient checkpointing reduce peak VRAM (trading some throughput) while producing an
> *equivalent* model? Checkpointing is mathematically equivalent training, so the held-out
> loss must match across variants — that equivalence is itself a correctness check.

| Variant | per-device batch | grad accum | effective batch | gradient checkpointing |
|---|---:|---:|---:|---|
| `baseline` | 2 | 8 | 16 | off |
| `grad-checkpointing` | 2 | 8 | 16 | on |

Per variant the harness records: wall time, throughput (samples/s), peak allocated and
reserved VRAM, training loss, and held-out evaluation loss/perplexity **before and after**
training (so the base→tuned delta is explicit).

## Evidence captured (machine- and human-readable)

Written to `benchmark/` at runtime — never committed with prefilled numbers:

- `nvidia-smi.txt` — raw accelerator report (actual hardware).
- `environment.json` — Python, platform, and exact `torch/transformers/trl/peft/accelerate/datasets` versions plus GPU name, VRAM, and CUDA runtime.
- `benchmark.json` — full outcome: plan, dataset fingerprint, per-variant results, and gate.
- `benchmark.csv` — per-variant rows for spreadsheets (spreadsheet-formula-injection safe).
- `benchmark_report.md` — the human-readable summary and gate verdict.

## Preserved reviewed runs

- [`benchmarks/t4-2026-07-21-run1/`](../benchmarks/t4-2026-07-21-run1/) — first completed
  Tesla T4 comparison. The directory contains the original downloaded ZIP, extracted
  machine-readable artifacts, a checksum manifest, exact recomputed deltas, and the review
  limitations. It is validated **single-run evidence**; repeat the comparison before treating
  its timing percentages as a stable performance distribution.

## Model and dataset

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` — ungated, Apache-2.0, fits a T4. No token required.
- **Dataset:** `databricks/databricks-dolly-15k` (CC BY-SA 3.0), `closed_qa` subset, mapped to
  the harness `{prompt, response}` SFT schema. Deterministic, content-addressed subset via a
  seeded hash; SHA-256 fingerprinted. Falls back to the repo's synthetic `data/sft-demo.jsonl`
  (MIT) when offline, so the notebook always runs.

## Correctness / evaluation gate

A performance number is only promotable when **every** check passes:

- `hardware_recorded` — a CUDA device was actually observed.
- `results_present` — at least one variant produced a result.
- `no_holdout_leakage` — no evaluation prompt appears in training.
- `losses_finite` — all train/eval losses are finite (no NaN/Inf).
- `evaluation_nonempty` — each variant scored ≥1 held-out sample.
- `variant_equivalence` — tuned eval-loss spread across variants ≤ tolerance (default 0.05).

## How to run

1. Open `notebooks/posttrain_colab_benchmark.ipynb` in Colab from the repository root.
2. `Runtime > Change runtime type > GPU`.
3. Run all cells top to bottom. Do not paste any credential into the notebook.
4. Download the `benchmark/` artifacts and complete the model/dataset cards.
5. Both collaborators review the artifacts (`COLLABORATION_LEDGER.md`) before any claim.

## Reproducing locally without a GPU

The measurement math, gate, subset construction, and report writer are all pure Python and
covered by `tests/test_benchmark.py`, `tests/test_environment.py`, and
`tests/test_benchmark_report.py`. The real training call (`benchmark.trl_train_and_eval`) is
the only GPU-dependent function; tests exercise it with faked dependencies. Run `make verify`
for the full local gate.
