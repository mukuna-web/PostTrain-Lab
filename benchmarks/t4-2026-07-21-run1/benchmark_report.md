# PostTrain Lab — Colab benchmark report

Performance is measured independently of model-quality claims. A leaner or faster variant is only promotable when the correctness gate below passes.

## Runtime environment (captured, not assumed)

- GPU: `Tesla T4`  (CUDA available: True)
- GPU memory: 14.56 GiB
- CUDA runtime: `12.8`  capability `7.5`
- Python: `3.12.13` (CPython)
- Platform: `Linux-6.6.122+-x86_64-with-glibc2.35`
- Packages: torch=2.11.0+cu128, transformers=5.13.1, trl=0.29.1, peft=0.19.1, accelerate=1.14.0, datasets=4.0.0

## Dataset

- Fingerprint: `24b7d339088e03dae02458b1b0141c9ccf79ce791d0e612b3ce6e746e4cee2e4`
- Samples: 320  (train 256 / eval 64)
- Held-out leakage (train∩eval prompts): 0
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Constant effective batch size: 16

## Variant measurements

| Variant | Grad ckpt | Peak alloc | Peak reserved | Throughput (samp/s) | Wall (s) | Train loss | Tuned eval loss | Δ eval loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | False | 8.93 GiB | 13.10 GiB | 2.141 | 119.56 | 2.3270 | 2.3252 | -0.0564 |
| grad-checkpointing | True | 7.04 GiB | 13.10 GiB | 1.583 | 161.68 | 2.3244 | 2.3227 | -0.0589 |

## Correctness / evaluation gate

- [PASS] **hardware_recorded** — gpu='Tesla T4' cuda=True
- [PASS] **results_present** — 2 variant result(s)
- [PASS] **no_holdout_leakage** — 0 shared prompt(s)
- [PASS] **losses_finite** — all train/eval losses finite
- [PASS] **evaluation_nonempty** — every variant evaluated at least one held-out sample
- [PASS] **variant_equivalence** — tuned eval-loss spread 0.0025 <= tol 0.0500

**Gate: PASSED.**
