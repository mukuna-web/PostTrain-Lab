# Tesla T4 benchmark — run 1 (2026-07-21)

First completed real-GPU run of the PostTrain Lab gradient-checkpointing benchmark.
**Gate: PASSED (all six checks).**

## Provenance (read first)

- The experiment ran on a Google Colab **Tesla T4** in a user-driven, user-authenticated
  session. Google/Colab login and GPU allocation were performed by the user.
- The original `posttrain_t4_benchmark_run1.zip` downloaded from Colab is preserved in this
  directory. The four extracted artifacts here are byte-identical to the files in that ZIP;
  their SHA-256 hashes were checked after safe extraction.
- `benchmark.json` is the authoritative machine-readable result. `SHA256SUMS.txt` covers the
  archive and every extracted artifact for integrity.

## Result summary

Runtime: Tesla T4, 14.56 GiB, CUDA 12.8, capability 7.5 · Python 3.12.13 ·
torch 2.11.0+cu128, transformers 5.13.1, trl 0.29.1, peft 0.19.1, accelerate 1.14.0,
datasets 4.0.0. Dataset: databricks/databricks-dolly-15k (CC BY-SA 3.0), fingerprint
`24b7d339088e03dae02458b1b0141c9ccf79ce791d0e612b3ce6e746e4cee2e4`, 320 samples
(256 train / 64 eval), held-out leakage 0. Constant effective batch size 16.

| Variant | Grad ckpt | Peak allocated | Peak reserved | Throughput | Wall time | Base→tuned eval loss |
|---|---|---:|---:|---:|---:|---:|
| baseline | off | 9,587,774,464 B (8.929 GiB) | 14,069,792,768 B (13.104 GiB) | 2.141 samp/s | 119.560 s | 2.38157 → 2.32517 (Δ −0.05640) |
| grad-checkpointing | on | 7,562,924,544 B (7.043 GiB) | 14,069,792,768 B (13.104 GiB) | 1.583 samp/s | 161.678 s | 2.38157 → 2.32271 (Δ −0.05886) |

## Exact recomputed deltas (checkpointing on vs off)

- **Peak allocated VRAM: −2,024,849,920 B = −1.886 GiB = −21.12%.** ← headline
- Peak reserved VRAM: **0** (both 14,069,792,768 B; the PyTorch caching allocator reserves
  in large blocks, so *allocated* is the meaningful figure).
- Throughput: 2.141 → 1.583 samp/s ≈ **−26.1%** (wall time 119.56 → 161.68 s, **+35.2%**).
- Quality guard: tuned held-out eval-loss spread **0.00246** (2.325172 vs 2.322715),
  far inside the 0.05 equivalence tolerance → **held-out loss preserved in this run**.

**Interpretation:** at a constant effective batch size, gradient checkpointing traded ~26%
throughput for a ~21% reduction in peak allocated VRAM while preserving the measured held-out
loss. The correctness gate passed; timing stability still requires confirmation trials.

## Artifact validation

- ZIP structure checked before extraction: four small regular files, no encryption,
  symlinks, absolute paths, nested paths, or traversal entries.
- Targeted scan found no configured credential, email, or patient-identifier patterns. This
  is a limited safety check, not a formal privacy certification.
- `environment.json` exactly matches the environment embedded in `benchmark.json`.
- CSV values match the JSON at the CSV's rounding precision; throughput, loss deltas, counts,
  and comparison percentages were independently recomputed.
- All six recorded gate checks passed, including zero exact prompt overlap between training
  and evaluation splits.

## Limitations (do not overclaim)

1. **Single run.** Every timing figure (the ~26% throughput and ~35% wall-time numbers) is
   one measurement, not a distribution. Repeat the comparison (ideally ≥3× per variant)
   before treating the percentages as stable. VRAM and loss numbers are far more stable
   run-to-run than timing.
2. **Peak reserved is uninformative here** (identical). Any claim must say *allocated*.
3. **Partial raw hardware capture.** `nvidia-smi.txt` was not included in the downloaded ZIP.
   GPU name, memory, CUDA runtime, capability, and package versions are still captured in
   both JSON artifacts.
4. **Small model/subset** (Qwen2.5-0.5B, 256 train examples, 1 epoch). Results are a
   methodology demonstration on a defensible micro-benchmark, not a large-scale claim.
5. **Provenance fields.** The raw JSON records the model name and deterministic dataset
   fingerprint, but not immutable model/dataset revisions or the dataset source/license.
   Add those machine-readable fields and explicit CUDA synchronization before confirmation.

## Résumé boundary

Codex reviewed the downloaded artifacts and the evidence supports a carefully qualified
PostTrain Lab bullet. Do not present the timing percentages as stable until the comparison is
repeated; no résumé edit was made during this artifact-intake step.
