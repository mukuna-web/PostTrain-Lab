# PostTrain Lab MVP — TDD Evidence

## Scope

The MVP supports four portfolio-grade journeys:

1. Validate SFT, DPO, and GRPO experiment configurations and JSONL schemas.
2. Run deterministic, idempotent experiments with dataset fingerprints and stored predictions.
3. Compare experiment metrics in a portable HTML report.
4. Switch from a dependency-free mock backend to Hugging Face TRL trainers for real training.

These journeys were derived for this build; there was no pre-existing source plan.

## RED

The first test run was intentionally executed before production modules existed:

```text
/opt/homebrew/Caskroom/miniconda/base/bin/python3 -m pytest -q
```

Result: collection failed with six `ModuleNotFoundError` errors for the missing `posttrain_lab` modules. This established a valid compile-time RED state.

## GREEN

After the minimal implementation, the first complete suite passed:

```text
26 passed in 11.65s
```

The suite was then extended for CLI end-to-end behavior and the optional TRL adapter.

## Final verification

```text
35 passed in 0.36s
Total branch coverage: 89.20%
Required coverage: 80.0%
Ruff: All checks passed
Ruff security rules: All checks passed
mypy --strict: Success; 10 source files checked
Secret-pattern scan: PASS
pip-audit: No known vulnerabilities found
Build: wheel and source distribution created successfully
Wheel smoke test: installed in a clean virtual environment and validated 12 SFT samples
```

## Demonstrated experiment output

- SFT demo: exact match `1.0`, token F1 `1.0`.
- DPO demo: exact match `0.6667`, token F1 `0.9926`.
- GRPO demo: exact match `1.0`, token F1 `1.0`.
- Comparison report: generated from all three runs.

## Known verification boundary

The mock backend is covered end to end and requires no GPU. Real TRL integration is covered with simulated trainer modules and actionable dependency errors, but an actual GPU training job was not executed in this environment.

## CSV hardening evidence — 2026-07-16

Journey: a trainer can open experiment comparison CSV files in spreadsheet software without
formula-leading model or run metadata being interpreted as a formula.

The focused RED run executed `tests/test_report.py` before the fix and produced four failures for
the `=`, `+`, `-`, and `@` cases. After the minimal fix, the same target passed `6` tests. Final
verification produced:

```text
40 passed in 0.42s
Total branch coverage: 89.81%
Ruff: All checks passed
mypy --strict: Success; 10 source files checked
pip-audit: No known vulnerabilities found
Build and synthetic SFT/DPO/GRPO demo: PASS
```

| Guarantee | Evidence | Type | Result |
|---|---|---|---|
| Formula-leading text cells are neutralized in comparison CSV exports | `tests/test_report.py::test_report_csv_neutralizes_formula_leading_text` | security/integration | PASS |

Checkpoint commits were intentionally deferred because these changes are being staged with the
larger repository publication update; the RED and GREEN command results above preserve the TDD
evidence.
