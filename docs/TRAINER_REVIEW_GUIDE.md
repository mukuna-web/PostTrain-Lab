# Trainer and reviewer guide

1. Validate dataset schema, provenance, consent/license, splits, and fingerprint.
2. Confirm algorithm, base model, seed, hyperparameters, backend, and environment.
3. Treat mock metrics only as pipeline evidence.
4. Inspect sample count and task suitability before exact-match/F1 ranking.
5. Review errors and subgroup/counterfactual slices outside the aggregate dashboard.
6. Complete the dataset and model cards, then record a named approve/reject/change decision before publication.

Stop promotion when there are no completed runs, sample counts are inadequate, data permission is unclear, metrics are task-inappropriate, counterfactual gaps are unexplained, or independent review is missing.
