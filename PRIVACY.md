# Privacy and local analysis

Configuration validation, dataset validation, mock training, evaluation, and report generation run locally. The TRL backend disables external reporting by default. Run artifacts can contain prompts, predictions, references, model paths, and dataset fingerprints; treat them as potentially sensitive even when CSV contains only aggregate run metadata and metrics.

Use synthetic data for public demos. Verify dataset permission, minimize personal data, restrict run-directory access, define retention/deletion, and delete predictions plus JSON/CSV/HTML/PDF together. Enabling a model hub, tracker, remote dataset, or hosted GPU introduces a new data boundary that must be documented and secured before use.
