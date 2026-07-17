# Counterfactual and fairness checks

The current evaluator is deterministic and aggregate metrics are invariant to example ordering; tests enforce that property along with case/punctuation normalization. This is not sufficient for fairness.

For a real task, predefine relevant slices, create paired prompts that vary protected or proxy attributes while preserving task content, compare outputs and error metrics, report sample sizes/uncertainty, and require human review of unexplained gaps. Never infer fairness from aggregate exact match or token F1. Use consented, appropriately governed evaluation data.
