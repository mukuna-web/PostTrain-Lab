from __future__ import annotations

import pytest

from posttrain_lab.evaluation import evaluate_pairs, normalize_text, token_f1


def test_normalize_text_ignores_case_punctuation_and_extra_space() -> None:
    assert normalize_text("  Hello, WORLD! ") == "hello world"


def test_token_f1_handles_partial_overlap() -> None:
    assert token_f1("red blue", "red green") == pytest.approx(0.5)


def test_token_f1_handles_empty_values() -> None:
    assert token_f1("", "") == 1.0
    assert token_f1("answer", "") == 0.0


def test_evaluate_pairs_returns_aggregate_metrics() -> None:
    metrics = evaluate_pairs(
        predictions=["Four", "Paris city"],
        references=["four", "Paris"],
    )

    assert metrics["sample_count"] == 2
    assert metrics["exact_match"] == pytest.approx(0.5)
    assert metrics["token_f1"] == pytest.approx(5 / 6)


def test_evaluate_pairs_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        evaluate_pairs(["one"], [])


def test_aggregate_metrics_are_invariant_to_example_order() -> None:
    predictions = ["Four", "Paris city", "blue"]
    references = ["four", "Paris", "red"]

    forward = evaluate_pairs(predictions, references)
    reversed_order = evaluate_pairs(list(reversed(predictions)), list(reversed(references)))

    assert reversed_order == forward
