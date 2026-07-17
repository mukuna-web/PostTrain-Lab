from __future__ import annotations

import re
from collections import Counter

_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    without_punctuation = _PUNCTUATION.sub(" ", value.casefold())
    return _WHITESPACE.sub(" ", without_punctuation).strip()


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_text(prediction).split()
    reference_tokens = normalize_text(reference).split()
    if not predicted_tokens and not reference_tokens:
        return 1.0
    if not predicted_tokens or not reference_tokens:
        return 0.0

    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_pairs(predictions: list[str], references: list[str]) -> dict[str, int | float]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        return {"sample_count": 0, "exact_match": 0.0, "token_f1": 0.0}

    exact_matches = [
        normalize_text(prediction) == normalize_text(reference)
        for prediction, reference in zip(predictions, references, strict=True)
    ]
    f1_scores = [
        token_f1(prediction, reference)
        for prediction, reference in zip(predictions, references, strict=True)
    ]
    return {
        "sample_count": len(predictions),
        "exact_match": sum(exact_matches) / len(exact_matches),
        "token_f1": sum(f1_scores) / len(f1_scores),
    }
