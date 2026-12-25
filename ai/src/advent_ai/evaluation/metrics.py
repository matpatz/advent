"""Local name-recovery metrics. These are not presented as Luaudit's formula."""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from typing import Any, Sequence

from advent_ai.naming import is_valid_luau_identifier, split_identifier

_PLACEHOLDER_LIKE = re.compile(r"^(?:_+|v\d+|arg\d+|upval\d+|anon_?\d+|__x)$")


def is_informative_name(name: str) -> bool:
    """Heuristic slice: names with enough content to judge readability."""
    if _PLACEHOLDER_LIKE.fullmatch(name):
        return False
    if len(name) <= 2:
        return False
    return True


def word_overlap(label: str, prediction: str) -> float:
    try:
        left = [word.lower() for word in split_identifier(label)]
        right = [word.lower() for word in split_identifier(prediction)]
    except ValueError:
        return 0.0
    if not left and not right:
        return 1.0
    left_counts, right_counts = Counter(left), Counter(right)
    intersection = sum((left_counts & right_counts).values())
    union = sum((left_counts | right_counts).values())
    return intersection / max(1, union)


def name_metrics(
    records: Sequence[dict[str, Any]],
    predictions: Sequence[str],
    *,
    subset_key: str | None = None,
) -> dict[str, Any]:
    if len(records) != len(predictions):
        raise ValueError("records and predictions must have the same length")
    indices = list(range(len(records)))
    if subset_key is not None:
        indices = [i for i in indices if records[i].get(subset_key)]
        if not indices:
            return {"targets": 0}
    total = len(indices)
    exact = 0
    casefold_exact = 0
    valid = 0
    renamed = 0
    valid_renamed = 0
    informativeness = 0
    informative_exact = 0
    informative_valid = 0
    word_similarity = 0.0
    char_similarity = 0.0
    for index in indices:
        record = records[index]
        prediction = predictions[index]
        label = record["label"]
        placeholder = record.get("placeholder", "")
        is_valid = is_valid_luau_identifier(prediction)
        is_renamed = prediction != placeholder
        is_exact = prediction == label
        exact += is_exact
        casefold_exact += prediction.lower() == label.lower()
        valid += is_valid
        renamed += is_renamed
        valid_renamed += is_valid and is_renamed
        word_similarity += word_overlap(label, prediction)
        char_similarity += difflib.SequenceMatcher(None, label.lower(), prediction.lower()).ratio()
        if is_informative_name(label):
            informativeness += 1
            informative_exact += is_exact
            informative_valid += is_valid and is_renamed
    return {
        "targets": total,
        "exact": exact,
        "exact_accuracy": exact / max(1, total),
        "casefold_exact_accuracy": casefold_exact / max(1, total),
        "valid_identifier_rate": valid / max(1, total),
        "renamed_rate": renamed / max(1, total),
        "valid_renamed_rate": valid_renamed / max(1, total),
        "mean_word_jaccard": word_similarity / max(1, total),
        "mean_char_similarity": char_similarity / max(1, total),
        "informative_targets": informativeness,
        "informative_exact": informative_exact,
        "informative_exact_accuracy": informative_exact / max(1, informativeness),
        "informative_valid_renamed_rate": informative_valid / max(1, informativeness),
        "subset": subset_key or "all-targets",
    }


def save_metrics(path: Any, metrics: dict[str, Any]) -> None:
    from pathlib import Path

    Path(path).write_text(json.dumps(metrics, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
