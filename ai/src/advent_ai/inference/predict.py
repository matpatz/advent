"""Window-level model prediction helpers shared by training and evaluation."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from advent_ai.model.tiny import collate_windows


def invalid_first_char_ids(char_vocab: Sequence[str]) -> list[int]:
    special = 3
    return [index for index, char in enumerate(char_vocab)
            if index >= special and (char.isdigit() or char == "_")]


@torch.no_grad()
def predict_windows(
    model: Any,
    windows: Sequence[dict[str, Any]],
    char_vocab: Sequence[str],
    *,
    batch_windows: int = 16,
    max_length: int = 48,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Greedy-decode one name for every target in every window, in order."""
    model.eval()
    records: list[dict[str, Any]] = []
    predictions: list[str] = []
    invalid_first = invalid_first_char_ids(char_vocab)
    model.char_vocab = list(char_vocab)
    for start in range(0, len(windows), batch_windows):
        chunk = windows[start:start + batch_windows]
        batch = collate_windows(chunk, supervised_only=False)
        hidden = model.encode(
            batch["input_ids"], batch["roles"], batch["identities"], batch["hashes"],
            batch["attention_mask"],
        )
        representation = model.pool_targets(
            hidden, batch["target_mask"], batch["target_valid"], batch["struct_features"]
        )
        texts = model.greedy_decode(
            representation, max_length=max_length, invalid_first_ids=invalid_first
        )
        records.extend(batch["target_records"])
        predictions.extend(texts)
    return records, predictions
