"""Versioned review decisions for binding-level rename suggestions.

The record keys every decision by source hash, binding id, model/checkpoint,
dataset version, and style so that an accepted/replaced name can be replayed in
the next training round without touching source text freehand.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DECISIONS = ("accept", "replace", "reject")


@dataclass(frozen=True)
class ReviewRecord:
    source_sha256: str
    binding_id: str
    predicted_name: str
    decision: str
    chosen_name: str | None = None
    reason: str = ""
    model_version: str = "advent-tiny-v0"
    checkpoint_sha256: str = ""
    data_version: str = "sample-v0/dataset-v0"
    analysis_format: str = "bindings-v1"
    split: str = "validation"
    style: str = "auto"
    reviewer: str = "advent-reviewer"
    reviewed_at: str = ""

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        if not self.source_sha256 or not self.binding_id or not self.predicted_name:
            raise ValueError("source_sha256, binding_id, and predicted_name are required")
        if self.decision in ("accept", "replace") and not self.chosen_name:
            raise ValueError("accepted/replaced decisions require chosen_name")
        if self.decision == "reject" and self.chosen_name:
            raise ValueError("reject records must not include a chosen replacement")

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, sort_keys=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_review(
    *,
    source_sha256: str,
    binding_id: str,
    predicted_name: str,
    decision: str,
    chosen_name: str | None = None,
    reason: str = "",
    model_version: str = "advent-tiny-v0",
    checkpoint_sha256: str = "",
    data_version: str = "sample-v0/dataset-v0",
    style: str = "auto",
    split: str = "validation",
    reviewer: str = "advent-reviewer",
    reviewed_at: str | None = None,
) -> ReviewRecord:
    return ReviewRecord(
        source_sha256=source_sha256, binding_id=binding_id,
        predicted_name=predicted_name, decision=decision, chosen_name=chosen_name,
        reason=reason, model_version=model_version, checkpoint_sha256=checkpoint_sha256,
        data_version=data_version, style=style, split=split, reviewer=reviewer,
        reviewed_at=reviewed_at or datetime.now(timezone.utc).isoformat(),
    )


def append_review(path: str | Path, record: ReviewRecord) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.to_json() + "\n")


def load_reviews(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
