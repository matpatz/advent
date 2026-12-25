"""Non-AI frequency baselines: global mode and parsed-structure mode."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from advent_ai.evaluation.metrics import name_metrics

_PLACEHOLDER = re.compile(r"^(?:v\d+|arg\d+|upval\d+|anon_?\d+|__x)$")


def _load(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)["windows"]


def _targets(windows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [target for window in windows for target in window["targets"]]


def _ref_bucket(count: int) -> int:
    if count <= 0:
        return 0
    if count == 1:
        return 1
    if count <= 3:
        return 2
    if count <= 7:
        return 3
    if count <= 15:
        return 4
    return 5


def _keys(target: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    ref = _ref_bucket(int(target.get("reference_count", 0)))
    fd = int(target.get("function_depth", 0))
    ld = int(target.get("loop_depth", 0))
    const = bool(target.get("is_const", False))
    return (
        ("fine", ref, min(fd, 2), min(ld, 1), const),
        ("mid", min(ref, 3), fd > 0, ld > 0, const),
        ("coarse", fd > 0, ld > 0, const),
    )


def _top(counter: Counter[str]) -> str:
    return min(counter.items(), key=lambda item: (-item[1], item[0]))[0]


def evaluate(train_windows: Sequence[dict[str, Any]], test_windows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    train_targets = _targets(train_windows)
    test_targets = _targets(test_windows)
    global_counts: Counter[str] = Counter(target["label"] for target in train_targets)
    by_level: list[defaultdict[tuple[Any, ...], Counter[str]]] = [
        defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    ]
    placeholder_counts: Counter[str] = Counter()
    for target in train_targets:
        for index, key in enumerate(_keys(target)):
            by_level[index][key][target["label"]] += 1
    global_mode = _top(global_counts)
    predictions = []
    for target in test_targets:
        prediction = None
        # Use a fine structural bucket only when it has enough evidence, then
        # back off to a broader parsed-structure bucket and finally the global mode.
        for level, minimum in ((0, 20), (1, 10), (2, 3)):
            counter = by_level[level].get(_keys(target)[level])
            if counter and sum(counter.values()) >= minimum:
                prediction = _top(counter)
                break
        predictions.append(prediction if prediction is not None else global_mode)
    metrics = name_metrics(test_targets, predictions)
    metrics["global_mode"] = global_mode
    metrics["train_targets"] = len(train_targets)
    metrics["test_targets"] = len(test_targets)
    metrics["baseline"] = "parsed-structure frequency backoff"
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-v0"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/eval/frequency-baseline.json"))
    args = parser.parse_args(argv)
    metrics = evaluate(_load(args.data / "train.pkl.gz"), _load(args.data / "test.pkl.gz"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
