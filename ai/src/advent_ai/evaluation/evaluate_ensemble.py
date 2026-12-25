"""Evaluate an average-logit ensemble of context-bag checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from advent_ai.evaluation.evaluate_model import validate_rewrites, write_predictions
from advent_ai.evaluation.metrics import is_informative_name, name_metrics
from advent_ai.model.context_bag import (
    build_examples, collate_bags, load_context_checkpoint,
)
from advent_ai.training.train_tiny import load_windows


@torch.no_grad()
def predict_ensemble(
    models: Sequence[Any], labels: Sequence[str], bags: Sequence[Any], weights: Sequence[float],
    batch_size: int = 2048,
) -> list[str]:
    for model in models:
        model.eval()
    predictions: list[str] = []
    for start in range(0, len(bags), batch_size):
        indices, offsets = collate_bags(bags, range(start, min(start + batch_size, len(bags))))
        logits = None
        for model, weight in zip(models, weights):
            part = model(indices, offsets) * weight
            logits = part if logits is None else logits + part
        predictions.extend(labels[index] for index in logits.argmax(dim=-1).tolist())
    return predictions


@torch.no_grad()
def predict_ensemble_heterogeneous(
    models: Sequence[Any], labels: Sequence[str],
    bags_by_signature: dict[tuple[int, int], Any],
    signatures: Sequence[tuple[int, int]], weights: Sequence[float],
    batch_size: int = 2048,
) -> list[str]:
    """Average logits from models that may hash features into different bucket spaces."""
    for model in models:
        model.eval()
    n_items = len(bags_by_signature[signatures[0]])
    predictions: list[str] = []
    for start in range(0, n_items, batch_size):
        logits = None
        for model, signature, weight in zip(models, signatures, weights):
            indices, offsets = collate_bags(
                bags_by_signature[signature], range(start, min(start + batch_size, n_items))
            )
            part = model(indices, offsets) * weight
            logits = part if logits is None else logits + part
        predictions.extend(labels[index] for index in logits.argmax(dim=-1).tolist())
    return predictions


def evaluate(
    data_dir: Path, checkpoints: Sequence[Path], output_path: Path, *,
    split: str = "test", weights: Sequence[float] | None = None,
    predictions_out: Path | None = None, validate: bool = False,
    validation_limit: int = 0, batch_size: int = 2048,
) -> dict[str, Any]:
    models = []
    payloads = []
    for path in checkpoints:
        model, payload = load_context_checkpoint(path)
        models.append(model)
        payloads.append(payload)
    labels = payloads[0]["labels"]
    if any(payload["labels"] != labels for payload in payloads[1:]):
        raise ValueError("ensemble checkpoints do not share the same label shortlist")
    if weights is None:
        weights = [1.0 / len(models)] * len(models)
    if len(weights) != len(models):
        raise ValueError("weights must match checkpoint count")
    windows = load_windows(data_dir / f"{split}.pkl.gz")
    records = []
    for window in windows:
        for target in window["targets"]:
            record = dict(target)
            record["_window_path"] = window["path"]
            record["_window_sha256"] = window["sha256"]
            records.append(record)
    started = time.time()
    signatures = [
        (model.config.buckets, getattr(model.config, "feature_version", 1)) for model in models
    ]
    bags_by_signature: dict[tuple[int, int], Any] = {}
    for signature in sorted(set(signatures)):
        bags, bag_labels, _ = build_examples(
            windows, buckets=signature[0], feature_version=signature[1],
            token_vocab=payloads[0]["token_vocab"],
        )
        if bag_labels != [record["label"] for record in records]:
            raise RuntimeError("example/label order mismatch")
        bags_by_signature[signature] = bags
    feature_seconds = time.time() - started
    started = time.time()
    predictions = predict_ensemble_heterogeneous(
        models, labels, bags_by_signature, signatures, weights, batch_size=batch_size
    )
    predict_seconds = time.time() - started
    metrics = name_metrics(records, predictions)
    metrics.update({
        "model": "advent-context-bag-v1-ensemble", "checkpoints": [str(p) for p in checkpoints],
        "weights": list(weights), "parameters": sum(p.numel() for m in models for p in m.parameters()),
        "split": split, "windows": len(windows), "files": len({r["_window_path"] for r in records}),
        "prediction_seconds": round(predict_seconds, 3), "feature_seconds": round(feature_seconds, 3),
        "informative_slice": name_metrics(
            [dict(record, _informative=is_informative_name(record["label"])) for record in records],
            predictions, subset_key="_informative",
        ),
    })
    if predictions_out is not None:
        write_predictions(predictions_out, records, predictions, checkpoints[0])
    if validate:
        metrics["rewrite_validation"] = validate_rewrites(
            records, predictions, limit_files=validation_limit
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-v1"))
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predictions-out", type=Path, default=None)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args(argv)
    metrics = evaluate(
        args.data, args.checkpoint, args.out, split=args.split, weights=args.weights,
        predictions_out=args.predictions_out, validate=args.validate,
        validation_limit=args.validation_limit, batch_size=args.batch_size,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "informative_slice"}, indent=2)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
