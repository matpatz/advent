"""Evaluate a context-bag checkpoint on held-out parsed binding windows."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

from advent_ai.evaluation.evaluate_model import validate_rewrites, write_predictions
from advent_ai.evaluation.metrics import name_metrics, save_metrics
from advent_ai.model.context_bag import build_examples, load_context_checkpoint
from advent_ai.training.train_context_bag import predict_context
from advent_ai.training.train_tiny import load_windows


def evaluate(
    data_dir: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    split: str = "test",
    predictions_out: Path | None = None,
    validate: bool = False,
    validation_limit: int = 0,
    batch_size: int = 2048,
    fae_summary: Path | None = None,
) -> dict[str, Any]:
    model, checkpoint = load_context_checkpoint(checkpoint_path)
    windows = load_windows(data_dir / f"{split}.pkl.gz")
    records = []
    for window in windows:
        for target in window["targets"]:
            record = dict(target)
            record["_window_path"] = window["path"]
            record["_window_sha256"] = window["sha256"]
            records.append(record)
    started = time.time()
    bags, labels, _ = build_examples(
        windows, buckets=model.config.buckets,
        feature_version=getattr(model.config, "feature_version", 1),
        token_vocab=checkpoint["token_vocab"],
    )
    feature_seconds = time.time() - started
    started = time.time()
    predictions = predict_context(model, checkpoint["labels"], bags, batch_size=batch_size)
    predict_seconds = time.time() - started
    if labels != [record["label"] for record in records]:
        raise RuntimeError("example/label order mismatch")
    metrics = name_metrics(records, predictions)
    metrics.update({
        "model": checkpoint["format"], "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("extra", {}).get("epoch"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "split": split, "windows": len(windows), "files": len({r["_window_path"] for r in records}),
        "prediction_seconds": round(predict_seconds, 3),
        "feature_seconds": round(feature_seconds, 3),
        "milliseconds_per_binding": round(1000 * (predict_seconds + feature_seconds) / max(1, len(records)), 3),
    })
    # Recompute using the canonical informativeness helper for parity with other reports.
    from advent_ai.evaluation.metrics import is_informative_name
    metrics["informative_slice"] = name_metrics(
        [dict(record, _informative=is_informative_name(record["label"])) for record in records],
        predictions, subset_key="_informative",
    )
    if predictions_out is not None:
        write_predictions(predictions_out, records, predictions, checkpoint_path)
    if fae_summary is not None and fae_summary.is_file():
        fae = json.loads(fae_summary.read_text(encoding="utf-8"))
        sample = set(fae.get("sample_paths", []))
        if sample:
            metrics["fae_sample_subset"] = name_metrics(
                [dict(record, _fae_sample=record["_window_path"] in sample) for record in records],
                predictions, subset_key="_fae_sample",
            )
    if validate:
        metrics["rewrite_validation"] = validate_rewrites(
            records, predictions, limit_files=validation_limit
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_metrics(output_path, metrics)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-v0"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/context-bag-v0/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/eval/context-bag-v0-test.json"))
    parser.add_argument("--predictions-out", type=Path,
                        default=Path("artifacts/eval/context-bag-v0-test-predictions.jsonl.gz"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--fae-summary", type=Path, default=Path("artifacts/eval/fae1/summary.json"))
    args = parser.parse_args(argv)
    metrics = evaluate(
        args.data, args.checkpoint, args.out, split=args.split,
        predictions_out=args.predictions_out, validate=args.validate,
        validation_limit=args.validation_limit, batch_size=args.batch_size,
        fae_summary=args.fae_summary,
    )
    print(json.dumps({key: value for key, value in metrics.items()
                      if key not in ("fae_sample_subset",)}, indent=2)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
