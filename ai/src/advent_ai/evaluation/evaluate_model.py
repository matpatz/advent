"""Evaluate a trained Advent tiny checkpoint on parses/bindings held out from training."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from advent_ai.evaluation.metrics import is_informative_name, name_metrics, save_metrics
from advent_ai.inference.predict import predict_windows
from advent_ai.luau_tools import safe_apply_suggestion_jobs
from advent_ai.model.tiny import load_model_from_checkpoint
from advent_ai.naming import is_valid_luau_identifier


def _load_windows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)["windows"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_predictions(path: Path, records: Sequence[dict[str, Any]], predictions: Sequence[str],
                      checkpoint: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record, prediction in zip(records, predictions):
            handle.write(json.dumps({
                "path": record.get("_window_path"), "sha256": record.get("_window_sha256"),
                "binding_id": record["binding_id"], "label": record["label"],
                "placeholder": record["placeholder"], "prediction": prediction,
                "valid_identifier": is_valid_luau_identifier(prediction),
                "informative": is_informative_name(record["label"]),
                "checkpoint": str(checkpoint),
            }, ensure_ascii=True) + "\n")


def validate_rewrites(
    records: Sequence[dict[str, Any]],
    predictions: Sequence[str],
    *,
    batch_files: int = 32,
    limit_files: int = 0,
) -> dict[str, Any]:
    """Apply valid predicted maps with validated conflict resolution.

    A raw map often has colliding predictions. ``safe_apply`` first tests the
    whole map, then uses the rebuilt graph to drop conflicting later bindings
    until the remaining map passes Rename.apply's parse + graph comparison.
    """
    grouped: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for record, prediction in zip(records, predictions):
        path = record.get("_window_path")
        if path:
            grouped[path].append((record, prediction))
    paths = sorted(grouped)
    if limit_files:
        paths = paths[:limit_files]
    skipped_invalid = 0
    skipped_unchanged = 0
    jobs: list[dict[str, Any]] = []
    for path in paths:
        suggestions: dict[str, str] = {}
        for record, prediction in grouped[path]:
            if not is_valid_luau_identifier(prediction):
                skipped_invalid += 1
                continue
            if prediction == record.get("placeholder"):
                skipped_unchanged += 1
                continue
            suggestions[record["binding_id"]] = prediction
        jobs.append({"path": path, "suggestions": suggestions})
    ok_count = 0
    full_map_ok = 0
    files_with_conflicts = 0
    stage_counts: dict[str, int] = defaultdict(int)
    changed_total = 0
    requested_total = 0
    accepted_total = 0
    failures: list[dict[str, Any]] = []
    started = time.time()
    for start in range(0, len(jobs), batch_files):
        chunk = jobs[start:start + batch_files]
        results = safe_apply_suggestion_jobs(chunk)
        for result in results:
            stage_counts[str(result.get("stage") if not result.get("ok") else "ok")] += 1
            if result.get("ok"):
                ok_count += 1
                changed_total += len(result.get("changes", []))
                requested_total += int(result.get("requested", 0))
                accepted_total += int(result.get("acceptedCount", 0))
                if result.get("conflictResolutionUsed"):
                    files_with_conflicts += 1
                else:
                    full_map_ok += 1
            elif len(failures) < 20:
                failures.append({"path": result.get("path"), "stage": result.get("stage"),
                                 "error": (result.get("error") or "")[:400]})
        print(f"  validated {min(start + batch_files, len(jobs))}/{len(jobs)} files, "
              f"ok={ok_count} {time.time()-started:.1f}s", flush=True)
    return {
        "files_attempted": len(jobs),
        "files_ok": ok_count,
        "validation_success_rate": ok_count / max(1, len(jobs)),
        "files_full_map_valid": full_map_ok,
        "files_with_conflicts_resolved": files_with_conflicts,
        "stage_counts": dict(stage_counts),
        "suggestions_skipped_invalid": skipped_invalid,
        "suggestions_skipped_unchanged": skipped_unchanged,
        "bindings_changed_in_validated_files": changed_total,
        "suggestions_requested": requested_total,
        "suggestions_accepted": accepted_total,
        "suggestion_acceptance_rate": accepted_total / max(1, requested_total),
        "failures_sample": failures,
        "seconds": round(time.time() - started, 2),
    }


def evaluate(
    data_dir: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    split: str = "test",
    predictions_out: Path | None = None,
    validate: bool = False,
    validation_limit: int = 0,
    threads: int = 6,
    batch_windows: int = 16,
    fae_summary: Path | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(threads)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    windows = _load_windows(data_dir / f"{split}.pkl.gz")
    model, checkpoint = load_model_from_checkpoint(checkpoint_path)
    started = time.time()
    records, predictions = predict_windows(
        model, windows, meta["char_vocab"], batch_windows=batch_windows,
        max_length=meta["max_label_len"],
    )
    predict_seconds = time.time() - started
    duplicates = len(records) - len({(r.get("_window_path"), r["binding_id"]) for r in records})
    if duplicates:
        raise RuntimeError(f"duplicate binding targets across windows: {duplicates}")
    metrics = name_metrics(records, predictions)
    metrics.update({
        "model": "advent-tiny-v0",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("extra", {}).get("epoch"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "split": split,
        "windows": len(windows),
        "files": len({record.get("_window_path") for record in records}),
        "prediction_seconds": round(predict_seconds, 3),
        "milliseconds_per_binding": round(1000 * predict_seconds / max(1, len(records)), 3),
        "informative_subset": name_metrics(records, predictions, subset_key="informative_hint")
        if all("informative_hint" in r for r in records) else None,
        "in_char_vocab": name_metrics(records, predictions, subset_key="in_char_vocab")
        if all("in_char_vocab" in r for r in records) else None,
    })
    # Attach the informative flag for a second slice directly in this report.
    informative_flags = [is_informative_name(record["label"]) for record in records]
    metrics["informative_slice"] = name_metrics(
        [dict(record, _informative=flag) for record, flag in zip(records, informative_flags)],
        predictions, subset_key="_informative",
    )
    if predictions_out is not None:
        write_predictions(predictions_out, records, predictions, checkpoint_path)

    if fae_summary is not None and fae_summary.is_file():
        fae = json.loads(fae_summary.read_text(encoding="utf-8"))
        sample = set(fae.get("sample_paths", []))
        if sample:
            subset_records = [dict(record, _fae_sample=record.get("_window_path") in sample)
                              for record in records]
            metrics["fae_sample_subset"] = name_metrics(subset_records, predictions,
                                                        subset_key="_fae_sample")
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
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/tiny-v0/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/eval/tiny-v0-test.json"))
    parser.add_argument("--predictions-out", type=Path, default=Path("artifacts/eval/tiny-v0-test-predictions.jsonl.gz"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-windows", type=int, default=16)
    parser.add_argument("--fae-summary", type=Path, default=Path("artifacts/eval/fae1/summary.json"))
    args = parser.parse_args(argv)
    metrics = evaluate(
        args.data, args.checkpoint, args.out, split=args.split,
        predictions_out=args.predictions_out, validate=args.validate,
        validation_limit=args.validation_limit, threads=args.threads,
        batch_windows=args.batch_windows, fae_summary=args.fae_summary,
    )
    print(json.dumps({key: value for key, value in metrics.items()
                      if key not in ("in_char_vocab", "fae_sample_subset")}, indent=2)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
