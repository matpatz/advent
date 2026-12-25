"""End-to-end benchmark-style evaluation: anonymized source -> safe rename -> score.

Raw top-1 scores assume every proposal is applied. In reality some proposals
collide and must be dropped, leaving those bindings as vN placeholders. This
module writes each anonymized held-out source to an ignored temp path, applies
the full prediction map with the validated conflict-resolving tool, and scores
the actual rewritten identifiers. Only generated temp source is used here; the
original-named source is never passed to the rename engine.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from advent_ai.evaluation.metrics import is_informative_name, name_metrics, save_metrics
from advent_ai.luau_tools import safe_apply_suggestion_jobs


def _load_predictions(path: Path) -> dict[str, dict[str, str]]:
    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                grouped[row["path"]][row["binding_id"]] = row["prediction"]
    return grouped


def evaluate(
    predictions: Path,
    cache: Path,
    output: Path,
    *,
    work_dir: Path = Path("artifacts/tmp/benchmark-style"),
    limit_files: int = 0,
) -> dict[str, Any]:
    predictions_by_path = _load_predictions(predictions)
    records = []
    with gzip.open(cache, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("ok") and record["path"] in predictions_by_path:
                records.append(record)
    records.sort(key=lambda item: item["path"])
    if limit_files:
        records = records[:limit_files]
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    target_records = []
    placeholders: dict[tuple[str, str], str] = {}
    temp_by_path: dict[str, Path] = {}
    for record in records:
        digest = hashlib.sha256(record["path"].encode("utf-8")).hexdigest()[:24]
        temp_path = (work_dir / f"{digest}.luau").resolve()
        temp_path.write_bytes(record["source"].encode("utf-8"))
        temp_by_path[record["path"]] = temp_path
        jobs.append({"path": str(temp_path), "suggestions": predictions_by_path[record["path"]]})
        for mapping in record["mappings"]:
            if mapping.get("placeholder"):
                placeholders[(record["path"], mapping["bindingId"])] = mapping["placeholder"]
                target_records.append({
                    "path": record["path"], "binding_id": mapping["bindingId"],
                    "label": mapping["original"], "placeholder": mapping["placeholder"],
                })
    started = time.time()
    results = safe_apply_suggestion_jobs(jobs, timeout_seconds=1200)
    seconds = time.time() - started
    accepted_by_path: dict[str, dict[str, str]] = {}
    accepted_changed: dict[str, dict[str, str]] = {}
    total_requested = total_accepted = conflicts_files = 0
    file_rows = []
    for result in results:
        # Recover original path by temp path.
        original_path = next(path for path, temp in temp_by_path.items() if str(temp) == result["path"])
        changes = {change["bindingId"]: change["to"] for change in result.get("changes", [])}
        accepted_by_path[original_path] = changes
        accepted_changed[original_path] = changes
        total_requested += int(result.get("requested", 0))
        total_accepted += int(result.get("acceptedCount", 0))
        conflicts_files += int(bool(result.get("conflictResolutionUsed")))
        file_rows.append({
            "path": original_path, "ok": bool(result.get("ok")),
            "requested": result.get("requested"), "acceptedCount": result.get("acceptedCount"),
            "conflictResolutionUsed": result.get("conflictResolutionUsed"),
        })
    predictions_out = []
    for record in target_records:
        changes = accepted_by_path.get(record["path"], {})
        output_name = changes.get(record["binding_id"], record["placeholder"])
        predictions_out.append(output_name)
    metrics = name_metrics(target_records, predictions_out)
    informative_flags = [is_informative_name(record["label"]) for record in target_records]
    metrics["informative_slice"] = name_metrics(
        [dict(record, _informative=flag) for record, flag in zip(target_records, informative_flags)],
        predictions_out, subset_key="_informative",
    )
    metrics.update({
        "evaluation": "benchmark-style validated rewrite",
        "files": len(records),
        "files_ok": sum(1 for row in file_rows if row["ok"]),
        "suggestions_requested_changes": total_requested,
        "suggestions_accepted_changes": total_accepted,
        "suggestion_acceptance_rate": total_accepted / max(1, total_requested),
        "files_with_conflicts_resolved": conflicts_files,
        "seconds": round(seconds, 2),
        "per_file": file_rows,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/dataset-v0/cache/test.jsonl.gz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-files", type=int, default=0)
    args = parser.parse_args(argv)
    metrics = evaluate(args.predictions, args.cache, args.out, limit_files=args.limit_files)
    print(json.dumps({key: value for key, value in metrics.items()
                      if key not in ("per_file", "informative_slice")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
