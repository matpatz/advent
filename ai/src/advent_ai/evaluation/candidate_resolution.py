"""Try ranked alternative candidates when top-1 predictions collide.

Every round still sends a binding-id map to safe_apply.luau; only maps that
pass Rename validation are accepted. This reduces leftover placeholders and
can recover exact names when the top-1 candidate lost a scope conflict.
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

import torch

from advent_ai.evaluation.metrics import is_informative_name, name_metrics
from advent_ai.luau_tools import safe_apply_suggestion_jobs
from advent_ai.model.context_bag import build_examples, collate_bags, load_context_checkpoint
from advent_ai.naming import is_valid_luau_identifier
from advent_ai.training.train_tiny import load_windows


@torch.no_grad()
def topk_ensemble_with_scores(
    models: Sequence[Any], labels: Sequence[str],
    bags_by_signature: dict[tuple[int, int], Any],
    signatures: Sequence[tuple[int, int]],
    *, k: int = 10, batch_size: int = 2048,
    weights: Sequence[float] | None = None,
) -> list[list[tuple[str, float]]]:
    """Return ranked ``(candidate, probability)`` rows from the weighted ensemble.

    Probabilities are the softmax of the summed weighted logits. They are useful
    for confidence gating; callers that only need names should use
    :func:`topk_ensemble`.
    """
    for model in models:
        model.eval()
    n_items = len(bags_by_signature[signatures[0]])
    result: list[list[tuple[str, float]]] = []
    for start in range(0, n_items, batch_size):
        logits = None
        if weights is None:
            weights = [1.0] * len(models)
        for model, signature, weight in zip(models, signatures, weights):
            indices, offsets = collate_bags(
                bags_by_signature[signature], range(start, min(start + batch_size, n_items))
            )
            part = model(indices, offsets) * weight
            logits = part if logits is None else logits + part
        probabilities = torch.softmax(logits, dim=-1)
        top_probabilities, top_indices = probabilities.topk(
            min(k, probabilities.shape[1]), dim=-1
        )
        for index_row, probability_row in zip(top_indices.tolist(), top_probabilities.tolist()):
            result.append([
                (labels[index], float(probability))
                for index, probability in zip(index_row, probability_row)
            ])
    return result


@torch.no_grad()
def topk_ensemble(models: Sequence[Any], labels: Sequence[str],
                  bags_by_signature: dict[tuple[int, int], Any],
                  signatures: Sequence[tuple[int, int]],
                  *, k: int = 10, batch_size: int = 2048,
                  weights: Sequence[float] | None = None) -> list[list[str]]:
    scored = topk_ensemble_with_scores(
        models, labels, bags_by_signature, signatures,
        k=k, batch_size=batch_size, weights=weights,
    )
    return [[name for name, _ in row] for row in scored]


def resolve(candidates: dict[tuple[str, str], list[str]], records: Sequence[dict[str, Any]],
            work_dir: Path, *, max_rounds: int = 10) -> tuple[dict[tuple[str, str], str], list[dict[str, Any]]]:
    """Iteratively advance candidates for conflict-rejected bindings."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path_to_temp: dict[str, Path] = {}
    temp_to_path: dict[str, str] = {}
    placeholders: dict[tuple[str, str], str] = {}
    for record in records:
        digest = hashlib.sha256(record["path"].encode()).hexdigest()[:24]
        temp = (work_dir / f"{digest}.luau").resolve()
        temp.write_bytes(record["source"].encode("utf-8"))
        path_to_temp[record["path"]] = temp
        temp_to_path[str(temp)] = record["path"]
        for entry in record["mappings"]:
            if entry.get("placeholder"):
                placeholders[(record["path"], entry["bindingId"])] = entry["placeholder"]
    # Pre-filter invalid / placeholder / duplicate candidates but remember rank.
    clean: dict[tuple[str, str], list[str]] = {}
    for key, placeholder in placeholders.items():
        seen = set()
        values = []
        for name in candidates.get(key, []):
            if (is_valid_luau_identifier(name) and name != placeholder and name not in seen):
                values.append(name)
                seen.add(name)
        clean[key] = values
    chosen = {key: 0 for key in clean}
    last_changes: dict[str, dict[str, str]] = {}
    round_stats = []
    for round_index in range(max_rounds):
        jobs = []
        for record in records:
            suggestions: dict[str, str] = {}
            for entry in record["mappings"]:
                if not entry.get("placeholder"):
                    continue
                key = (record["path"], entry["bindingId"])
                values = clean[key]
                if chosen[key] < len(values):
                    suggestions[entry["bindingId"]] = values[chosen[key]]
            jobs.append({"path": str(path_to_temp[record["path"]]), "suggestions": suggestions})
        results = safe_apply_suggestion_jobs(jobs, timeout_seconds=1200)
        rejected_total = 0
        last_changes = {}
        for result in results:
            original_path = temp_to_path[result["path"]]
            last_changes[original_path] = {
                change["bindingId"]: change["to"] for change in result.get("changes", [])
            }
            rejected = result.get("rejectedIds", [])
            rejected_total += len(rejected)
            for binding_id in rejected:
                chosen[(original_path, binding_id)] += 1
        round_stats.append({"round": round_index, "rejected": rejected_total})
        print(f"candidate round {round_index}: rejected {rejected_total}", flush=True)
        if rejected_total == 0:
            break
    final: dict[tuple[str, str], str] = {}
    for key, placeholder in placeholders.items():
        accepted = last_changes.get(key[0], {})
        final[key] = accepted.get(key[1], placeholder)
    return final, round_stats


def evaluate(data_dir: Path, checkpoints: Sequence[Path], out: Path, *, split: str = "test",
             k: int = 10, weights: Sequence[float] | None = None) -> dict[str, Any]:
    models, payloads = [], []
    for path in checkpoints:
        model, payload = load_context_checkpoint(path)
        models.append(model)
        payloads.append(payload)
    labels = payloads[0]["labels"]
    windows = load_windows(data_dir / f"{split}.pkl.gz")
    cache = data_dir / "cache" / f"{split}.jsonl.gz"
    records = []
    with gzip.open(cache, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record.get("ok"):
                    records.append(record)
    records_by_path = {record["path"]: record for record in records}
    target_records = []
    target_keys = []
    for window in windows:
        for target in window["targets"]:
            record = dict(target)
            record["_window_path"] = window["path"]
            target_records.append(record)
            target_keys.append((window["path"], target["binding_id"]))
    if [key[1] for key in target_keys] and len(set(target_keys)) != len(target_keys):
        raise RuntimeError("duplicate binding targets")
    started = time.time()
    signatures = [
        (model.config.buckets, getattr(model.config, "feature_version", 1)) for model in models
    ]
    bags_by_signature: dict[tuple[int, int], Any] = {}
    for signature in sorted(set(signatures)):
        bags_by_signature[signature], _, _ = build_examples(
            windows, buckets=signature[0], feature_version=signature[1],
            token_vocab=payloads[0]["token_vocab"],
        )
    if weights is not None and len(weights) != len(models):
        raise ValueError("weights must match checkpoint count")
    topk = topk_ensemble(models, labels, bags_by_signature, signatures, k=k, weights=weights)
    candidate_seconds = time.time() - started
    candidates = {key: names for key, names in zip(target_keys, topk)}
    final_map, rounds = resolve(candidates, records, Path("artifacts/tmp/candidate-resolution"), max_rounds=k)
    predictions = [final_map[key] for key in target_keys]
    metrics = name_metrics(target_records, predictions)
    metrics["informative_slice"] = name_metrics(
        [dict(record, _informative=is_informative_name(record["label"])) for record in target_records],
        predictions, subset_key="_informative",
    )
    metrics.update({
        "model": "advent-context-bag-v1-ensemble-candidate-resolution",
        "checkpoints": [str(path) for path in checkpoints], "k": k, "split": split,
        "weights": list(weights) if weights is not None else None,
        "files": len(records), "targets": len(target_records), "rounds": rounds,
        "candidate_seconds": round(candidate_seconds, 2), "total_seconds": round(time.time() - started, 2),
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-v1"))
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--weight", type=float, action="append", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    metrics = evaluate(args.data, args.checkpoint, args.out, split=args.split, k=args.k,
                       weights=args.weight)
    print(json.dumps({k: v for k, v in metrics.items() if k != "informative_slice"}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
