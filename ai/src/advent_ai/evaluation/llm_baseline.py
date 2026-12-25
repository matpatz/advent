"""Experimental local-LLM candidate baseline over the same parsed anonymization.

This is deliberately NOT the regex renamer from the user's example. The model
receives anonymized Luau source, returns a placeholder -> identifier map, and
those binding-keyed suggestions still go through safe_apply's Rename validation.
It is an optional inference experiment (Ollama), not a training-data teacher and
not the selected v0 model unless measured to be worth using.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from advent_ai.evaluation.benchmark_style import evaluate as evaluate_e2e
from advent_ai.evaluation.metrics import is_informative_name, name_metrics
from advent_ai.naming import is_valid_luau_identifier

PROMPT = """You are an expert Luau programmer. The script below has already had its local variables renamed to anonymous placeholders (v0, v1, ...). Each placeholder is unique in the file and is a local variable or parameter. Fields, globals, strings, keywords, and member names were not changed.

For every placeholder local, infer a readable semantic name from how it is used throughout the code. Prefer a short, natural Luau identifier (1-3 words), matching the conventions implied by nearby code: lowerCamelCase for ordinary values/functions, PascalCase only for things naturally named that way. Good examples: player, character, humanoid, part, tweenInfo, connection, autoFarmEnabled. Avoid meaningless generic names such as value, object, variable, or data unless the code truly gives no clue. Do not reuse a name that already exists in a scope where it would collide.

Return ONLY a JSON object mapping every placeholder name to its new identifier. Example: {{"v0":"player","v1":"character"}}. Do not return code, comments, explanation, or keys other than placeholder names.

SCRIPT:
{source}
"""


def _ollama(model: str, prompt: str, *, base_url: str = "http://127.0.0.1:11434",
            timeout: float = 600, num_ctx: int = 8192) -> tuple[dict[str, Any], float]:
    body: dict[str, Any] = {
        "model": model, "prompt": prompt, "stream": False, "format": "json",
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 4096},
    }
    if model.lower().startswith("qwen3"):
        body["think"] = False
    request = urllib.request.Request(
        base_url + "/api/generate", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload, time.time() - started


def _parse_mapping(text: str) -> dict[str, str]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        value = json.loads(match.group(0)) if match else {}
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items() if isinstance(item, str)}


def evaluate(
    model: str, cache: Path, out_dir: Path, *, limit: int = 10, timeout: float = 600,
    base_url: str = "http://127.0.0.1:11434", sort_by_size: bool = False,
    num_ctx: int = 8192,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with gzip.open(cache, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record.get("ok"):
                    records.append(record)
    records.sort(key=(lambda record: len(record["source"])) if sort_by_size
                 else (lambda record: Path(record["path"]).name))
    if limit:
        records = records[:limit]
    prediction_rows = []
    per_file = []
    total_seconds = 0.0
    raw_seconds = 0.0
    invalid_count = 0
    for index, record in enumerate(records):
        prompt = PROMPT.format(source=record["source"])
        try:
            payload, seconds = _ollama(model, prompt, base_url=base_url, timeout=timeout,
                                       num_ctx=num_ctx)
            mapping = _parse_mapping(payload.get("response", ""))
            error = None
        except Exception as exc:  # keep going; report request errors
            mapping = {}
            error = str(exc)[:500]
            seconds = 0.0
        total_seconds += seconds
        raw_seconds += seconds
        raw_dir = out_dir / "raw"
        raw_dir.mkdir(exist_ok=True)
        if error is None:
            (raw_dir / f"{Path(record['path']).stem}.txt").write_text(
                payload.get("response", ""), encoding="utf-8"
            )
        mapping_by_binding: dict[str, str] = {}
        placeholders_by_id: dict[str, str] = {}
        for entry in record["mappings"]:
            if not entry.get("placeholder"):
                continue
            placeholders_by_id[entry["bindingId"]] = entry["placeholder"]
            proposed = mapping.get(entry["placeholder"], "")
            if proposed and is_valid_luau_identifier(proposed):
                mapping_by_binding[entry["bindingId"]] = proposed
            elif proposed:
                invalid_count += 1
        file_exact = 0
        for entry in record["mappings"]:
            if not entry.get("placeholder"):
                continue
            prediction = mapping_by_binding.get(entry["bindingId"], entry["placeholder"])
            file_exact += prediction == entry["original"]
            prediction_rows.append({
                "path": record["path"], "binding_id": entry["bindingId"],
                "label": entry["original"], "placeholder": entry["placeholder"],
                "prediction": prediction, "valid_identifier": True,
                "informative": is_informative_name(entry["original"]),
            })
        per_file.append({
            "path": record["path"], "seconds": round(seconds, 2), "error": error,
            "placeholders": len(placeholders_by_id), "predicted": len(mapping_by_binding),
            "exact": file_exact, "response_chars": len(payload.get("response", "")) if error is None else 0,
        })
        print(f"{model}: {index+1}/{len(records)} {Path(record['path']).name} "
              f"pred={len(mapping_by_binding)}/{len(placeholders_by_id)} exact={file_exact} "
              f"time={seconds:.1f}s err={error}", flush=True)
    predictions_path = out_dir / "predictions.jsonl.gz"
    with gzip.open(predictions_path, "wt", encoding="utf-8") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    labels = [row["label"] for row in prediction_rows]
    predictions = [row["prediction"] for row in prediction_rows]
    raw_metrics = name_metrics(prediction_rows, predictions)
    e2e = evaluate_e2e(
        predictions_path, cache, out_dir / "e2e.json",
        work_dir=Path("artifacts/tmp") / f"llm-benchmark-{model.replace(':', '-')}",
        limit_files=limit,
    )
    summary = {
        "model": model, "files": len(records), "targets": len(prediction_rows),
        "raw": raw_metrics, "e2e": {key: value for key, value in e2e.items()
                                    if key not in ("per_file", "informative_slice")},
        "e2e_informative": e2e["informative_slice"],
        "seconds_generate": round(total_seconds, 2), "seconds_wall": round(raw_seconds, 2),
        "invalid_proposals": invalid_count, "per_file": per_file,
        "sample_paths": [record["path"] for record in records],
        "license_note": "local Qwen model (Apache-2.0 license blob); optional inference experiment only",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5-coder:1.5b")
    parser.add_argument("--cache", type=Path, default=Path("data/dataset-v1/cache/test.jsonl.gz"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/eval/llm-qwen15"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--sort-by-size", action="store_true")
    parser.add_argument("--num-ctx", type=int, default=8192)
    args = parser.parse_args(argv)
    summary = evaluate(args.model, args.cache, args.out_dir, limit=args.limit,
                       timeout=args.timeout, base_url=args.base_url,
                       sort_by_size=args.sort_by_size, num_ctx=args.num_ctx)
    print(json.dumps({key: summary[key] for key in ("model", "files", "targets", "seconds_generate",
                                                     "invalid_proposals")}, indent=2))
    print("raw exact", summary["raw"]["exact_accuracy"], "e2e exact", summary["e2e"]["exact_accuracy"],
          "e2e renamed", summary["e2e"]["renamed_rate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
