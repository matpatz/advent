"""Optional high-quality-mode inference backed by a local Ollama Qwen model.

This is not the regex renamer from the user's example. The local model gets
parser-derived anonymized source and returns placeholder -> identifier
suggestions; those suggestions are mapped back to binding ids and still pass
through Rename validation via safe_apply. It is slow on CPU, so it is an
optional backend, not the selected fast Advent model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from advent_ai.evaluation.llm_baseline import PROMPT, _ollama, _parse_mapping
from advent_ai.evaluation.metrics import name_metrics
from advent_ai.luau_tools import anonymize_paths, safe_apply_suggestion_jobs
from advent_ai.naming import is_valid_luau_identifier


def request_llm_mapping(
    anonymized: Mapping[str, Any], *, model: str = "qwen3.5:4b", num_ctx: int = 4096,
    timeout: float = 600, base_url: str = "http://127.0.0.1:11434",
) -> tuple[dict[str, str], float, str | None]:
    """Ask the optional local LLM for placeholder -> name suggestions.

    This only requests candidates; the caller decides which structural classes
    may use them and still validates the final map through safe_apply.
    """
    prompt = PROMPT.format(source=anonymized.get("source", ""))
    try:
        payload, seconds = _ollama(
            model, prompt, base_url=base_url, timeout=timeout, num_ctx=num_ctx
        )
        mapping = _parse_mapping(payload.get("response", ""))
        return mapping, seconds, None
    except Exception as error:  # optional fallback must not block the fast path
        return {}, 0.0, str(error)


def suggest_source_file_llm(
    path: Path, *, model: str = "qwen3.5:4b", num_ctx: int = 4096, timeout: float = 1200,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    started = time.time()
    [anonymized] = list(anonymize_paths([path]))
    if not anonymized.get("ok"):
        return {"ok": False, "stage": "anonymize", "error": anonymized.get("error"), "path": str(path)}
    prompt = PROMPT.format(source=anonymized["source"])
    try:
        payload, generate_seconds = _ollama(
            model, prompt, base_url=base_url, timeout=timeout, num_ctx=num_ctx
        )
        mapping = _parse_mapping(payload.get("response", ""))
        response_error = None
    except Exception as exc:
        mapping = {}
        generate_seconds = 0.0
        response_error = str(exc)
    suggestions: dict[str, str] = {}
    decision_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for entry in anonymized["mappings"]:
        placeholder = entry.get("placeholder")
        if not placeholder:
            continue
        binding_id = entry["bindingId"]
        raw = mapping.get(placeholder, "")
        suggested = raw if is_valid_luau_identifier(raw) else None
        accepted = bool(suggested and suggested != entry["original"])
        if accepted:
            suggestions[binding_id] = suggested
        prediction_rows.append({
            "binding_id": binding_id, "label": entry["original"], "placeholder": placeholder,
        })
        decision_rows.append({
            "binding_id": binding_id, "placeholder": placeholder,
            "current_name": entry["original"], "raw_prediction": raw,
            "suggested_name": suggested, "accepted_for_apply": accepted,
            "reference_count": entry.get("referenceCount"),
            "function_depth": entry.get("functionDepth"), "loop_depth": entry.get("loopDepth"),
        })
    apply_result = safe_apply_suggestion_jobs(
        [{"path": path, "suggestions": suggestions}], timeout_seconds=600
    )[0]
    predictions = [row["raw_prediction"] for row in decision_rows]
    report: dict[str, Any] = {
        "ok": bool(apply_result.get("ok")), "stage": apply_result.get("stage") if not apply_result.get("ok") else "ok",
        "error": response_error or apply_result.get("error"), "path": str(path), "backend": "ollama",
        "model": model, "num_ctx": num_ctx, "seconds": round(time.time() - started, 2),
        "generate_seconds": round(generate_seconds, 2), "proposed": len(mapping),
        "valid_suggestion_count": len(suggestions),
        "accepted_after_validation": apply_result.get("acceptedCount", 0),
        "conflict_rejected_count": len(apply_result.get("rejectedIds", [])),
        "conflict_resolution_used": bool(apply_result.get("conflictResolutionUsed", False)),
        "raw_metrics": name_metrics(prediction_rows, predictions),
        "suggestions": decision_rows,
    }
    if apply_result.get("ok"):
        report["source"] = apply_result["source"]
        report["changes"] = apply_result.get("changes", [])
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    args = parser.parse_args(argv)
    report = suggest_source_file_llm(
        args.path, model=args.model, num_ctx=args.num_ctx, timeout=args.timeout, base_url=args.base_url
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("suggestions", "source", "raw_metrics")}, indent=2)[:4000])
    if report.get("ok"):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report["source"], encoding="utf-8", newline="")
        return 0
    print(f"rename was not applied: stage={report.get('stage')} error={report.get('error')}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
