"""Greedy inference and raw metrics for a Qwen2.5-Coder LoRA adapter.

The model sees an anonymized source (or a source chunk with no gold labels),
returns the same placeholder -> identifier JSON object used in SFT, and never
edits Luau directly.  The companion summary is a raw name-recovery score; a
validated benchmark-style rewrite is run separately with the existing local
safe-apply evaluator.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from advent_ai.evaluation.metrics import is_informative_name, name_metrics
from advent_ai.naming import is_valid_luau_identifier
from sft_common import (
    encode_ids,
    make_messages,
    parse_mapping,
    plan_inference_chunks,
    render_chat,
)


def load_records(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    records = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record.get("ok"):
                    records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", type=Path, default=Path("out/qwen25-coder-1.5b-lora"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/test.jsonl.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/eval-test"))
    parser.add_argument("--max-prompt-tokens", type=int, default=7600)
    parser.add_argument("--max-new-tokens", type=int, default=2560)
    parser.add_argument("--limit", type=int, default=0, help="first N files; use 20 for a smoke run")
    parser.add_argument("--sort-by-size", action="store_true")
    parser.add_argument("--save-responses", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for this adapter evaluation.")

    records = load_records(args.cache)
    if args.sort_by_size:
        records.sort(key=lambda record: len(record["source"]))
    if args.limit:
        records = records[:args.limit]
    if not records:
        raise SystemExit(f"no usable records in {args.cache}")

    tokenizer_dir = args.tokenizer or args.adapter
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model = model.merge_and_unload()
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    response_handle = None
    response_path = args.output_dir / "responses.jsonl.gz"
    if args.save_responses:
        response_handle = gzip.open(response_path, "wt", encoding="utf-8")

    prediction_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    total_chunks = 0
    invalid = 0
    parse_failures = 0
    generation_seconds = 0.0
    started = time.time()

    for file_index, record in enumerate(records):
        source_id = hashlib.sha256(record["path"].encode("utf-8")).hexdigest()[:16]
        allowed_placeholders = {mapping["placeholder"] for mapping in record["mappings"]
                                if mapping.get("placeholder")}
        ranges = plan_inference_chunks(record["source"], tokenizer, args.max_prompt_tokens)
        predicted: dict[str, str] = {}
        file_started = time.time()
        chunk_seconds: list[float] = []
        for chunk_index, (start, end) in enumerate(ranges):
            total_chunks += 1
            prompt = render_chat(make_messages(record["source"][start:end]), add_generation_prompt=True)
            encoded = encode_ids(tokenizer, prompt)
            input_ids = torch.tensor([encoded], dtype=torch.long, device=model.device)
            one_started = time.time()
            with torch.inference_mode():
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            seconds = time.time() - one_started
            generation_seconds += seconds
            chunk_seconds.append(seconds)
            response = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            mapping = parse_mapping(response)
            if not mapping:
                parse_failures += 1
            for placeholder, proposed in mapping.items():
                if placeholder not in allowed_placeholders:
                    continue
                if not is_valid_luau_identifier(proposed):
                    invalid += 1
                    continue
                # Keep the first chunk's proposal: it contains the declaration.
                predicted.setdefault(placeholder, proposed)
            if response_handle is not None:
                response_handle.write(json.dumps({
                    "source_id": source_id,
                    "chunk_index": chunk_index,
                    "chunk_count": len(ranges),
                    "seconds": round(seconds, 2),
                    "response": response,
                }, ensure_ascii=True) + "\n")

        placeholders = {mapping["placeholder"]: mapping for mapping in record["mappings"]
                        if mapping.get("placeholder")}
        for mapping in record["mappings"]:
            if not mapping.get("placeholder"):
                continue
            proposed = predicted.get(mapping["placeholder"], "")
            prediction = proposed if proposed and is_valid_luau_identifier(proposed) else mapping["placeholder"]
            prediction_rows.append({
                "path": record["path"],
                "binding_id": mapping["bindingId"],
                "label": mapping["original"],
                "placeholder": mapping["placeholder"],
                "prediction": prediction,
                "informative": is_informative_name(mapping["original"]),
            })
        file_rows.append({
            "source_id": source_id,
            "path": record["path"],
            "chunks": len(ranges),
            "targets": len(placeholders),
            "predicted": len(predicted),
            "seconds": round(time.time() - file_started, 2),
            "generation_seconds": round(sum(chunk_seconds), 2),
        })
        print(
            f"[{file_index + 1}/{len(records)}] {source_id} chunks={len(ranges)} "
            f"pred={len(predicted)}/{len(placeholders)} seconds={file_rows[-1]['seconds']:.1f}",
            flush=True,
        )

    if response_handle is not None:
        response_handle.close()

    labels = [row["label"] for row in prediction_rows]
    predictions = [row["prediction"] for row in prediction_rows]
    raw = name_metrics(prediction_rows, predictions)
    informative = name_metrics(prediction_rows, predictions, subset_key="informative")
    predictions_path = args.output_dir / "predictions.jsonl.gz"
    with gzip.open(predictions_path, "wt", encoding="utf-8") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary = {
        "experiment": "advent-qlora-sft-v1",
        "base_model": args.base_model,
        "adapter": str(args.adapter),
        "cache": str(args.cache),
        "files": len(records),
        "targets": len(prediction_rows),
        "chunks": total_chunks,
        "raw": raw,
        "raw_informative": informative,
        "invalid_proposals": invalid,
        "parse_failures": parse_failures,
        "seconds": round(time.time() - started, 2),
        "generate_seconds": round(generation_seconds, 2),
        "per_file": file_rows,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "files": summary["files"], "targets": summary["targets"],
        "raw_exact_accuracy": raw["exact_accuracy"],
        "informative_exact_accuracy": informative["informative_exact_accuracy"],
        "invalid_proposals": invalid, "parse_failures": parse_failures,
        "seconds": summary["seconds"],
    }, indent=2))
    print("wrote", predictions_path, "and", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
