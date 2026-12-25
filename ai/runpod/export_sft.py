"""Export the existing anonymized caches as file/chunk-level Qwen SFT data.

Run this where the v1 cache exists.  It never reads original-named source:
the inputs are ``data/dataset-v1/cache/{train,val,test}.jsonl.gz``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer

from sft_common import eligible_bindings, plan_sft_chunks


def _open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def _records(cache_path: Path):
    with _open_text(cache_path) as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("ok"):
                yield index, record


def export_split(cache_path: Path, out_path: Path, tokenizer: Tokenizer,
                 max_seq_len: int, limit: int = 0) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    counts = {
        "source_records": 0, "chunks": 0, "targets": 0,
        "candidate_mappings": 0, "excluded_bindings": 0,
        "token_min": 0, "token_max": 0, "token_median": 0,
        "multi_chunk_records": 0,
    }
    token_counts: list[int] = []
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=6) as handle:
        for record_index, record in _records(cache_path):
            if limit and counts["source_records"] >= limit:
                break
            source_id = hashlib.sha256(record["path"].encode("utf-8")).hexdigest()[:16]
            bindings = eligible_bindings(record)
            candidates = sum(1 for mapping in record.get("mappings", [])
                             if mapping.get("placeholder"))
            chunks = plan_sft_chunks(record["source"], bindings, tokenizer, max_seq_len)
            assigned = sum(chunk["targets"] for chunk in chunks)
            if assigned != len(bindings):
                raise AssertionError(
                    f"binding coverage mismatch for {source_id}: {assigned} != {len(bindings)}"
                )
            counts["source_records"] += 1
            counts["candidate_mappings"] += candidates
            counts["excluded_bindings"] += candidates - len(bindings)
            counts["targets"] += len(bindings)
            counts["chunks"] += len(chunks)
            counts["multi_chunk_records"] += int(len(chunks) > 1)
            for chunk_index, chunk in enumerate(chunks):
                row = {
                    "id": f"{out_path.name.split('.')[0]}-{record_index:05d}-{chunk_index:03d}",
                    "source_id": source_id,
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunks),
                    "targets": chunk["targets"],
                    "token_count": chunk["token_count"],
                    "messages": chunk["messages"],
                }
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                token_counts.append(chunk["token_count"])
    if token_counts:
        counts["token_min"] = min(token_counts)
        counts["token_max"] = max(token_counts)
        counts["token_median"] = int(statistics.median(token_counts))
    counts["seconds"] = round(time.time() - started, 1)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--tokenizer", type=Path, default=Path("qwen_tokenizer.json"))
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0, help="per split; for smoke-testing only")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    stats = {"max_seq_len": args.max_seq_len, "tokenizer": str(args.tokenizer), "splits": {}}
    for split in ("train", "val", "test"):
        cache_path = args.cache_dir / f"{split}.jsonl.gz"
        if not cache_path.is_file():
            raise SystemExit(f"missing cache: {cache_path}")
        result = export_split(cache_path, args.out_dir / f"{split}.jsonl.gz",
                              tokenizer, args.max_seq_len, args.limit)
        stats["splits"][split] = result
        print(split, json.dumps(result), flush=True)
    stats_path = args.out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
