"""Build tokenized, binding-level training windows from curated split files.

Each selected source is anonymized by the validated Lune Renamer (all renamable
locals -> distinct vN placeholders). Model input is lexed from the anonymized
source with comments dropped; placeholder identifier tokens become one MASK
token plus a per-file binding identity. Targets are the original names keyed by
the binding id from Bindings.analyze.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from advent_ai.lexer import lex, token_hash_ids
from advent_ai.luau_tools import anonymize_paths

PAD_ID = 0
UNK_ID = 1
MASK_ID = 2
SPECIAL_TOKENS = ("<pad>", "<unk>", "<mask>")
ROLE_TO_ID = {
    "keyword": 0, "ident": 1, "field": 2, "string": 3,
    "number": 4, "punct": 5, "newline": 6,
}
PAD_ROLE = 7
MASK_ROLE = 8
IDENTITY_COUNT = 255
HASH_BUCKETS = 2048
HASH_DIMENSIONS = 4


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return cached
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                cached[record["path"]] = record
    return cached


def anonymize_split(
    rows: Sequence[dict[str, Any]],
    cache_path: Path,
    *,
    batch_size: int = 4,
    log_every: int = 100,
) -> dict[str, Any]:
    """Anonymize selected rows once, resumably appending JSON records to gzip."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = _load_cache(cache_path)
    pending = [str(Path(row["candidate_path"]).resolve()) for row in rows
               if str(Path(row["candidate_path"]).resolve()) not in cached]
    started = time.time()
    done = 0
    if pending:
        with gzip.open(cache_path, "at", encoding="utf-8") as handle:
            for record in anonymize_paths(pending, batch_size=batch_size, timeout_seconds=300):
                if record.get("ok"):
                    cached[record["path"]] = record
                else:
                    cached[record["path"]] = record
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
                done += 1
                if done % log_every == 0:
                    print(f"  anonymized {done}/{len(pending)} ({time.time()-started:.1f}s)", flush=True)
    return {
        "requested": len(rows),
        "cached_ok": sum(1 for r in cached.values() if r.get("ok")),
        "cached_failed": sum(1 for r in cached.values() if not r.get("ok")),
        "newly_processed": done,
        "seconds": round(time.time() - started, 2),
    }


def build_vocab(
    records: Iterable[dict[str, Any]],
    *,
    vocab_size: int = 4096,
) -> tuple[list[str], Counter[str]]:
    counts: Counter[str] = Counter()
    for record in records:
        if not record.get("ok"):
            continue
        placeholders = {m["placeholder"] for m in record["mappings"] if m.get("placeholder")}
        for token in lex(record["source"]):
            if token.kind == "ident" and token.text in placeholders:
                continue
            counts[token.key] += 1
    limit = max(1, vocab_size - len(SPECIAL_TOKENS))
    # Deterministic tie break: more frequent first, then lexical key.
    common = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return list(SPECIAL_TOKENS) + [key for key, _ in common], counts


def build_char_vocab(records: Iterable[dict[str, Any]], max_label_len: int = 48) -> list[str]:
    chars: set[str] = set()
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
    for record in records:
        if not record.get("ok"):
            continue
        for mapping in record["mappings"]:
            if mapping.get("placeholder") and len(mapping["original"]) <= max_label_len:
                chars.update(c for c in mapping["original"] if c in allowed)
    return ["<pad>", "<bos>", "<eos>"] + sorted(chars)


def encode_record(
    record: dict[str, Any],
    vocab: dict[str, int],
    *,
    window_size: int,
    split: str,
    max_label_len: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Encode one anonymized file into non-overlapping windows.

    A binding is a target in the unique window containing its declaration.
    All of its MASK occurrences inside that window are pooled by the model.
    """
    if not record.get("ok"):
        return [], {"files": 1, "failed": 1}
    tokens = lex(record["source"])
    by_placeholder = {
        m["placeholder"]: m for m in record["mappings"] if m.get("placeholder")
    }
    input_ids: list[int] = []
    roles: list[int] = []
    identities: list[int] = []
    hashes: list[int] = []
    positions_by_binding: dict[str, list[int]] = {}
    for index, token in enumerate(tokens):
        mapping = by_placeholder.get(token.text) if token.kind == "ident" else None
        if mapping is not None:
            binding_id = mapping["bindingId"]
            identity = int(binding_id[1:]) % IDENTITY_COUNT + 1
            input_ids.append(MASK_ID)
            roles.append(MASK_ROLE)
            identities.append(identity)
            hashes.extend((0, 0, 0, 0))
            positions_by_binding.setdefault(binding_id, []).append(index)
        else:
            input_ids.append(vocab.get(token.key, UNK_ID))
            roles.append(ROLE_TO_ID[token.kind])
            identities.append(0)
            hashes.extend(token_hash_ids(token.key, HASH_DIMENSIONS, HASH_BUCKETS))

    windows: list[dict[str, Any]] = []
    stats = {"files": 1, "failed": 0, "tokens": len(tokens), "targets": 0,
             "skipped_missing_declaration": 0, "skipped_long_label": 0}
    for mapping in by_placeholder.values():
        if not positions_by_binding.get(mapping["bindingId"]):
            stats["skipped_missing_declaration"] += 1
    length = len(tokens)
    for start in range(0, length, window_size):
        end = min(start + window_size, length)
        targets: list[dict[str, Any]] = []
        for mapping in by_placeholder.values():
            positions = positions_by_binding.get(mapping["bindingId"])
            if not positions:
                continue
            declaration = positions[0]
            if not (start <= declaration < end):
                continue
            if len(mapping["original"]) > max_label_len:
                stats["skipped_long_label"] += 1
                continue
            local_positions = [p - start for p in positions if start <= p < end]
            targets.append({
                "binding_id": mapping["bindingId"],
                "label": mapping["original"],
                "placeholder": mapping["placeholder"],
                "positions": local_positions,
                "reference_count": mapping.get("referenceCount", 0),
                "function_depth": mapping.get("functionDepth", 0),
                "loop_depth": mapping.get("loopDepth", 0),
                "is_const": bool(mapping.get("isConst", False)),
            })
        if not targets:
            continue
        stats["targets"] += len(targets)
        windows.append({
            "split": split,
            "path": record["path"],
            "sha256": record.get("sha256"),
            "window_index": len(windows),
            "length": end - start,
            "input_ids": np.asarray(input_ids[start:end], dtype=np.int16),
            "roles": np.asarray(roles[start:end], dtype=np.int8),
            "identities": np.asarray(identities[start:end], dtype=np.int16),
            "hashes": np.asarray(hashes[start * HASH_DIMENSIONS:end * HASH_DIMENSIONS],
                                 dtype=np.int16).reshape(end - start, HASH_DIMENSIONS),
            "targets": targets,
        })
    return windows, stats


def _char_ids(label: str, char_to_id: dict[str, int]) -> list[int] | None:
    ids = [1]  # BOS
    for char in label:
        if char not in char_to_id:
            return None
        ids.append(char_to_id[char])
    ids.append(2)  # EOS
    return ids


def build_dataset(
    splits_path: Path,
    output_dir: Path,
    *,
    window_size: int = 384,
    max_label_len: int = 48,
    vocab_size: int = 4096,
    batch_size: int = 4,
) -> dict[str, Any]:
    rows = _read_rows(splits_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"
    split_rows = {
        name: [row for row in rows if row.get("selected") and row.get("split") == name]
        for name in ("train", "val", "test")
    }
    summaries: dict[str, Any] = {"window_size": window_size, "max_label_len": max_label_len,
                                 "vocab_size_limit": vocab_size, "splits": {}}
    records: dict[str, list[dict[str, Any]]] = {}
    for name, items in split_rows.items():
        cache_path = cache_dir / f"{name}.jsonl.gz"
        print(f"[{name}] anonymizing {len(items)} files", flush=True)
        summaries["splits"][name] = {
            "anonymize": anonymize_split(items, cache_path, batch_size=batch_size)
        }
        cached_by_path = _load_cache(cache_path)
        records[name] = [
            cached_by_path[str(Path(row["candidate_path"]).resolve())]
            for row in items
            if str(Path(row["candidate_path"]).resolve()) in cached_by_path
        ]
        summaries["splits"][name]["records"] = len(records[name])

    vocab_list, token_counts = build_vocab(records["train"], vocab_size=vocab_size)
    vocab = {key: index for index, key in enumerate(vocab_list)}
    char_list = build_char_vocab(records["train"], max_label_len=max_label_len)
    char_to_id = {char: index for index, char in enumerate(char_list)}
    summaries["vocab_size"] = len(vocab_list)
    summaries["char_vocab"] = char_list
    summaries["train_top_tokens"] = token_counts.most_common(30)

    for name in ("train", "val", "test"):
        all_windows: list[dict[str, Any]] = []
        stat = Counter()
        for record in records[name]:
            character_ok = True
            windows, record_stats = encode_record(
                record, vocab, window_size=window_size, split=name,
                max_label_len=max_label_len,
            )
            stat.update(record_stats)
            for window in windows:
                # Store decoded char ids for training convenience. For eval,
                # labels outside the train char set remain targets but are
                # predictably wrong (unknown characters).
                for target in window["targets"]:
                    target["char_ids"] = _char_ids(target["label"], char_to_id)
                    target["in_char_vocab"] = target["char_ids"] is not None
                    if target["char_ids"] is None:
                        character_ok = False
                all_windows.append(window)
            if not character_ok:
                stat["files_with_out_of_vocab_label_chars"] += 1
        path = output_dir / f"{name}.pkl.gz"
        with gzip.open(path, "wb", compresslevel=4) as handle:
            pickle.dump({"windows": all_windows, "split": name}, handle, protocol=4)
        stat["windows"] = len(all_windows)
        stat["avg_window_tokens"] = round(
            sum(w["length"] for w in all_windows) / max(1, len(all_windows)), 2
        )
        summaries["splits"][name]["build"] = dict(stat)
        print(f"[{name}] wrote {path}: {dict(stat)}", flush=True)

    meta = {
        "format": "advent-windows-v0",
        "window_size": window_size,
        "max_label_len": max_label_len,
        "token_vocab": vocab_list,
        "char_vocab": char_list,
        "pad_id": PAD_ID, "unk_id": UNK_ID, "mask_id": MASK_ID,
        "pad_role": PAD_ROLE, "mask_role": MASK_ROLE,
        "identity_count": IDENTITY_COUNT,
        "hash_buckets": HASH_BUCKETS, "hash_dimensions": HASH_DIMENSIONS,
        "summary": summaries,
        "license_status": "unverified; local experimentation only",
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=True) + "\n", encoding="utf-8")
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=384)
    parser.add_argument("--max-label-len", type=int, default=48)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    summary = build_dataset(
        args.splits, args.out, window_size=args.window_size, max_label_len=args.max_label_len,
        vocab_size=args.vocab_size, batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
