"""Append curated service samples to an existing training split.

The normal dataset builder tokenizes a standalone corpus with its own
vocabulary.  To add service samples to the already-trained v1 pipeline without
changing its validation or locked test splits, this helper re-encodes the
anonymized service cache with the base dataset's vocabulary and char table and
appends only its train windows.  Validation and test files are copied
byte-for-byte from the base dataset.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import pickle
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from advent_ai.dataset.windows import encode_record

BASE_VALIDATION_FILES = ("val.pkl.gz", "test.pkl.gz")
COMPATIBLE_META_KEYS = (
    "window_size",
    "max_label_len",
    "pad_id",
    "unk_id",
    "mask_id",
    "pad_role",
    "mask_role",
    "identity_count",
    "hash_buckets",
    "hash_dimensions",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_gzip_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _label_char_ids(label: str, char_to_id: dict[str, int]) -> list[int] | None:
    ids = [1]  # BOS
    for char in label:
        if char not in char_to_id:
            return None
        ids.append(char_to_id[char])
    ids.append(2)  # EOS
    return ids


def augment_training_windows(
    base_data_dir: Path,
    service_splits_path: Path,
    service_cache_path: Path,
    output_dir: Path,
    *,
    augmentation_name: str = "service_curation",
) -> dict[str, Any]:
    """Write ``base train + service train`` using the base token/char vocab.

    Returns a small summary that is also stored at
    ``output_dir/augmentation_summary.json``.
    """
    base_meta_path = base_data_dir / "meta.json"
    if not base_meta_path.is_file():
        raise FileNotFoundError(f"base dataset meta.json not found: {base_meta_path}")
    if base_data_dir.resolve() == output_dir.resolve():
        raise ValueError("output_dir must differ from base_data_dir")
    meta = json.loads(base_meta_path.read_text(encoding="utf-8"))

    split_rows = [
        row
        for row in _read_jsonl(service_splits_path)
        if row.get("selected") and row.get("split") == "train"
    ]
    if not split_rows:
        raise ValueError("service splits contain no selected train rows")
    allowed_paths = {str(Path(row["candidate_path"]).resolve()) for row in split_rows}
    records = [
        record
        for record in _read_gzip_jsonl(service_cache_path)
        if str(Path(record["path"]).resolve()) in allowed_paths
    ]
    if len(records) != len(split_rows):
        raise ValueError(
            f"service cache matched {len(records)} of {len(split_rows)} selected train rows"
        )

    token_vocab = {token: index for index, token in enumerate(meta["token_vocab"])}
    char_to_id = {char: index for index, char in enumerate(meta["char_vocab"])}

    with gzip.open(base_data_dir / "train.pkl.gz", "rb") as handle:
        base_train = pickle.load(handle)
    original_train_windows = base_train["windows"]

    new_windows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    token_count = 0
    for record in records:
        windows, record_stats = encode_record(
            record,
            token_vocab,
            window_size=int(meta["window_size"]),
            split="train",
            max_label_len=int(meta["max_label_len"]),
        )
        stats.update(record_stats)
        token_count += int(record_stats.get("tokens", 0))
        for window in windows:
            for target in window["targets"]:
                char_ids = _label_char_ids(target["label"], char_to_id)
                target["char_ids"] = char_ids
                target["in_char_vocab"] = char_ids is not None
                if char_ids is None:
                    stats["targets_out_of_char_vocab"] += 1
            new_windows.append(window)

    if stats.get("skipped_missing_declaration"):
        raise ValueError(
            f"{stats['skipped_missing_declaration']} service targets had no declaration "
            "in the anonymized token stream"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_payload = {
        "windows": original_train_windows + new_windows,
        "split": "train",
    }
    with gzip.open(output_dir / "train.pkl.gz", "wb", compresslevel=4) as handle:
        pickle.dump(train_payload, handle, protocol=4)
    for filename in BASE_VALIDATION_FILES:
        shutil.copyfile(base_data_dir / filename, output_dir / filename)

    out_meta = copy.deepcopy(meta)
    base_build = dict(out_meta.get("summary", {}).get("splits", {}).get("train", {}).get("build", {}))
    stats_block = {
        "name": augmentation_name,
        "service_splits_path": str(service_splits_path),
        "service_splits_sha256": hashlib.sha256(service_splits_path.read_bytes()).hexdigest(),
        "service_cache_path": str(service_cache_path),
        "service_files": len(records),
        "service_windows": len(new_windows),
        "service_targets": sum(len(window["targets"]) for window in new_windows),
        "service_tokens": token_count,
        "base_train_windows": len(original_train_windows),
        "base_train_targets": int(base_build.get("targets", 0)),
        "base_train_files": int(base_build.get("files", 0)),
        "base_train_tokens": int(base_build.get("tokens", 0)),
        "skipped_missing_declaration": int(stats.get("skipped_missing_declaration", 0)),
        "skipped_long_label": int(stats.get("skipped_long_label", 0)),
        "targets_out_of_char_vocab": int(stats.get("targets_out_of_char_vocab", 0)),
        "license": "service samples: MIT (Roblox creator-docs code samples); base corpus: unverified",
    }
    out_meta.setdefault("summary", {})["service_augmentation"] = stats_block
    out_meta["summary"].setdefault("splits", {}).setdefault("train", {}).setdefault("build", {})
    build = out_meta["summary"]["splits"]["train"]["build"]
    for key, value in (
        ("files", len(records)),
        ("windows", len(new_windows)),
        ("targets", stats_block["service_targets"]),
        ("tokens", token_count),
    ):
        build[key] = int(build.get(key, 0)) + int(value)

    (output_dir / "meta.json").write_text(
        json.dumps(out_meta, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    augmentation_summary = {
        "format": "advent-service-augmentation-v1",
        "base_data_dir": str(base_data_dir),
        "output_dir": str(output_dir),
        "base_val_sha256": hashlib.sha256((base_data_dir / "val.pkl.gz").read_bytes()).hexdigest(),
        "output_val_sha256": hashlib.sha256((output_dir / "val.pkl.gz").read_bytes()).hexdigest(),
        "base_test_sha256": hashlib.sha256((base_data_dir / "test.pkl.gz").read_bytes()).hexdigest(),
        "output_test_sha256": hashlib.sha256((output_dir / "test.pkl.gz").read_bytes()).hexdigest(),
        **stats_block,
    }
    (output_dir / "augmentation_summary.json").write_text(
        json.dumps(augmentation_summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    return augmentation_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="base dataset directory")
    parser.add_argument("--service-splits", type=Path, required=True)
    parser.add_argument("--service-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="service_curation")
    args = parser.parse_args(argv)
    summary = augment_training_windows(
        args.base,
        args.service_splits,
        args.service_cache,
        args.out,
        augmentation_name=args.name,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
