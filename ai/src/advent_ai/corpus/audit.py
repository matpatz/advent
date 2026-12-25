"""Read-only audit of a local Luau source corpus.

This module reads files as bytes and never executes or imports them. It records
content hashes and basic shape/encoding statistics so later stages can decide what
is worth parsing. It does not determine whether a file is valid Luau.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

DEFAULT_EXTENSIONS = (".lua", ".luau")


@dataclass(frozen=True)
class SourceRecord:
    """One source file, identified by its path relative to the corpus root."""

    path: str
    sha256: str
    size_bytes: int
    lines: int
    longest_line_bytes: int
    valid_utf8: bool
    has_bom: bool
    has_crlf: bool


def _normalize_extensions(extensions: Iterable[str]) -> tuple[str, ...]:
    normalized = {extension.lower() if extension.startswith(".") else f".{extension.lower()}"
                  for extension in extensions}
    if not normalized:
        raise ValueError("at least one extension is required")
    return tuple(sorted(normalized))


def _percentile(sorted_values: Sequence[int], fraction: float) -> int | None:
    if not sorted_values:
        return None
    index = max(0, math.ceil(fraction * len(sorted_values)) - 1)
    return sorted_values[index]


def _distribution(values: Iterable[int]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    return {
        "min": ordered[0] if ordered else None,
        "median": median(ordered) if ordered else None,
        "p95": _percentile(ordered, 0.95),
        "max": ordered[-1] if ordered else None,
    }


def scan_source(root: Path | str, extensions: Sequence[str] = DEFAULT_EXTENSIONS) -> list[SourceRecord]:
    """Read matching files under ``root`` and return records sorted by relative path."""

    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"corpus directory does not exist: {root}")

    allowed = _normalize_extensions(extensions)
    paths = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in allowed),
        key=lambda path: path.relative_to(root).as_posix(),
    )

    records: list[SourceRecord] = []
    for path in paths:
        data = path.read_bytes()
        line_lengths = [len(line) for line in data.splitlines()]
        try:
            data.decode("utf-8")
            valid_utf8 = True
        except UnicodeDecodeError:
            valid_utf8 = False
        records.append(
            SourceRecord(
                path=path.relative_to(root).as_posix(),
                sha256=hashlib.sha256(data).hexdigest(),
                size_bytes=len(data),
                lines=len(line_lengths),
                longest_line_bytes=max(line_lengths, default=0),
                valid_utf8=valid_utf8,
                has_bom=data.startswith(b"\xef\xbb\xbf"),
                has_crlf=b"\r\n" in data,
            )
        )
    return records


def summarize(records: Sequence[SourceRecord], extensions: Sequence[str] = DEFAULT_EXTENSIONS) -> dict[str, object]:
    """Build a JSON-serializable summary, including exact-content duplicate groups."""

    by_hash: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record.path)

    duplicates = [
        {"sha256": digest, "paths": paths}
        for digest, paths in sorted(by_hash.items())
        if len(paths) > 1
    ]
    one_line = sum(record.lines <= 1 for record in records)
    return {
        "file_count": len(records),
        "total_bytes": sum(record.size_bytes for record in records),
        "unique_content_hashes": len(by_hash),
        "duplicate_groups": duplicates,
        "size_bytes": _distribution(record.size_bytes for record in records),
        "lines": _distribution(record.lines for record in records),
        "longest_line_bytes": _distribution(record.longest_line_bytes for record in records),
        "shape": {
            "one_line_files": one_line,
            "at_most_five_lines": sum(record.lines <= 5 for record in records),
            "longest_line_over_500_bytes": sum(record.longest_line_bytes > 500 for record in records),
            "longest_line_over_1000_bytes": sum(record.longest_line_bytes > 1000 for record in records),
        },
        "flags": {
            "invalid_utf8": sum(not record.valid_utf8 for record in records),
            "with_bom": sum(record.has_bom for record in records),
            "with_crlf": sum(record.has_crlf for record in records),
        },
        "extensions": list(_normalize_extensions(extensions)),
    }


def write_report(
    records: Sequence[SourceRecord],
    summary: dict[str, object],
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Write ``manifest.jsonl`` and ``summary.json`` into ``output_dir``."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    summary_path = output_dir / "summary.json"

    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return manifest_path, summary_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing the source files")
    parser.add_argument("--out", type=Path, required=True, help="directory for manifest.jsonl and summary.json")
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="file extensions to include (default: .lua .luau)",
    )
    args = parser.parse_args(argv)

    try:
        records = scan_source(args.source, args.extensions)
    except (NotADirectoryError, OSError, ValueError) as error:
        print(f"corpus audit failed: {error}", file=sys.stderr)
        return 2

    summary = summarize(records, args.extensions)
    manifest_path, summary_path = write_report(records, summary, args.out)
    print(f"Audited {summary['file_count']} files ({summary['total_bytes']} bytes).")
    print(f"Manifest: {manifest_path}")
    print(f"Summary:  {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

