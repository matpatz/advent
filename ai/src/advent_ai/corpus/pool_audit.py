"""Audit the collector's accepted.jsonl sample pools, parse-only.

The candidate directories contain more files than the collector accepted. This
module deliberately reads only rows listed in each ``accepted.jsonl`` and opens
only the referenced candidate file. Source is data; nothing is executed.

Parsing/analysis is delegated to the existing Lune binding tool in bounded
batches. Per-file details are streamed to an ignored local JSONL manifest so a
large pool does not have to stay in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urlsplit

from advent_ai.luau_bridge import analyze_paths

DEFAULT_COLLECTORS = ("scriptblox-collect", "scriptblox-collect-big")


def host_of(url: str | None) -> str:
    if not url:
        return ""
    return (urlsplit(url).hostname or "").lower()


def load_rows(pool_root: Path, collector: str) -> list[dict[str, Any]]:
    accepted = pool_root / collector / "accepted.jsonl"
    rows: list[dict[str, Any]] = []
    with accepted.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                row["_collector"] = collector
                rows.append(row)
    return rows


def _dist(values: Sequence[int]) -> dict[str, int | float | None]:
    if not values:
        return {"min": None, "median": None, "max": None, "total": 0}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "max": ordered[-1],
        "total": sum(ordered),
    }


def _summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_collector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_collector[record["collector"]].append(record)

    def block(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        ok = [item for item in items if item.get("ok")]
        renamable = [item for item in items if item.get("ok")]
        return {
            "rows": len(items),
            "ok": len(ok),
            "stage_failures": dict(Counter(item.get("stage") or "ok" for item in items)),
            "hash_mismatch": sum(bool(item.get("hash_mismatch")) for item in items),
            "missing_file": sum(bool(item.get("missing")) for item in items),
            "bytes": sum(int(item.get("bytes") or 0) for item in items),
            "bindings": sum(int(item.get("binding_count") or 0) for item in items),
            "renamable_bindings": sum(int(item.get("renamable_count") or 0) for item in items),
            "occurrences": sum(int(item.get("occurrence_count") or 0) for item in items),
        }

    final_url_counts = Counter(item.get("final_url") or "" for item in records)
    duplicate_url_groups = [
        {"final_url": url, "rows": count} for url, count in final_url_counts.items() if count > 1 and url
    ]
    source_url_counts = Counter(item.get("source_url") or "" for item in records)
    return {
        "overall": block(records),
        "by_collector": {name: block(items) for name, items in sorted(by_collector.items())},
        "hosts": dict(Counter(item.get("host") or "" for item in records).most_common()),
        "quality": dict(sorted(Counter(item.get("quality") for item in records).items(), key=lambda item: str(item[0]))),
        "bytes_distribution": _dist([int(item.get("bytes") or 0) for item in records]),
        "duplicate_final_url_groups": len(duplicate_url_groups),
        "duplicate_final_url_rows": sum(group["rows"] for group in duplicate_url_groups),
        "unique_final_urls": len([url for url in final_url_counts if url]),
        "unique_source_urls": len([url for url in source_url_counts if url]),
        "top_error_snippets": Counter(
            (item.get("error") or "")[:160] for item in records if not item.get("ok")
        ).most_common(12),
        "license_status": "unverified-individual-sources; local experimentation only",
    }


def audit_pool(
    pool_root: Path,
    collectors: Sequence[str] = DEFAULT_COLLECTORS,
    *,
    batch_size: int = 32,
    max_big_bytes: int | None = None,
    include_big: bool = True,
    resume_manifest: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for collector in collectors:
        rows.extend(load_rows(pool_root, collector))

    existing: dict[str, dict[str, Any]] = {}
    if resume_manifest and resume_manifest.is_file():
        with resume_manifest.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    existing[item["candidate_path"]] = item

    records: list[dict[str, Any]] = []
    pending: list[tuple[dict[str, Any], Path, dict[str, Any]]] = []
    for row in rows:
        collector = row["_collector"]
        candidate = (pool_root / collector / "candidates" / row["file"]).resolve()
        base = {
            "collector": collector,
            "file": row["file"],
            "candidate_path": str(candidate),
            "sha256_declared": row.get("sha256"),
            "source_url": row.get("source_url"),
            "final_url": row.get("final_url"),
            "host": host_of(row.get("final_url") or row.get("source_url")),
            "hops": row.get("hops"),
            "bytes_declared": row.get("bytes"),
            "code_lines": row.get("code_lines"),
            "quality": row.get("quality"),
            "obScore": row.get("obScore"),
            "readScore": row.get("readScore"),
            "model_label": row.get("model_label"),
            "model_confidence": row.get("model_confidence"),
            "stage": "pending",
            "ok": False,
        }
        prior = existing.get(str(candidate))
        if prior is not None and prior.get("sha256_declared") == base["sha256_declared"]:
            records.append(prior)
            continue
        if not candidate.is_file():
            base.update(stage="missing", missing=True, error="candidate file does not exist")
            records.append(base)
            # Keep missing rows in order; pending results are filled after analysis.
            pending.append((row, candidate, base))
            pending.pop()
            continue
        data = candidate.read_bytes()
        base["bytes"] = len(data)
        base["sha256_actual"] = hashlib.sha256(data).hexdigest()
        base["hash_mismatch"] = base["sha256_actual"] != base["sha256_declared"]
        if max_big_bytes is not None and len(data) > max_big_bytes:
            base.update(stage="reserved-large")
            records.append(base)
            continue
        records.append(base)
        pending.append((row, candidate, base))

    # Fill missing rows need no analysis; pending only contains real readable files.
    if not include_big:
        pending = [item for item in pending if not (pool_root.name == "sample-collection"
                                                    and item[0]["_collector"].endswith("-big"))]
    pending_by_path = {str(path): base for _, path, base in pending}
    paths = list(pending_by_path)

    started = time.time()
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        try:
            analyzed = analyze_paths(chunk, batch_size=batch_size, timeout_seconds=240)
        except Exception as error:  # bridge failure is reported, not hidden
            for path in chunk:
                base = pending_by_path[path]
                base.update(stage="bridge_error", error=str(error)[:500])
            print(f"batch {start}: bridge error: {error}", file=sys.stderr, flush=True)
            continue
        for record in analyzed:
            base = pending_by_path[record["path"]]
            base.pop("missing", None)
            if record.get("ok"):
                analysis = record["analysis"]
                bindings = analysis.get("bindings", [])
                base.update(
                    ok=True,
                    stage="ok",
                    binding_count=analysis.get("bindingCount", len(bindings)),
                    renamable_count=sum(1 for b in bindings if b.get("renamable")),
                    occurrence_count=analysis.get("occurrenceCount", 0),
                )
            else:
                base.update(
                    ok=False,
                    stage=record.get("stage") or "unknown",
                    error=(record.get("error") or "")[:500],
                )
        if (start // batch_size) % 5 == 0:
            print(f"analyzed {min(start + batch_size, len(paths))}/{len(paths)} in {time.time()-started:.1f}s",
                  flush=True)

    return records, _summarize(records)


def write_report(records: Iterable[dict[str, Any]], summary: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--collector", action="append", dest="collectors")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-big-bytes", type=int, default=None)
    parser.add_argument("--no-big", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    manifest = args.out / "manifest.jsonl"
    records, summary = audit_pool(
        args.pool_root,
        tuple(args.collectors or DEFAULT_COLLECTORS),
        batch_size=args.batch_size,
        max_big_bytes=args.max_big_bytes,
        include_big=not args.no_big,
        resume_manifest=manifest if args.resume else None,
    )
    write_report(records, summary, args.out)
    print(json.dumps(summary, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
