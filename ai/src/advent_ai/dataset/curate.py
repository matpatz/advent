"""Turn the parsed pool audit into grouped, curated, leakage-safe splits.

Assignment is deterministic and group-level. A group links rows with the same
final URL, the same comment/whitespace/case-normalized token stream, or the same
identifier-insensitive token shape (indicative of a renamed copy). Every
derivative therefore receives the same split label.

The split manifest keeps licensing status ``unverified``. This is a local
experiment manifest, not a claim that redistribution or release is cleared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from advent_ai.lexer import lex, normalized_fingerprint


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def shape_fingerprint(tokens: Iterable[Any]) -> str:
    """Identifier-insensitive token shape; field/method names remain evidence."""
    parts: list[str] = []
    for token in tokens:
        kind = token.kind
        if kind == "ident":
            parts.append("I")
        elif kind == "field":
            parts.append("F:" + token.key)
        elif kind == "string":
            parts.append("S:" + token.key)
        elif kind == "number":
            parts.append("N")
        elif kind == "newline":
            parts.append("NL")
        else:
            parts.append(token.text)
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _stable_rank(text: str, salt: str) -> str:
    return hashlib.blake2b(f"{salt}:{text}".encode("utf-8"), digest_size=16).hexdigest()


def _uniform(text: str, salt: str) -> float:
    digest = hashlib.blake2b(f"{salt}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") / 2**64


def curate(
    audit_manifest: Path,
    output_dir: Path,
    *,
    salt: str = "advent-splits-v0",
    test_fraction: float = 0.08,
    val_fraction: float = 0.08,
    train_limit: int = 2000,
    min_quality: int = 8,
    max_train_bytes: int = 60000,
    max_eval_bytes: int = 80000,
    val_files: int = 400,
    test_files: int = 400,
    min_bindings: int = 4,
    max_train_bindings: int = 500,
    per_host_train_cap: int = 500,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    with audit_manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))

    # Content-derived groups are computed only for hash-valid, parser-accepted rows.
    eligible = [
        row for row in records
        if row.get("ok") and not row.get("hash_mismatch")
        and int(row.get("renamable_count") or 0) >= 2
    ]
    by_final_url: dict[str, list[int]] = defaultdict(list)
    by_normalized: dict[str, list[int]] = defaultdict(list)
    by_shape: dict[str, list[int]] = defaultdict(list)
    row_extras: dict[int, dict[str, str]] = {}
    for index, row in enumerate(eligible):
        source = Path(row["candidate_path"]).read_text(encoding="utf-8", errors="replace")
        tokens = lex(source)
        normalized = normalized_fingerprint(source)
        shape = shape_fingerprint(tokens)
        row_extras[index] = {"normalized_sha256": normalized, "shape_sha256": shape}
        by_normalized[normalized].append(index)
        by_shape[shape].append(index)
        final_url = (row.get("final_url") or "").strip().rstrip("/")
        if final_url:
            by_final_url[final_url].append(index)

    union = _UnionFind(len(eligible))
    for bucket in (by_final_url, by_normalized, by_shape):
        for members in bucket.values():
            for member in members[1:]:
                union.union(members[0], member)

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(eligible)):
        components[union.find(index)].append(index)
    group_of: dict[int, str] = {}
    members_by_group: dict[str, list[int]] = {}
    for members in components.values():
        key = _stable_rank("\n".join(sorted(eligible[m]["sha256_actual"] for m in members)), salt)
        members_by_group[key] = sorted(members)
        for member in members:
            group_of[member] = key

    eligible_by_index = {id(row): index for index, row in enumerate(eligible)}
    counts = Counter(group_of.values())

    # Choose the three splits for each group before any quality-based curation.
    split_for_group: dict[str, str] = {}
    for group in counts:
        value = _uniform(group, salt + ":split")
        if value < test_fraction:
            split_for_group[group] = "test"
        elif value < test_fraction + val_fraction:
            split_for_group[group] = "val"
        else:
            split_for_group[group] = "train"

    # Build the curated train pool with host round-robin and per-host budget.
    train_candidates: list[int] = []
    for index, row in enumerate(eligible):
        group = group_of[index]
        if split_for_group[group] != "train":
            continue
        quality = int(row.get("quality") or 0)
        if quality < min_quality:
            continue
        if int(row.get("bytes") or 0) > max_train_bytes:
            continue
        if not (min_bindings <= int(row.get("renamable_count") or 0) <= max_train_bindings):
            continue
        # All members of a group must stay together. Groups with many copies are
        # skipped from train (they are not representative source-diverse examples).
        if counts[group] > 3:
            continue
        train_candidates.append(index)

    by_host: dict[str, list[int]] = defaultdict(list)
    for index in train_candidates:
        by_host[eligible[index].get("host") or ""].append(index)
    for host in by_host:
        by_host[host].sort(key=lambda index: _stable_rank(eligible[index]["sha256_actual"], salt + ":train"))
    host_order = sorted(by_host, key=lambda host: (-len(by_host[host]), host))
    host_used: Counter[str] = Counter()
    selected_train: set[int] = set()
    selected_groups: set[str] = set()
    train_candidates_set = set(train_candidates)
    progress = True
    while len(selected_train) < train_limit and progress:
        progress = False
        for host in host_order:
            if len(selected_train) >= train_limit:
                break
            if host_used[host] >= per_host_train_cap:
                continue
            while by_host[host]:
                index = by_host[host].pop(0)
                group = group_of[index]
                if group in selected_groups:
                    continue
                # Keep the whole small group together, even its non-selected copies.
                group_members = [i for i in members_by_group[group] if i in train_candidates_set]
                if not group_members:
                    continue
                if len(selected_train) + len(group_members) > train_limit:
                    continue
                selected_groups.add(group)
                selected_train.update(group_members)
                host_used[host] += 1
                progress = True
                break

    # Evaluation files are capped in count and source size for CPU baselines.
    # Sampling is deterministic over eligible rows that pass a quality floor.
    eval_selected: dict[str, set[int]] = {"val": set(), "test": set()}
    for split_name, cap, max_bytes in (
        ("val", val_files, max_eval_bytes),
        ("test", test_files, max_eval_bytes),
    ):
        candidates = [
            index for index, row in enumerate(eligible)
            if split_for_group[group_of[index]] == split_name
            and int(row.get("quality") or 0) >= min_quality
            and int(row.get("bytes") or 0) <= max_bytes
            and int(row.get("renamable_count") or 0) >= min_bindings
        ]
        candidates.sort(key=lambda index: _stable_rank(eligible[index]["sha256_actual"], salt + ":" + split_name))
        chosen: set[int] = set()
        chosen_groups: set[str] = set()
        for index in candidates:
            if len(chosen) >= cap:
                break
            group = group_of[index]
            if group in chosen_groups or group in selected_groups:
                continue
            chosen_groups.add(group)
            chosen.add(index)
        eval_selected[split_name] = chosen

    out_records: list[dict[str, Any]] = []
    for row in records:
        out = {
            key: row.get(key)
            for key in (
                "collector", "file", "candidate_path", "sha256_declared", "sha256_actual",
                "source_url", "final_url", "host", "bytes", "quality", "code_lines",
                "binding_count", "renamable_count", "occurrence_count", "hops",
            )
        }
        out["license_status"] = "unverified"
        index = eligible_by_index.get(id(row))
        if index is None:
            if not row.get("ok"):
                reason = row.get("stage") or "parse-failure"
            elif row.get("hash_mismatch"):
                reason = "hash-mismatch"
            else:
                reason = "too-few-bindings"
            out.update(
                split="excluded", selected=False, group_id=None,
                reason=reason,
            )
        else:
            group = group_of[index]
            assigned = split_for_group[group]
            out.update(
                normalized_sha256=row_extras[index]["normalized_sha256"],
                shape_sha256=row_extras[index]["shape_sha256"],
                group_id=group,
                group_size=counts[group],
                assigned_split=assigned,
            )
            if index in selected_train:
                out.update(split="train", selected=True, reason="curated-train")
            elif index in eval_selected["val"]:
                out.update(split="val", selected=True, reason="heldout-val")
            elif index in eval_selected["test"]:
                out.update(split="test", selected=True, reason="heldout-test")
            elif assigned == "train":
                out.update(split="reserve", selected=False, reason="train-reserve")
            else:
                out.update(split="reserve", selected=False, reason="heldout-reserve")
        out_records.append(out)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "splits.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in out_records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    selected = [row for row in out_records if row["selected"]]

    def group_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "files": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "bytes": sum(int(row.get("bytes") or 0) for row in rows),
            "bindings": sum(int(row.get("renamable_count") or 0) for row in rows),
            "hosts": dict(Counter(row.get("host") for row in rows).most_common()),
            "quality": dict(Counter(row.get("quality") for row in rows)),
        }

    summary = {
        "salt": salt,
        "audit_rows": len(records),
        "eligible_rows": len(eligible),
        "eligible_groups": len(counts),
        "normalized_duplicate_groups": sum(1 for v in by_normalized.values() if len(v) > 1),
        "shape_duplicate_groups": sum(1 for v in by_shape.values() if len(v) > 1),
        "final_url_duplicate_groups": sum(1 for v in by_final_url.values() if len(v) > 1),
        "non_singleton_groups": sum(1 for count in counts.values() if count > 1),
        "split_counts": dict(Counter(row["split"] for row in out_records)),
        "selected": {name: group_summary([row for row in selected if row["split"] == name])
                     for name in ("train", "val", "test")},
        "param": {
            "train_limit": train_limit, "min_quality": min_quality,
            "max_train_bytes": max_train_bytes, "max_eval_bytes": max_eval_bytes,
            "val_files": val_files, "test_files": test_files,
            "min_bindings": min_bindings, "max_train_bindings": max_train_bindings,
            "per_host_train_cap": per_host_train_cap,
        },
        "license_status": "unverified; local experimentation only",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
                                               encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--salt", default="advent-splits-v0")
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--val-files", type=int, default=400)
    parser.add_argument("--test-files", type=int, default=400)
    parser.add_argument("--min-quality", type=int, default=8)
    parser.add_argument("--per-host-train-cap", type=int, default=500)
    args = parser.parse_args(argv)
    summary = curate(
        args.audit_manifest, args.out, salt=args.salt, train_limit=args.train_limit,
        val_files=args.val_files, test_files=args.test_files, min_quality=args.min_quality,
        per_host_train_cap=args.per_host_train_cap,
    )
    print(json.dumps({k: summary[k] for k in ("split_counts", "selected", "eligible_groups",
                                              "non_singleton_groups")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
