"""Curate licensed Roblox service examples from the official creator docs.

The existing collected corpus is dominated by client-side scripts and contains
very few examples for many creator-facing services (for example
``DataStoreService``, ``MemoryStoreService``, ``MessagingService``,
``PolicyService``, and ``AnalyticsService``).  The Roblox creator docs repository
licenses its code samples under MIT, so those samples are a clean, attributable
supplement for this gap.

This module parses Markdown only.  It never executes a code sample.  The Lune
binding analyzer is used read-only to reject snippets that do not parse or have
no renamable local; all accepted samples are written unchanged with provenance
to their source page so they can be anonymized by the normal dataset pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

from advent_ai.dataset.curate import shape_fingerprint
from advent_ai.lexer import lex, normalized_fingerprint
from advent_ai.luau_bridge import analyze_paths

CODE_LICENSE = "MIT"
CODE_LICENSE_URL = "https://github.com/Roblox/creator-docs/blob/main/LICENSE-CODE"
DOCS_REPO_URL = "https://github.com/Roblox/creator-docs"
API_DUMP_URL = (
    "https://raw.githubusercontent.com/MaximumADHD/Roblox-Client-Tracker/"
    "roblox/API-Dump.txt"
)
GUIDE_BASE_URL = "https://create.roblox.com/docs/en-us"
CLASS_DOC_BASE_URL = "https://create.roblox.com/docs/reference/engine/classes"

# The MIT notice shipped with the Roblox creator-docs repository.  It is kept
# here so the local sample pack remains self-describing if the docs checkout is
# removed later; ``copy_license`` uses the checkout's file when available.
MIT_LICENSE_TEXT = """Copyright (c) 2023 Roblox Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

_SERVICE_CALL_RE = re.compile(
    r"\b(?:GetService|FindService)\s*\(\s*([\"'])([A-Za-z_][A-Za-z0-9_]*)\1\s*\)"
)
_SERVICE_ALIAS_RE = re.compile(
    r"\blocal\s+([A-Za-z_]\w*)\s*(?::[^=\n]+)?=\s*"
    r"(?:game|workspace\.Parent)\s*[:.]\s*(?:GetService|FindService)\s*"
    r"\(\s*([\"'])([A-Za-z_]\w*)\2\s*\)(?![ \t]*[.:])"
)
_GET_SERVICE_CALL_RE = re.compile(
    r"\b(?:GetService|FindService)\s*\(\s*([\"'])([A-Za-z_]\w*)\1\s*\)"
)
_MEMBER_AFTER_CALL_RE = re.compile(r"[ \t]*([:.])\s*([A-Za-z_]\w*)")
_CONNECT_AFTER_MEMBER_RE = re.compile(
    r"\s*[:.]\s*(?:Connect|Once|Wait|ConnectParallel)\s*\("
)
_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_FENCE_RE = re.compile(
    r"^[ \t]{0,3}```([^\n`]*)\n(.*?)^[ \t]{0,3}```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_SERVICE_TAG_RE = re.compile(r"^[ \t]*-[ \t]*Service[ \t]*$", re.MULTILINE)


class ServiceCurationError(ValueError):
    """Raised when the curation inputs or split settings are invalid."""


def service_names_in(code: str) -> list[str]:
    """Return service names passed directly to GetService/FindService."""
    return sorted({match.group(2) for match in _SERVICE_CALL_RE.finditer(code)})


def _strip_luau_comments(source: str) -> str:
    """Blank comments while preserving strings, newlines, and character offsets."""
    result = list(source)
    i = 0
    n = len(source)
    while i < n:
        char = source[i]
        if char in "\"'":
            quote = char
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                elif source[i] == quote:
                    i += 1
                    break
                elif source[i] == "\n":
                    break
                else:
                    i += 1
            continue
        if char == "`":
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                elif source[i] == "`":
                    i += 1
                    break
                else:
                    i += 1
            continue
        if char == "[":
            opening = re.match(r"\[(=*)\[", source[i:])
            if opening:
                close = "]" + opening.group(1) + "]"
                end = source.find(close, i + len(opening.group(0)))
                i = n if end < 0 else end + len(close)
                continue
        if source.startswith("--", i):
            opening = re.match(r"\[(=*)\[", source[i + 2:])
            if opening:
                close = "]" + opening.group(1) + "]"
                end = source.find(close, i + 2 + len(opening.group(0)))
                end = n if end < 0 else end + len(close)
            else:
                newline = source.find("\n", i + 2)
                end = n if newline < 0 else newline
            for offset in range(i, end):
                if result[offset] not in "\r\n":
                    result[offset] = " "
            i = end
            continue
        i += 1
    return "".join(result)


def load_api_signatures(api_dump_path: Path) -> dict[str, dict[str, set[str]]]:
    """Read public member names from a Roblox Full-API-Dump text file.

    Callbacks are grouped with properties.  Deprecated members are retained for
    classification because real docs examples still use some of them; security,
    hidden, and non-scriptable members are ignored.
    """
    signatures: dict[str, dict[str, set[str]]] = {}
    current: str | None = None
    for line in api_dump_path.read_text(encoding="utf-8", errors="replace").splitlines():
        class_match = re.match(r"Class (\w+) :", line)
        if class_match:
            current = class_match.group(1)
            continue
        if current is None:
            continue
        member_match = re.match(
            r"\t(Property|Callback|Event|Function) (\w+)[.:](\w+)", line
        )
        if member_match is None or member_match.group(2) != current:
            continue
        if "🔒" in line or "[NotScriptable]" in line or "[Hidden]" in line:
            continue
        kind, member_class, name = member_match.groups()
        entry = signatures.setdefault(
            current, {"properties": set(), "events": set(), "methods": set()}
        )
        if kind in {"Property", "Callback"}:
            entry["properties"].add(name)
        elif kind == "Event":
            entry["events"].add(name)
        else:
            entry["methods"].add(name)
    return signatures


def service_member_usage(
    code: str,
    member_signatures: dict[str, dict[str, set[str]]] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Extract direct service member use from a code block.

    This is deliberately lexical (not a second semantic analyzer): it follows
    ``local Alias = game:GetService("Service")`` aliases and direct
    ``game:GetService("Service").Member`` / ``:Member`` expressions.  It records
    connected events (``.Event:Connect/Once/Wait``), property reads/writes and
    methods.  Services without a direct member use are omitted.  The caller
    still has the Lune-parsed sample and full source for authoritative checks.
    """
    cleaned = _strip_luau_comments(code)
    found: dict[str, dict[str, set[str]]] = {}

    def bucket(service: str) -> dict[str, set[str]]:
        return found.setdefault(
            service,
            {"properties": set(), "connected_events": set(), "methods": set()},
        )

    def record(service: str, separator: str, name: str, after: str) -> None:
        target = bucket(service)
        known = (
            member_signatures.get(service)
            if member_signatures is not None
            else None
        )
        if known is not None:
            if name in known["properties"]:
                target["properties"].add(name)
                return
            if name in known["events"]:
                if separator == "." and _CONNECT_AFTER_MEMBER_RE.match(after):
                    target["connected_events"].add(name)
                return
            if name in known["methods"]:
                target["methods"].add(name)
                return
        if (
            separator == "."
            and name[:1].isupper()
            and _CONNECT_AFTER_MEMBER_RE.match(after)
        ):
            target["connected_events"].add(name)
        elif after.lstrip().startswith("("):
            target["methods"].add(name)
        elif name[:1].isupper():
            target["properties"].add(name)
        else:
            target["methods"].add(name)

    for alias in _SERVICE_ALIAS_RE.finditer(cleaned):
        variable = alias.group(1)
        service = alias.group(3)
        tail = cleaned[alias.end():]
        occurrence = re.compile(
            r"(?<![\w.])" + re.escape(variable) + r"\s*([:.])\s*([A-Za-z_]\w*)"
        )
        for match in occurrence.finditer(tail):
            record(
                service,
                match.group(1),
                match.group(2),
                tail[match.end():],
            )

    for call in _GET_SERVICE_CALL_RE.finditer(cleaned):
        service = call.group(2)
        after_call = cleaned[call.end():]
        member = _MEMBER_AFTER_CALL_RE.match(after_call)
        if member is None:
            continue
        record(
            service,
            member.group(1),
            member.group(2),
            after_call[member.end():],
        )

    result: dict[str, dict[str, list[str]]] = {}
    for service, members in found.items():
        if not any(members.values()):
            continue
        result[service] = {
            "properties": sorted(members["properties"]),
            "connected_events": sorted(members["connected_events"]),
            "methods": sorted(members["methods"]),
        }
    return result


def extract_lua_blocks(
    text: str,
    *,
    source_kind: str,
    source_file: str,
    source_url: str,
    service_class: str | None = None,
    doc_title: str | None = None,
) -> list[dict[str, Any]]:
    """Extract fenced Lua/Luau blocks with their Markdown heading context.

    Labels such as ``lua title="Server script"`` are accepted.  The first
    heading in a page is the document title; the nearest preceding heading is
    the section name.
    """
    headings = [
        (match.start(), match.group(2).strip()) for match in _HEADING_RE.finditer(text)
    ]
    blocks: list[dict[str, Any]] = []
    for fence in _FENCE_RE.finditer(text):
        label = fence.group(1).strip()
        if not label:
            continue
        language = label.split(None, 1)[0].lower()
        if language not in {"lua", "luau"}:
            continue
        code = fence.group(2).rstrip() + "\n"
        preceding = [heading for heading in headings if heading[0] < fence.start()]
        title = doc_title or (preceding[0][1] if preceding else Path(source_file).stem)
        section = preceding[-1][1] if preceding else title
        blocks.append(
            {
                "source_kind": source_kind,
                "source_file": source_file,
                "source_url": source_url,
                "service_class": service_class,
                "doc_title": title,
                "section": section,
                "code": code,
            }
        )
    return blocks


def _guide_source_url(relative_file: str) -> str:
    path = PurePosixPath(relative_file).with_suffix("")
    if path.name == "index":
        path = path.parent
    return f"{GUIDE_BASE_URL}/{path.as_posix()}.md"


def _class_has_service_tag(text: str) -> bool:
    """Check the API reference frontmatter for the Service tag, when present."""
    if not text.startswith("---\n"):
        return True
    end = text.find("\n---\n", 4)
    if end < 0:
        return True
    return bool(_SERVICE_TAG_RE.search(text[4:end]))


def collect_markdown_candidates(
    docs_root: Path | None,
    class_docs_dir: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read Markdown sources and return service-call candidates before parsing."""
    candidates: list[dict[str, Any]] = []
    stats = {"class_blocks": 0, "guide_blocks": 0, "blocks_with_service_call": 0}

    if class_docs_dir is not None:
        for path in sorted(class_docs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if not _class_has_service_tag(text):
                continue
            blocks = extract_lua_blocks(
                text,
                source_kind="class_docs",
                source_file=path.name,
                source_url=f"{CLASS_DOC_BASE_URL}/{path.stem}.md",
                service_class=path.stem,
                doc_title=path.stem,
            )
            stats["class_blocks"] += len(blocks)
            for block in blocks:
                names = service_names_in(block["code"])
                if names:
                    block["services"] = names
                    candidates.append(block)

    if docs_root is not None:
        for path in sorted(docs_root.rglob("*.md")):
            relative = path.relative_to(docs_root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            blocks = extract_lua_blocks(
                text,
                source_kind="guide_docs",
                source_file=relative,
                source_url=_guide_source_url(relative),
            )
            stats["guide_blocks"] += len(blocks)
            for block in blocks:
                names = service_names_in(block["code"])
                if names:
                    block["services"] = names
                    candidates.append(block)

    stats["blocks_with_service_call"] = len(candidates)
    return candidates, stats


def _stable_unit_hash(value: str, salt: str) -> float:
    digest = hashlib.blake2b(f"{salt}:{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") / 2**64


def assign_group_splits(
    records: Sequence[dict[str, Any]],
    *,
    salt: str,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, str]:
    """Assign whole shape-fingerprint groups to train/val/test deterministically."""
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ServiceCurationError("split fractions must be non-negative and sum to less than 1")
    groups = sorted({record["shape_sha256"] for record in records})
    assignments: dict[str, str] = {}
    for group in groups:
        value = _stable_unit_hash(group, salt)
        if value < test_fraction:
            assignments[group] = "test"
        elif value < test_fraction + val_fraction:
            assignments[group] = "val"
        else:
            assignments[group] = "train"
    return assignments


def ensure_service_train_coverage(
    records: Sequence[dict[str, Any]],
    assignments: dict[str, str],
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Move one held-out group into train for any service absent from train.

    Small services can otherwise lose all their examples to the validation/test
    hashes.  The move is deterministic: it prefers a group with the fewest
    overall samples, then the lexicographically smallest group hash.  The move
    still applies to an entire shape group, so no group crosses splits.
    """
    adjusted = dict(assignments)
    records_for_service: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_sizes = Counter(record["shape_sha256"] for record in records)
    for record in records:
        for service in record["services"]:
            records_for_service[service].append(record)

    rescues: list[dict[str, str]] = []
    for service in sorted(records_for_service):
        service_records = records_for_service[service]
        if any(adjusted[record["shape_sha256"]] == "train" for record in service_records):
            continue
        heldout_groups = {
            record["shape_sha256"]
            for record in service_records
            if adjusted[record["shape_sha256"]] != "train"
        }
        if not heldout_groups:
            continue
        chosen = min(heldout_groups, key=lambda group: (group_sizes[group], group))
        previous = adjusted[chosen]
        adjusted[chosen] = "train"
        rescues.append(
            {
                "service": service,
                "group_id": chosen[:16],
                "previous_split": previous,
            }
        )
    return adjusted, rescues


def build_service_samples(
    docs_root: Path | None,
    class_docs_dir: Path | None,
    output_dir: Path,
    *,
    salt: str = "advent-service-samples-v1",
    val_fraction: float = 0.10,
    test_fraction: float = 0.10,
    min_renamable: int = 1,
    min_code_chars: int = 80,
    max_code_bytes: int = 12000,
    batch_size: int = 32,
    timeout_seconds: float = 120,
    docs_commit: str | None = None,
    docs_repo: str = DOCS_REPO_URL,
    api_dump: Path | None = None,
    analyzer: Callable[..., list[dict[str, Any]]] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build the service-sample pack and a windows-compatible split manifest.

    The returned dictionary is also written to ``output_dir/summary.json``.
    The analyzer callable is injectable for tests; production uses
    :func:`advent_ai.luau_bridge.analyze_paths`.
    """
    if docs_root is None and class_docs_dir is None:
        raise ServiceCurationError("at least one of docs_root or class_docs_dir is required")
    if min_renamable < 0 or min_code_chars < 0 or max_code_bytes < min_code_chars:
        raise ServiceCurationError("invalid sample size or renamable threshold")
    if analyzer is None:
        analyze = analyze_paths
    else:
        analyze = analyzer
    report = log or (lambda _message: None)
    member_signatures = load_api_signatures(api_dump) if api_dump is not None else None

    raw, stats = collect_markdown_candidates(docs_root, class_docs_dir)
    unique: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    for candidate in raw:
        normalized = normalized_fingerprint(candidate["code"])
        if normalized in unique:
            duplicate_count += 1
            canonical = unique[normalized]
            other = {
                "source_kind": candidate["source_kind"],
                "source_file": candidate["source_file"],
                "source_url": candidate["source_url"],
                "doc_title": candidate["doc_title"],
                "section": candidate["section"],
            }
            if other not in canonical["also_at"]:
                canonical["also_at"].append(other)
            continue
        record = dict(candidate)
        record.update(
            id="svc_" + normalized[:16],
            sha256=hashlib.sha256(candidate["code"].encode("utf-8")).hexdigest(),
            normalized_sha256=normalized,
            shape_sha256=shape_fingerprint(lex(candidate["code"])),
            also_at=[],
            license=CODE_LICENSE,
            license_url=CODE_LICENSE_URL,
        )
        if docs_commit:
            record["docs_commit"] = docs_commit
        unique[normalized] = record

    candidates = list(unique.values())
    if not candidates:
        raise ServiceCurationError("no service-call Lua blocks were found in the Markdown inputs")
    report(f"read {len(raw)} service-call blocks; {len(candidates)} unique after normalization")

    with tempfile.TemporaryDirectory(prefix="advent-service-curation-") as temp:
        temp_dir = Path(temp)
        paths: list[str] = []
        for candidate in candidates:
            path = temp_dir / f"{candidate['id']}.luau"
            path.write_text(candidate["code"], encoding="utf-8", newline="\n")
            paths.append(str(path))
        analysis_records = analyze(
            paths, batch_size=batch_size, timeout_seconds=timeout_seconds
        )
    if len(analysis_records) != len(candidates):
        raise ServiceCurationError(
            f"analyzer returned {len(analysis_records)} records for {len(candidates)} samples"
        )

    rejected: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    for candidate, analyzed in zip(candidates, analysis_records):
        code = candidate["code"]
        if len(code) < min_code_chars:
            rejected["too_short"] += 1
            continue
        if len(code.encode("utf-8")) > max_code_bytes:
            rejected["too_long"] += 1
            continue
        if not analyzed.get("ok"):
            rejected["parse_or_analyze_error"] += 1
            continue
        bindings = analyzed.get("analysis", {}).get("bindings", [])
        renamable = sum(1 for binding in bindings if binding.get("renamable"))
        if renamable < min_renamable:
            rejected["too_few_renamable"] += 1
            continue
        candidate["binding_count"] = len(bindings)
        candidate["renamable_count"] = renamable
        candidate["bytes"] = len(code.encode("utf-8"))
        candidate["chars"] = len(code)
        members = service_member_usage(code, member_signatures)
        candidate["service_members"] = members
        candidate["has_service_member"] = bool(members)
        candidate["has_service_property"] = any(
            entry["properties"] for entry in members.values()
        )
        candidate["has_event_connection"] = any(
            entry["connected_events"] for entry in members.values()
        )
        accepted.append(candidate)

    if not accepted:
        raise ServiceCurationError("every candidate was rejected by size or parser checks")

    split_for_group = assign_group_splits(
        accepted,
        salt=salt,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )
    split_for_group, train_rescues = ensure_service_train_coverage(
        accepted, split_for_group
    )
    samples_dir = output_dir / "samples"
    if samples_dir.exists():
        # Only replace files owned by this pack; never leave stale sample ids.
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for candidate in accepted:
        split = split_for_group[candidate["shape_sha256"]]
        sample_path = (samples_dir / f"{candidate['id']}.luau").resolve()
        sample_path.write_text(candidate["code"], encoding="utf-8", newline="\n")
        metadata = {
            key: value
            for key, value in candidate.items()
            if key not in {"code"}
        }
        metadata["code_path"] = f"samples/{candidate['id']}.luau"
        metadata["split"] = split
        metadata["group_id"] = candidate["shape_sha256"][:16]
        sample_rows.append(metadata)

        split_row = {
            **metadata,
            "candidate_path": str(sample_path),
            "sha256_actual": candidate["sha256"],
            "selected": True,
            "assigned_split": split,
            "license_status": "MIT (Roblox creator-docs code samples)",
        }
        split_rows.append(split_row)

    # Write the licence before the manifests so the pack is self-describing.
    license_source = None
    if docs_root is not None:
        possible = docs_root.parents[1] / "LICENSE-CODE"
        if possible.is_file():
            license_source = possible
    if license_source is not None:
        license_text = license_source.read_text(encoding="utf-8")
    else:
        license_text = MIT_LICENSE_TEXT
    (output_dir / "LICENSE-CODE").write_text(license_text, encoding="utf-8", newline="\n")

    with (output_dir / "samples.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in sample_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    with (output_dir / "splits.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in split_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    service_counts: dict[str, dict[str, Any]] = {}
    split_counts = Counter(row["split"] for row in sample_rows)
    source_counts = Counter(row["source_kind"] for row in sample_rows)
    for service in sorted({service for row in sample_rows for service in row["services"]}):
        per_split = Counter(
            row["split"] for row in sample_rows if service in row["services"]
        )
        service_counts[service] = {
            "total": sum(per_split.values()),
            "train": per_split.get("train", 0),
            "val": per_split.get("val", 0),
            "test": per_split.get("test", 0),
            "samples_with_property": 0,
            "samples_with_connection": 0,
            "properties": [],
            "connected_events": [],
        }

    property_usage: Counter[str] = Counter()
    connected_event_usage: Counter[str] = Counter()
    service_properties: dict[str, set[str]] = defaultdict(set)
    service_connections: dict[str, set[str]] = defaultdict(set)
    member_sample_count = property_sample_count = connection_sample_count = 0
    both_sample_count = 0
    for row in sample_rows:
        if row["has_service_member"]:
            member_sample_count += 1
        if row["has_service_property"]:
            property_sample_count += 1
        if row["has_event_connection"]:
            connection_sample_count += 1
        if row["has_service_property"] and row["has_event_connection"]:
            both_sample_count += 1
        for service, members in row["service_members"].items():
            if members["properties"]:
                service_counts[service]["samples_with_property"] += 1
                service_properties[service].update(members["properties"])
                for name in members["properties"]:
                    property_usage[f"{service}.{name}"] += 1
            if members["connected_events"]:
                service_counts[service]["samples_with_connection"] += 1
                service_connections[service].update(members["connected_events"])
                for name in members["connected_events"]:
                    connected_event_usage[f"{service}.{name}"] += 1
    for service in service_counts:
        service_counts[service]["properties"] = sorted(service_properties[service])
        service_counts[service]["connected_events"] = sorted(service_connections[service])

    summary: dict[str, Any] = {
        "format": "advent-service-samples-v1",
        "license": {
            "code": CODE_LICENSE,
            "code_url": CODE_LICENSE_URL,
            "note": "Only code samples are included; documentation prose is CC-BY-4.0 and is not redistributed.",
        },
        "provenance": {
            "docs_repo": docs_repo,
            "docs_commit": docs_commit,
            "class_docs_source": (
                "https://create.roblox.com/docs/reference/engine/classes/<Service>.md"
                if class_docs_dir is not None else None
            ),
            "docs_root_name": docs_root.name if docs_root is not None else None,
            "class_docs_dir_name": (
                class_docs_dir.name if class_docs_dir is not None else None
            ),
            "api_dump_source": API_DUMP_URL if api_dump is not None else None,
            "api_dump_sha256": (
                hashlib.sha256(api_dump.read_bytes()).hexdigest()
                if api_dump is not None else None
            ),
        },
        "parameters": {
            "salt": salt,
            "val_fraction": val_fraction,
            "test_fraction": test_fraction,
            "min_renamable": min_renamable,
            "min_code_chars": min_code_chars,
            "max_code_bytes": max_code_bytes,
            "batch_size": batch_size,
        },
        "counts": {
            **stats,
            "normalized_duplicates": duplicate_count,
            "unique_candidates": len(candidates),
            "accepted": len(sample_rows),
            "rejected": dict(rejected),
            "distinct_services": len(service_counts),
            "by_split": {
                "train": split_counts.get("train", 0),
                "val": split_counts.get("val", 0),
                "test": split_counts.get("test", 0),
            },
            "by_source_kind": dict(source_counts),
            "renamable_bindings": sum(row["renamable_count"] for row in sample_rows),
            "bindings": sum(row["binding_count"] for row in sample_rows),
        },
        "train_coverage_rescues": train_rescues,
        "services": service_counts,
        "member_usage": {
            "samples_with_service_member": member_sample_count,
            "samples_with_property_access": property_sample_count,
            "samples_with_event_connection": connection_sample_count,
            "samples_with_property_and_connection": both_sample_count,
            "property_usage": dict(sorted(property_usage.items())),
            "connected_event_usage": dict(sorted(connected_event_usage.items())),
        },
        "outputs": {
            "samples": "samples/",
            "samples_jsonl": "samples.jsonl",
            "splits_jsonl": "splits.jsonl",
            "license": "LICENSE-CODE",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    report(f"accepted {len(sample_rows)} samples, {len(service_counts)} services, splits {dict(split_counts)}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-root", type=Path, default=None,
                        help="creator-docs/content/en-us Markdown checkout")
    parser.add_argument("--class-docs", type=Path, default=None,
                        help="directory of downloaded API reference <Service>.md pages")
    parser.add_argument("--api-dump", type=Path, default=None,
                        help="Roblox Full-API-Dump text used for member classification")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--salt", default="advent-service-samples-v1")
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--min-renamable", type=int, default=1)
    parser.add_argument("--min-code-chars", type=int, default=80)
    parser.add_argument("--max-code-bytes", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout-seconds", type=float, default=120)
    parser.add_argument("--docs-commit", default=None)
    args = parser.parse_args(argv)
    summary = build_service_samples(
        args.docs_root,
        args.class_docs,
        args.out,
        salt=args.salt,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        min_renamable=args.min_renamable,
        min_code_chars=args.min_code_chars,
        max_code_bytes=args.max_code_bytes,
        batch_size=args.batch_size,
        timeout_seconds=args.timeout_seconds,
        docs_commit=args.docs_commit,
        api_dump=args.api_dump,
        log=print,
    )
    print(json.dumps({"counts": summary["counts"], "outputs": summary["outputs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
