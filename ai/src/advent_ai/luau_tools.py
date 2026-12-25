"""Batched Python wrappers for the anonymize and validated-apply Lune tools.

These wrappers carry data only. Rewrites are produced inside ``Rename.apply``,
which reparses and verifies the local-binding graph before returning ``ok``.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

from advent_ai.luau_bridge import LuneBridgeError, REPO_ROOT, _lune_executable

ANONYMIZE_TOOL = REPO_ROOT / "Renamer" / "tools" / "anonymize.luau"
APPLY_TOOL = REPO_ROOT / "Renamer" / "tools" / "apply.luau"
SAFE_APPLY_TOOL = REPO_ROOT / "Renamer" / "tools" / "safe_apply.luau"


def _run_json_lines(
    tool: Path,
    arguments: Sequence[str],
    *,
    lune: str | os.PathLike[str] | None = None,
    timeout_seconds: float = 300,
    expected: int | None = None,
) -> list[dict[str, Any]]:
    if not tool.is_file():
        raise LuneBridgeError(f"Luau tool is missing: {tool}")
    try:
        completed = subprocess.run(
            [_lune_executable(lune), "run", str(tool), *arguments],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise LuneBridgeError(f"could not run {tool.name}: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise LuneBridgeError(f"{tool.name} exited {completed.returncode}: {detail[:1500]}")
    # JSON may contain literal Unicode line/paragraph separators in a source
    # string. str.splitlines() treats those as record boundaries; only '\n'
    # separates our JSONL records.
    lines = [line for line in completed.stdout.split("\n") if line.strip()]
    if expected is not None and len(lines) != expected:
        raise LuneBridgeError(f"{tool.name}: expected {expected} records, received {len(lines)}")
    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise LuneBridgeError(f"{tool.name} returned invalid JSON: {error}") from error
        if not isinstance(record, dict) or not isinstance(record.get("ok"), bool):
            raise LuneBridgeError(f"{tool.name} returned a record without boolean ok")
        records.append(record)
    return records


def anonymize_paths(
    paths: Sequence[str | os.PathLike[str]],
    *,
    batch_size: int = 8,
    timeout_seconds: float = 300,
    lune: str | os.PathLike[str] | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield anonymized-source records in path order, one bounded batch at a time."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    resolved = [str(Path(path).resolve()) for path in paths]
    for start in range(0, len(resolved), batch_size):
        chunk = resolved[start:start + batch_size]
        records = _run_json_lines(
            ANONYMIZE_TOOL, chunk, lune=lune, timeout_seconds=timeout_seconds, expected=len(chunk)
        )
        for expected_path, record in zip(chunk, records):
            if record.get("path") != expected_path:
                raise LuneBridgeError("anonymize tool returned records out of order")
            yield record


def apply_suggestion_jobs(
    jobs: Sequence[dict[str, Any]],
    *,
    timeout_seconds: float = 300,
    lune: str | os.PathLike[str] | None = None,
    jobs_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Apply jobs of ``{path, suggestions}`` through Rename.apply and return records."""
    if not jobs:
        return []
    payload = [
        {"path": str(Path(job["path"]).resolve()), "suggestions": job.get("suggestions") or {}}
        for job in jobs
    ]
    directory = Path(jobs_dir) if jobs_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".json", delete=False, dir=directory, newline="\n"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=True)
        jobs_path = handle.name
    try:
        records = _run_json_lines(
            APPLY_TOOL, [jobs_path], lune=lune, timeout_seconds=timeout_seconds, expected=len(payload)
        )
    finally:
        try:
            Path(jobs_path).unlink()
        except OSError:
            pass
    for expected_path, record in zip([job["path"] for job in payload], records):
        if record.get("path") != expected_path:
            raise LuneBridgeError("apply tool returned records out of order")
    return records


def safe_apply_suggestion_jobs(
    jobs: Sequence[dict[str, Any]],
    *,
    timeout_seconds: float = 600,
    lune: str | os.PathLike[str] | None = None,
    jobs_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Apply maps with deterministic validated conflict resolution.

    The ordinary apply tool rejects a whole map when it would change the local
    binding graph. This variant keeps a maximal validated subset and reports the
    rejected binding ids, while still using Rename.apply for every acceptance.
    """
    if not jobs:
        return []
    payload = [
        {"path": str(Path(job["path"]).resolve()), "suggestions": job.get("suggestions") or {}}
        for job in jobs
    ]
    directory = Path(jobs_dir) if jobs_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".json", delete=False, dir=directory, newline="\n"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=True)
        jobs_path = handle.name
    try:
        records = _run_json_lines(
            SAFE_APPLY_TOOL, [jobs_path], lune=lune, timeout_seconds=timeout_seconds,
            expected=len(payload),
        )
    finally:
        try:
            Path(jobs_path).unlink()
        except OSError:
            pass
    for expected_path, record in zip([job["path"] for job in payload], records):
        if record.get("path") != expected_path:
            raise LuneBridgeError("safe apply tool returned records out of order")
    return records
