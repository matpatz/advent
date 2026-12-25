"""Small subprocess bridge from Python to the Luau binding analyzer.

The parser and scope-aware rewrite stay in Luau. This module only asks the
``describe.luau`` tool for serialized binding data and returns plain Python
dictionaries. It never executes corpus files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
DESCRIBE_TOOL = REPO_ROOT / "Renamer" / "tools" / "describe.luau"


class LuneBridgeError(RuntimeError):
    """The bridge could not get a valid response from the Luau tool."""


def _lune_executable(lune: str | os.PathLike[str] | None) -> str:
    if lune is not None:
        return os.fspath(lune)
    configured = os.environ.get("ADVENT_LUNE")
    if configured:
        return configured
    found = shutil.which("lune")
    if not found:
        raise LuneBridgeError("Lune was not found. Install it or set ADVENT_LUNE.")
    return found


def analyze_paths(
    paths: Sequence[str | os.PathLike[str]],
    *,
    lune: str | os.PathLike[str] | None = None,
    batch_size: int = 64,
    timeout_seconds: float = 120,
) -> list[dict[str, Any]]:
    """Return one analysis record per path, in the same order.

    Each record is either ``{"ok": True, "path": ..., "analysis": ...}`` or an
    error record with a ``stage`` and ``error`` message. Invalid Luau is data,
    not a bridge failure. A failed Lune process or malformed response raises
    :class:`LuneBridgeError`.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not DESCRIBE_TOOL.is_file():
        raise LuneBridgeError(f"binding tool is missing: {DESCRIBE_TOOL}")

    executable = _lune_executable(lune)
    # Lune runs with the repository root as its working directory. Resolve here
    # so a relative path is interpreted relative to the caller, not to that cwd.
    arguments = [str(Path(path).resolve()) for path in paths]
    records: list[dict[str, Any]] = []

    for start in range(0, len(arguments), batch_size):
        chunk = arguments[start : start + batch_size]
        try:
            completed = subprocess.run(
                [executable, "run", str(DESCRIBE_TOOL), *chunk],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise LuneBridgeError(f"could not run Lune: {error}") from error

        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise LuneBridgeError(f"Lune binding tool exited {completed.returncode}: {detail[:1000]}")

        # Only newline separates records. JSON strings can contain other
        # Unicode characters (e.g. U+2028) that str.splitlines() would split.
        lines = [line for line in completed.stdout.split("\n") if line.strip()]
        if len(lines) != len(chunk):
            raise LuneBridgeError(
                f"expected {len(chunk)} JSON records from Lune, received {len(lines)}"
            )
        for expected_path, line in zip(chunk, lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise LuneBridgeError(f"invalid JSON from Lune: {error}") from error
            if not isinstance(record, dict) or "ok" not in record:
                raise LuneBridgeError("Lune returned a record without an 'ok' field")
            if not isinstance(record.get("ok"), bool):
                raise LuneBridgeError("Lune returned a non-boolean 'ok' field")
            if record.get("path") != expected_path:
                raise LuneBridgeError("Lune returned records out of order")
            if record["ok"] and not isinstance(record.get("analysis"), dict):
                raise LuneBridgeError("successful Lune record has no analysis object")
            records.append(record)

    return records
