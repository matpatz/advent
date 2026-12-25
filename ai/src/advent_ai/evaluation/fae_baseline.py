"""Evaluate the released Fae-1 inference binary as a read-only CPU baseline.

Fae-1's license permits running it and using its output but forbids training,
distilling, or building derivative models from it. This module only sends
anonymized held-out scripts to the unmodified binary, records aggregate
accuracy, and discards the generated source. Nothing from Fae is written to a
training set or used as a teacher.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from advent_ai.evaluation.metrics import is_informative_name


def load_cache(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _health(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.read().decode("utf-8", "replace").strip() == "ok"
    except Exception:
        return False


def _wait_for_server(port: int, process: subprocess.Popen[Any], timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Fae server exited early with code {process.returncode}")
        if _health(port):
            return
        time.sleep(0.5)
    raise RuntimeError(f"Fae server did not become healthy at port {port} within {timeout}s")


def _rename(port: int, source: str, *, min_confidence: float, beam: int, timeout: float = 240) -> dict[str, Any]:
    url = (f"http://127.0.0.1:{port}/rename?format=json"
           f"&min_confidence={min_confidence}&beam={beam}")
    request = urllib.request.Request(
        url, data=source.encode("utf-8"), method="POST",
        headers={"Content-Type": "text/plain", "Expect": ""},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def evaluate(
    fae_dir: Path,
    cache_path: Path,
    output_dir: Path,
    *,
    limit: int = 120,
    port: int = 9077,
    confidences: Sequence[float] = (0.0, 0.9),
    beam: int = 5,
) -> dict[str, Any]:
    records = [record for record in load_cache(cache_path) if record.get("ok")]
    records.sort(key=lambda record: Path(record["path"]).name)
    if limit:
        records = records[:limit]
    if not records:
        raise ValueError("no cached ok records to evaluate")
    output_dir.mkdir(parents=True, exist_ok=True)
    fae_exe = fae_dir / "fae.exe"
    model_path = fae_dir / "fae-1.snm"
    if not fae_exe.is_file() or not model_path.is_file():
        raise FileNotFoundError("fae.exe or fae-1.snm missing")

    started_process = None
    stderr_handle = None
    if not _health(port):
        stderr_handle = (output_dir / "fae-server.stderr.log").open("w", encoding="utf-8")
        started_process = subprocess.Popen(
            [str(fae_exe), "serve", "--model", str(model_path), "--device", "cpu", "--port", str(port)],
            cwd=fae_dir, stdout=subprocess.DEVNULL, stderr=stderr_handle,
        )
        _wait_for_server(port, started_process)
    else:
        stderr_handle = None

    summary: dict[str, Any] = {
        "baseline": "fae-1", "weights": "fae-1.snm", "device": "cpu", "beam": beam,
        "files": len(records), "sample_paths": [record["path"] for record in records],
        "license_note": "Fae Non-Commercial License: baseline evaluation only; outputs discarded, not training data",
        "settings": {},
    }
    try:
        for confidence in confidences:
            name = f"min_confidence_{confidence:g}"
            counts = Counter()
            errors: list[dict[str, str]] = []
            per_file: list[dict[str, Any]] = []
            started = time.time()
            for index, record in enumerate(records):
                mappings = [m for m in record["mappings"] if m.get("placeholder")]
                try:
                    result = _rename(port, record["source"], min_confidence=confidence, beam=beam)
                except Exception as error:
                    errors.append({"path": record["path"], "error": str(error)[:500]})
                    counts["failed_files"] += 1
                    counts["targets"] += len(mappings)
                    continue
                locals_by_original = {item.get("original"): item for item in result.get("locals", [])}
                file_exact = 0
                for mapping in mappings:
                    counts["targets"] += 1
                    item = locals_by_original.get(mapping["placeholder"])
                    prediction = item.get("renamed") if item else mapping["placeholder"]
                    prediction = prediction or mapping["placeholder"]
                    counts["renamed"] += prediction != mapping["placeholder"]
                    if prediction == mapping["original"]:
                        counts["exact"] += 1
                        file_exact += 1
                    if is_informative_name(mapping["original"]):
                        counts["informative_targets"] += 1
                        if prediction == mapping["original"]:
                            counts["informative_exact"] += 1
                    if prediction.lower() == mapping["original"].lower():
                        counts["casefold_exact"] += 1
                    candidates = item.get("candidates", []) if item else []
                    if any(c.get("name") == mapping["original"] for c in candidates[:5]):
                        counts["top5_exact"] += 1
                    counts["candidates_available"] += bool(candidates)
                per_file.append({"path": record["path"], "targets": len(mappings), "exact": file_exact})
                if (index + 1) % 10 == 0:
                    print(f"fae conf={confidence:g}: {index+1}/{len(records)} files "
                          f"exact={counts['exact']}/{counts['targets']} {time.time()-started:.1f}s",
                          flush=True)
            targets = max(1, counts["targets"])
            summary["settings"][name] = {
                "min_confidence": confidence,
                "targets": counts["targets"], "exact": counts["exact"],
                "exact_accuracy": counts["exact"] / targets,
                "informative_targets": counts["informative_targets"],
                "informative_exact": counts["informative_exact"],
                "informative_exact_accuracy": counts["informative_exact"]
                / max(1, counts["informative_targets"]),
                "casefold_exact_accuracy": counts["casefold_exact"] / targets,
                "top5_exact_accuracy": counts["top5_exact"] / targets,
                "renamed_rate": counts["renamed"] / targets,
                "candidates_available_rate": counts["candidates_available"] / targets,
                "failed_files": counts["failed_files"],
                "seconds": round(time.time() - started, 2),
                "seconds_per_file": round((time.time() - started) / len(records), 3),
                "errors": errors[:20],
                "per_file": per_file,
            }
            print(json.dumps({k: v for k, v in summary["settings"][name].items()
                              if k not in ("per_file", "errors")}, indent=2), flush=True)
    finally:
        if started_process is not None:
            started_process.terminate()
            try:
                started_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                started_process.kill()
        if stderr_handle is not None:
            stderr_handle.close()
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fae-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/dataset-v0/cache/test.jsonl.gz"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/eval/fae1"))
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--port", type=int, default=9077)
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--confidences", type=float, nargs="+", default=[0.0, 0.9])
    args = parser.parse_args(argv)
    evaluate(args.fae_dir, args.cache, args.out, limit=args.limit, port=args.port,
             confidences=args.confidences, beam=args.beam)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
