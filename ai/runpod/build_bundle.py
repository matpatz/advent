"""Build the self-contained RunPod upload zip from local, git-ignored inputs."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    out = args.out or repo / "artifacts" / "runpod" / "advent-lora-runpod.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / "advent-lora-runpod"
    if stage.exists():
        shutil.rmtree(stage)

    def copy(relative_source: Path, relative_dest: str) -> None:
        destination = stage / relative_dest
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(relative_source, destination)

    for name in ("README.md", "requirements.txt", "setup.sh", "run_smoke.sh",
                 "sft_common.py", "export_sft.py", "train_qlora.py", "predict_qlora.py",
                 "qwen_tokenizer.json", "NOTICE.md"):
        copy(here / name, name)

    # Minimal pure-Python parts of advent_ai needed for the lexer and raw metrics.
    package = repo / "ai" / "src" / "advent_ai"
    for relative in ("__init__.py", "lexer.py", "naming.py", "evaluation/__init__.py",
                     "evaluation/metrics.py"):
        copy(package / relative, f"advent_ai/{relative}")

    for split in ("train", "val", "test"):
        source = repo / "data" / "dataset-v1" / "cache" / f"{split}.jsonl.gz"
        if not source.is_file():
            raise SystemExit(f"missing local cache: {source}")
        copy(source, f"data/cache/{split}.jsonl.gz")

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                archive.write(path, Path("advent-lora-runpod") / path.relative_to(stage))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"staging copy {stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
