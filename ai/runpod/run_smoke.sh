#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# 20 optimizer steps check the full pipeline. It is not a quality result.
python train_qlora.py --max-steps 20 --output-dir out/smoke
python predict_qlora.py --adapter out/smoke --limit 5 --sort-by-size \
  --output-dir out/eval-smoke
