#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python - <<'PY'
import torch
assert torch.cuda.is_available(), "No CUDA GPU. Pick a GPU Pod, not a CPU Pod."
assert tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 3), \
    "Use a PyTorch 2.4+ Pod template (bitsandbytes requires torch >= 2.3)."
print("torch", torch.__version__, "CUDA", torch.version.cuda)
print("GPU", torch.cuda.get_device_name(0),
      "VRAM GB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
PY

python -m pip install --no-cache-dir -r requirements.txt

if [ ! -f data/sft/stats.json ]; then
  python export_sft.py
else
  echo "data/sft already exists; delete data/sft to rebuild it."
fi

echo
echo "Next: bash run_smoke.sh"
