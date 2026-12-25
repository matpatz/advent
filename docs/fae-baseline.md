# Fae-1: license review and local baseline

Reviewed local release: `<path-to-fae-1>` (README,
USAGE, ARCHITECTURE, LICENSE, weights header/inspection script).

## License decision

Fae-1 is **not** an open-source training asset. Its `LICENSE` is "Fae-1
Non-Commercial License", all rights reserved. It permits non-commercial use of
the weights/program and the renamed scripts, and inspection for study, but
forbids without prior written permission:

- commercial use or offering as part of a product/service;
- redistributing, sublicensing, selling, or hosting the materials;
- modifying, fine-tuning, distilling, quantizing for release, or otherwise
  building a derivative model;
- using the materials **or their output** to train another model.

Decision for Advent v0: use the unmodified `fae.exe` with its weights only as a
local, read-only name-recovery baseline on held-out scripts. Do not copy the
weights or inference program into the repository, do not fine-tune or distill
from it, and do not train on its output. Any future commercial use, fine-tune,
distillation, or redistribution needs written permission from the Fae authors
and a separate provenance review.

## Setting

- CPU (`--device cpu`), local `fae.exe serve` on port 9077, beam 5.
- Deterministic subset: the first 120 parse-valid test split scripts sorted by
  candidate file name; the exact path list is in the ignored
  `artifacts/eval/fae1/summary.json`.
- Input is Advent's binding-aware anonymization of each file, sent as the raw
  script body to `POST /rename?format=json`. Placeholders are unique, so each
  Fae `locals[].original` maps to exactly one Advent binding id.
- 8,824 renamable bindings across 120 files. 0 Fae request failures.
- Only aggregate metrics are retained; generated scripts are not written to
  disk or reused. The small per-target examples used below are model
  predictions, written by Advent's own inference, not Fae output.

Reproduce with:

```powershell
$env:PYTHONPATH = "ai/src"
python -m advent_ai.evaluation.fae_baseline `
  --fae-dir <path-to-fae-1> `
  --cache data/dataset-v0/cache/test.jsonl.gz `
  --out artifacts/eval/fae1 --limit 120 --beam 5 --confidences 0 0.9
```

## Results

| Fae setting | Targets | Exact | Exact on informative slice | Top-5 contains exact | Casefold exact | Renamed | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_confidence=0` (rename all candidates) | 8,824 | 3,294 (37.33%) | 2,804 / 7,571 (37.04%) | 5,189 (58.81%) | 41.63% | 100.0% | 143.1 s (1.19 s/file) |
| default `min_confidence=0.9` | 8,824 | 731 (8.28%) | 590 / 7,571 (7.79%) | 753 (8.53%) | 8.33% | 10.04% | 137.1 s (1.14 s/file) |

These are local exact-name numbers under Advent's anonymization policy (all
renamable locals, including `_` and one-character names), not an official
Luaudit score. The default confidence floor is strict: only about one in ten
bindings is changed at all, so its exact rate is low. `min_confidence=0` is the
meaningful quality reference. On the same 120 files, context-bag v0 raw exact is
30.47% all / 27.01% informative, versus Fae's 37.33% / 37.04% at
`min_confidence=0`. Top-5 is much higher than top-1 for Fae, showing large
reranking headroom, but Advent does not train on those candidates. Wall time
varied a little between two identical runs (143-155 s for the all-candidates
setting); one run's aggregate metrics are reported here.

The baseline was run on an i5-10400T, 12 GB RAM machine with the Fae server
using about 1.7-1.8 GB working set. It is a 30.1M-parameter released model with
substantially more training data and compute than Advent's 0.94M-parameter v0.
Beating it is not the v0 gate; v0 must beat the non-AI frequency baseline and
show a validated learning signal first.
