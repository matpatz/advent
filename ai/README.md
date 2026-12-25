# AI pipeline

Parsed-binding data pipeline, tiny CPU-trained renamer, baselines, and evaluation for
Advent. See [HANDOFF.md](../HANDOFF.md) for current results and caveats; corpus and
data licensing is **unverified, local experimentation only**.

```text
src/advent_ai/
  corpus/      audit.py (read-only metadata), pool_audit.py (parser + hashes),
               service_curation.py (MIT-licensed Roblox docs samples)
  dataset/     curate.py (groups/splits), windows.py (anonymized token windows),
               augment.py (append curated train windows with the base vocab)
  lexer.py     comment-dropping Luau tokenizer / dedup fingerprints
  luau_bridge.py, luau_tools.py   Python -> Lune JSON bridges
  model/       context_bag.py: selected sparse contextual classifier; tiny.py: Transformer experiment
  training/    train_context_bag.py; train_tiny.py: CPU training/checkpoints
  inference/   rename.py (default final four-model XL+small weighted ensemble, top-20 conflict resolution); llm_rename.py (optional slow Ollama backend)
  evaluation/  metrics.py, frequency_baseline.py, fae_baseline.py, context-bag/e2e/ensemble/LLM baselines
  review/      versioned accept/replace/reject records
configs/       corpus registry
tests/         unit/integration tests
```

The Python side does not embed Luau. `Renamer/tools/anonymize.luau` produces
conflict-free vN placeholders through `Rename.apply`; `Renamer/tools/apply.luau`
applies a suggestion map through the same parser/reparse/graph validator. Model
output never writes source directly.

## Environment

Python 3.13 + Lune 0.10.5 were used. Torch CPU and NumPy are optional for the
non-model test paths; they were installed into the git-ignored `ai/.deps`:

```powershell
python -m pip install --target ai\.deps torch numpy --index-url https://download.pytorch.org/whl/cpu
$env:PYTHONPATH = "ai/src;ai/.deps"
```

`ai/pyproject.toml` declares them as the optional `train` extra.

## Reproduce the selected v1 pipeline

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"

# Audit accepted rows and build grouped split manifest (already cached locally).
python -m advent_ai.corpus.pool_audit `
  <path-to-sample-collection> `
  --out artifacts/corpus/sample-pool --collector scriptblox-collect --batch-size 32
python -m advent_ai.dataset.curate --audit-manifest artifacts\corpus\sample-pool\manifest.jsonl `
  --out data\sample-v0 --train-limit 2200 --val-files 400 --test-files 400 `
  --min-quality 8 --per-host-train-cap 600

# full-v1 manifest: every assigned train row selected, val/test selections unchanged.
# Then anonymize new train rows (caches reused) and tokenize with 16,384-token vocab:
python -u -m advent_ai.dataset.windows --splits data\full-v1\splits.jsonl `
  --out data\dataset-v1 --window-size 384 --max-label-len 48 --vocab-size 16384

# Train the two selected 9.69M-param context-bag seeds (about 17 min each on 6 threads):
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1 --epochs 5 --batch-size 384 --dim 64 `
  --buckets 131072 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1-seed2 --epochs 5 --batch-size 384 --dim 64 `
  --buckets 131072 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6 --seed 2025

# Validation-selected ensemble, then locked-test metrics + validated e2e rewrite:
python -m advent_ai.evaluation.evaluate_ensemble --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1\best.pt `
  --checkpoint artifacts\models\context-bag-v1-seed2\best.pt --split val `
  --out artifacts\eval\context-bag-v1-ensemble-val.json
python -m advent_ai.evaluation.evaluate_ensemble --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1\best.pt `
  --checkpoint artifacts\models\context-bag-v1-seed2\best.pt --split test --validate `
  --out artifacts\eval\context-bag-v1-ensemble-test.json `
  --predictions-out artifacts\eval\context-bag-v1-ensemble-test-predictions.jsonl.gz
python -m advent_ai.evaluation.benchmark_style `
  --predictions artifacts\eval\context-bag-v1-ensemble-test-predictions.jsonl.gz `
  --out artifacts\eval\context-bag-v1-ensemble-test-e2e.json
```

The intermediate two-small-seed result was 40.20% raw exact / 39.59% validated
exact. The final selected pass adds two **XL context-bag seeds** (dim128 /
262,144 buckets, 36.13M params each) to those two small seeds:
weights `0.45 XL1 + 0.35 XL2 + 0.10 small1 + 0.10 small2`, total 91.65M params.
Bring-up commands are the same as above with `--dim 128 --buckets 262144`
and output dirs `context-bag-v1-xl` / `context-bag-v1-xl-seed2` (seeds 1337 and
2025). Final locked-test result: **42.59% raw top-1 exact**;
with validated ranked-candidate conflict resolution **42.28% exact, 99.99%
renamed, 378/378 files valid**; informative exact 39.74% raw / 39.40%
validated. See [docs/experiments-v1-xl.md](../docs/experiments-v1-xl.md) for
the final four-model reproduction commands and reports.
[docs/experiments-v1.md](../docs/experiments-v1.md) documents the intermediate
two-seed pass and LLM tests. Earlier v0 (2,083 training
files, 4.84M single model, 32.26% raw) is documented in
[docs/experiments-v0.md](../docs/experiments-v0.md); the Transformer underfit
and is not selected. Dataset/audit details: [docs/pool-audit.md](../docs/pool-audit.md).

## Roblox service supplement (prepared, not trained)

The v1 pool is thin on many Roblox services. `corpus/service_curation.py`
extracts MIT-licensed, attributed Lua samples from the official Roblox
`creator-docs` checkout and API class pages, drops snippets that fail the Lune
parser/binding check, deduplicates, and assigns whole shape groups to
train/val/test. The current pack has **1,061 samples for 73 services** (26 new
to the corpus; 862/101/98 train/val/test; 7,313 renamable targets).
`dataset/augment.py` appends only the service train windows to v1 with v1's
existing token and char vocab, leaving its validation/test pickles byte-identical.
The prepared augmented train set is `data/dataset-v1-service-augmented`: 47,099
windows / 505,746 targets (v1: 46,223 / 499,911). No model has been retrained on
it yet. Sample metadata also records direct service member use: 1,039/1,061
samples use a method, property, or connected event (368 property access, 197
event connection); see `service_members` per sample and `member_usage` in the
summary.

```powershell
# Curate from the docs snapshot (see docs/roblox-service-curation-2026-12-23.md
# for the class-page download and exact provenance), tokenize, then augment v1.
python -m advent_ai.corpus.service_curation --docs-root artifacts\service-curation\creator-docs\content\en-us `
  --class-docs artifacts\service-curation\docs\classes `
  --api-dump artifacts\service-curation\API-Dump.txt --out data\service-curation `
  --docs-commit (git -C artifacts\service-curation\creator-docs rev-parse HEAD)
python -m advent_ai.dataset.windows --splits data\service-curation\splits.jsonl `
  --out data\dataset-service-v1 --window-size 384 --max-label-len 48 `
  --vocab-size 16384 --batch-size 8
python -m advent_ai.dataset.augment --base data\dataset-v1 `
  --service-splits data\service-curation\splits.jsonl `
  --service-cache data\dataset-service-v1\cache\train.jsonl.gz `
  --out data\dataset-v1-service-augmented
```

The main corpus license is still unresolved; only the new service code samples
are MIT-licensed. See [docs/roblox-service-curation-2026-12-23.md](../docs/roblox-service-curation-2026-12-23.md).

## Local inference

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
# Default: final weighted four-model ensemble (XL1 .45, XL2 .35, small1 .10, small2 .10),
# top-20 ranked-candidate conflict resolution, min-confidence 0.3, compose names on.
python -m advent_ai.inference.rename path\to\input.luau `
  --out output.luau --report report.json --style auto
# Raw benchmark-style predictions (no gate / no composition pass):
python -m advent_ai.inference.rename path\to\input.luau `
  --out output.luau --report report.json --min-confidence 0 --no-compose-names
# Override checkpoints/weights: repeat --checkpoint and --weight (equal weights if omitted).
python -m advent_ai.inference.rename path\to\input.luau `
  --checkpoint artifacts\models\context-bag-v1-xl\best.pt --out output.luau
# Stricter confidence gate: leave low-confidence bindings unchanged and record
# the top-1 probability in the report. Validation: at 0.5, 49.1% of bindings are
# renamed at 75.3% exact among those, versus 43.5% exact for renaming everything.
python -m advent_ai.inference.rename path\to\input.luau `
  --out output.luau --report report.json --min-confidence 0.5
# Compositional names (on by default): receiver + method/property, e.g.
# viewportSize:GetChildren() -> viewportSizeChildren.
python -m advent_ai.inference.rename path\to\input.luau `
  --out output.luau --report report.json --compose-names
# Optional slow local-LLM pass for used parameters and loop variables:
python -m advent_ai.inference.rename path\to\input.luau `
  --out output.luau --report report.json --llm-param-fallback
```

The CLI re-anonymizes any input through the parser, runs the model on parsed
windows, rejects syntactically invalid/styled-invalid suggestions, optionally
restyles with `naming.py`, and sends the binding-id map through `safe_apply.luau`
(`Rename.apply` validation with deterministic conflict reduction). If safe apply
fails, it reports failure and does not write a source file.

`--min-confidence` (default `0.3`) is the conservative gate for real inputs:
bindings whose top-1 weighted-ensemble probability is below the threshold keep
their original name and candidate conflict resolution will not advance past the
threshold. The report records each binding's `confidence`,
`abstained_below_confidence`, and `low_confidence` reason. This trades rename
coverage for precision; pass `--min-confidence 0` for the old raw behavior.

`--compose-names` (default on; disable with `--no-compose-names`) runs a second,
safe-apply-validated pass after the base
rename. It skips machine-looking candidates (`A_1`, `v12`), builds names from a
live receiver map (`player.Backpack` -> `playerBackpack` ->
`playerBackpackChildren`). Dependency names are promoted with the proposal
that needs them and are rechecked against the validated result. There are no
rule-based fallback names: if the receiver was not meaningfully named by the
model, no composition is proposed. Report field: `compositions`, with
`accepted` and the dependencies each proposal was built from.
See [docs/compositional-naming-2026-12-23.md](../docs/compositional-naming-2026-12-23.md).

`--llm-param-fallback` (off by default) adds an optional local-Ollama pass for
used function parameters and loop variables whose fast-ensemble name is still
non-descriptive. It skips unused parameters, records candidates under
`llm_parameter_fallback` in the report, and still validates through
`safe_apply`. It is slow on CPU; the fast default path does not call an LLM.

### Optional local-LLM backend (slow, not selected)

`python -m advent_ai.inference.llm_rename INPUT --out OUTPUT.luau --model qwen3.5:4b`
uses a local `ollama serve` Qwen model on anonymized source, maps placeholder
names back to binding ids, and still validates through `safe_apply`. Qwen3.5-4B
was semantically descriptive on a smoke-test file but took 146 s for 2.7 KB and
scored 0/28 original-name exact; Qwen2.5-Coder-1.5B scored 1/34 in 80 s. Both
are optional inference experiments only, never training teachers.

### RunPod QLoRA experiment (prepared, not trained)

`ai/runpod/` prepares a separate generative fine-tune: Qwen2.5-Coder-1.5B-Instruct
with 4-bit QLoRA learns to return a placeholder -> name JSON map from anonymized
Luau context. The exporter produced 10,048 train examples covering all 499,911
window-eligible train bindings (32.85M tokens/epoch); it reuses the existing v1
caches and keeps the lockbox. The pod bundle includes the scripts, caches, and
tokenizer. No GPU run or fine-tuned score exists yet; the four-model ensemble
remains selected. See [runpod/README.md](runpod/README.md) for the exact RunPod
steps, hardware notes, raw-score evaluation, and the local validated follow-up.

## Fae-1

Fae-1 is evaluated only as a read-only held-out baseline under its non-commercial
license; see [docs/fae-baseline.md](../docs/fae-baseline.md). Its predictions/source
output are never used as training data, and the Fae weights/program are not copied
into the repository.

## Tests

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
python -m unittest discover -s ai/tests -v
lune run Renamer/tests/run.luau
```
