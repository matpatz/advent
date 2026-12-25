# Advent v1: full-pool retrain (2026-12-23)

**Final selected result:** a two-seed equal-logit ensemble of v1 models scores
**40.20% raw exact / 39.59% validated end-to-end exact** on the locked 378-file
test split, up from v0's 32.26% / 31.41%.

This run replaces the selected v0 context-bag model. It answers the main v0
criticisms: v0 trained on only 2,083 curated files, used a 4,096-token input
vocabulary, and could output only 10,000 training names. All numbers are
internal held-out metrics, not an official Luaudit score; corpus licensing is
still unverified.

## What changed from v0

| | v0 | v1 |
| --- | --- | --- |
| Training files | 2,083 curated | **8,490** (all eligible rows assigned to train, 86.3 MB) |
| Training tokens | 6.71M | **18.56M** |
| Training targets | 179,900 | **499,911** |
| Input vocabulary | 4,096 | **16,384** |
| Output name shortlist | top 10,000 | **top 20,000** (84.8% train coverage) |
| Feature set | v1 unigrams, masks skipped | **v2** unigrams + adjacent pairs + skip-grams, masks kept as structural evidence |
| Hash buckets / dim | 65,536 / 64 | **131,072 / 64** |
| Parameters | 4,844,432 | **9,688,736 per seed; 19,377,472 for the selected two-seed ensemble** |
| Checkpoint | 18.7 MiB | **37.6 MiB per seed; 75.2 MiB for the pair** |

The validation (400 files, 36,736 bindings) and locked test (378 files, 32,691
bindings) sets are unchanged from v0. Every training row belongs to a group
assigned to train in the v0 grouped split; no held-out group, normalized
digest, shape digest, or final URL was added to training.

New training rows reused validated anonymized sources. All 8,490 selected train
files had an anonymization record (the full build reported 0 failed files).
The token-window builder skipped 167 bindings whose declaration token the
lightweight lexer did not see and 4 labels longer than 48 characters; validation
and test had no such skips.

## Training

- CPU: i5-10400T; 6 PyTorch threads. Context-bag features were built once
  (85 s), then 5 epochs at batch 384, AdamW with cosine LR from 0.0015 to
  7.5e-5, dropout 0.1. Training run took **989.3 s** (~16.5 min).
- Parameters: `131072*64` bag embeddings (8,388,608) + 20,000-class head
  (1,300,000 incl. bias) + LayerNorm 128 = **9,688,736**.
- Validation curve:

| Epoch | Train loss | Val exact (all) | Val exact (informative) | Seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.094 | 32.82% | 30.15% | 211 |
| 2 | 3.364 | 37.30% | 34.69% | 171 |
| 3 | 2.683 | 38.97% | 36.42% | 177 |
| 4 | 2.358 | 39.51% | 37.02% | 166 |
| 5 | 2.226 | **39.61%** | **37.10%** | 175 |

Epoch 5 was the best validation checkpoint; the test split was evaluated only
after training/selection. `artifacts/models/context-bag-v1/best.pt` is local and
git-ignored.

## Test results

Same definitions as v0: exact = identifier string equals the original label;
casefold ignores case; **informative** = excludes `_`, vN/argN/upvalN/anonN/
`__x`-like names, and labels of length <=2.

| Measure | v0 | v1 single raw | v1 single validated | **v1 ensemble raw** | **v1 ensemble validated** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact (all 32,691) | 32.26% | 12,677 = 38.78% | 12,409 = 37.96% | **13,141 = 40.20%** | **12,943 = 39.59%** |
| Case-insensitive exact | 33.87% | 40.63% | 39.78% | 42.12% | 41.46% |
| Exact, informative 27,590 | 29.12% | 9,898 = 35.88% | 9,689 = 35.12% | **10,325 = 37.42%** | **10,168 = 36.85%** |
| Output no longer vN | 100% raw | 100% raw | 94.05% | 100% raw | **93.37%** (30,522) |
| Valid identifier rate | 100% | 99.99% (3 reserved) | 100% | **100%** | 100% |
| Mean word Jaccard | 0.3814 | 0.4546 | 0.4403 | 0.4716 | 0.4585 |
| Mean character similarity | 0.5245 | 0.5882 | 0.5629 | 0.6031 | 0.5772 |
| Parse + binding-graph validation | 378 / 378 | — | **378 / 378** | — | **378 / 378** |

Validated benchmark-style evaluation ran the full raw prediction map against
each **anonymized** test source through `safe_apply.luau`, then scored names
actually present in the rewritten code. 97 files accepted the entire map; 281
needed deterministic conflict resolution. 30,745 of 32,691 bindings were
renamed; 1,946 still retain their vN placeholder. The safe rewrite pass took
17.5 s. Raw top-1 feature building + prediction took 5.0 s + 1.54 s = ~0.20 ms
per binding on 6 CPU threads.

Net change from v0 for the single seed: +6.52 points raw exact and +6.55 points
validated end-to-end exact. The final ensemble adds another +1.42 raw and +1.64
validated points, for **+7.94 raw / +8.18 validated over v0**. Validated
non-placeholder output rose from 91.53% to 94.05% (single) / 93.37% (ensemble).
The ensemble has fewer placeholders than v0 but slightly more than the single
seed because some disagreements become additional conflicts.

Reports/predictions (git-ignored):
`artifacts/eval/context-bag-v1-test.json`,
`context-bag-v1-test-e2e.json`, `context-bag-v1-test-predictions.jsonl.gz`,
`context-bag-v1-val.json`; checkpoint at
`artifacts/models/context-bag-v1/best.pt`.

## Seed 2 and selected ensemble

After selecting the first run on validation, a second identical run with seed
2025 was trained. Its validation curve was 33.35, 37.53, 39.02, 39.56, 39.72%
exact (37.26% informative at epoch 5) in 936.8 s. Checkpoint:
`artifacts/models/context-bag-v1-seed2/best.pt`.

Equal-weight averaging of the two seeds' logits on validation (weights chosen
only on validation; 0.6/0.4 and 0.4/0.6 were slightly worse) gives **41.38%
exact / 38.94% informative**, versus 39.61-39.72% for either single seed. The
ensemble was then evaluated on the locked test split:

- Raw exact: 13,141 / 32,691 = **40.20%**; casefold 42.12%; informative
  10,325 / 27,590 = **37.42%**.
- Validated benchmark-style output: exact 12,943 / 32,691 = **39.59%**;
  informative 10,168 / 27,590 = **36.85%**; 30,522 / 32,691 = 93.37% renamed;
  378/378 files valid. Safe apply accepted 17,454 of 19,550 non-no-op proposals
  on the original-source validation map (89.28%); raw predicted maps on
  anonymized sources renamed 30,522. 75 files accepted the whole map; 303 needed
  conflict resolution. End-to-end safe rewrite took 14.21 s.
- Ensemble inference: 4.93 s feature building + 4.14 s prediction on the full
  test split (two checkpoints, 6 CPU threads) = ~0.28 ms per binding.

The ensemble adds +1.42 raw exact and +1.64 validated exact points over seed 1,
for **+7.94 raw / +8.18 validated over v0**. Full reports:
`artifacts/eval/context-bag-v1-ensemble-{val,test,test-e2e}.json`. The CLI now
defaults to these two checkpoints and averages their logits; pass one
`--checkpoint` to use a single seed. The optional local-LLM backend remains
separate and not default.

## Fae-1 comparison

On Fae-1's exact 120-file held-out sample (8,824 targets), single-seed v1 raw
top-1 exact is **38.17%**, and the v1 ensemble is **39.20%**, versus Fae-1's
**37.33%** at `min_confidence=0`. Fae remains slightly stronger on the
informative slice of that sample (37.04% vs v1 ensemble's 36.52%, single seed
35.25%), and Fae's top-5 contains the exact name
58.81% of the time. This is not a full Fae evaluation on all 378 test files and
not an official benchmark result. Fae was still used read-only, with no
training/distillation from its output.

## Error character / coherence

On test, single-seed v1 outputs 3,591 distinct names (ensemble: 2,630; v0:
2,019). Examples from the same short test file used for the LLM smoke test show
the improvement in semantic coherence, even though the original labels in that
file are decompiler-style names:

| Anonymized original label | v0 top-1 | v1 top-1 |
| --- | --- | --- |
| `v3` | `Main` | `enemiesFolder` |
| `v4` | `Window` | `Window` |
| `u9` | `character` | `character` |
| `u10` | `humanoid` | `humanoid` |
| `u12` | `speed` | `currentTarget` |
| `u15` | `updateInput` | `createESP` |
| `u22` | `stopESP` | `disableAntiFling` |
| `u25` | `stopFly` | `checkKey` |

Some outputs are still clearly wrong or vague (e.g. `v6 -> av`, `v7 -> _`,
`u11 -> movel`, `_TouchedSafeZone -> modules`, `_ProximityPromptService -> char`).
This is semi-coherent at best, not a solved renamer. About 60% of exact names
are still missed after the ensemble. Remaining major causes: closed 20k
shortlist (19.3% of test labels outside it), per-binding independent prediction
with no whole-program reasoning, no causal LM semantics, and 2,169
conflict-dropped placeholders (ensemble).

## Local-LLM alternative (user-suggested direction)

The pasted regex/LLM renamer was not used. I tested local Ollama models through
the parsed anonymization + binding-keyed safe_apply pipeline instead. No naive
regex source rewriting and no LLM output was used to train Advent.

- **qwen2.5-coder:1.5b:** 80 s for one 34-binding/5.6 KB test file; 23/34 names
  proposed, **1/34 original-name exact**. Not better than v1 and far slower.
- **qwen3.5:4b:** 146 s for the shortest test file (2.7 KB, 28 bindings); it
  predicted all 28 but **0/28 original-name exact**, because its semantic names
  differ from the original decompiler-style labels. The names were often more
  descriptive (`godMode`, `instantProximityPrompts`, `safeZoneConnection`,
  `jumpStrength`, `toggleJump`) than the original short labels. 92.86% were
  valid renamed bindings after safe_apply.
- Both local Qwen models are Apache-2.0 according to their installed license
  blobs. A full 378-file CPU LLM pass is impractical (hours), and LLM exact
  accuracy is far below v1. An optional **slow high-quality-mode** CLI exists at
  `ai/src/advent_ai/inference/llm_rename.py`; it requires `ollama serve` and
  never bypasses Rename validation. It is not the default or benchmark-selected
  backend.

## Reproduction

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
# (full-v1 manifest was built from data/sample-v0/splits.jsonl: every assigned
# train row selected; validation/test unchanged; caches reused)
python -u -m advent_ai.dataset.windows --splits data\full-v1\splits.jsonl `
  --out data\dataset-v1 --window-size 384 --max-label-len 48 --vocab-size 16384
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1 --epochs 5 --batch-size 384 --dim 64 `
  --buckets 131072 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6
python -m advent_ai.evaluation.evaluate_context_bag --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1\best.pt --split test --validate
python -m advent_ai.evaluation.benchmark_style `
  --predictions artifacts\eval\context-bag-v1-test-predictions.jsonl.gz `
  --out artifacts\eval\context-bag-v1-test-e2e.json
```

The optional LLM smoke tests used `python -m advent_ai.evaluation.llm_baseline`
with a separate local Ollama server; their per-file reports are under
`artifacts/eval/llm-*/` (ignored). No LLM output is in the training set.
