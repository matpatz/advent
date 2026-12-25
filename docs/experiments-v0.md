# Advent v0 experiment record (2026-12-23)

Status: **first model trained and locally evaluated**. These are internal
held-out results, not an official Luaudit score. The corpus licensing remains
unverified; all artifacts are local experimentation only.

## What ran

1. The collector's accepted rows were audited parse-only: 10,411/10,711 valid
   files (97.20%), 715,403 renamable locals. See [pool-audit.md](pool-audit.md).
2. A curated, grouped v0 split was built from the regular pool:
   2,083 train / 400 validation / 378 test files. Groups use final URL,
   comment/whitespace/case-normalized tokens, and identifier-insensitive token
   shape; no group or fingerprint crosses a selected split.
3. `anonymize.luau` replaced renamable locals with conflict-free vN placeholders
   through `Rename.apply`; all 2,861 selected files passed and the binding graph
   was preserved. The model lexer drops comments and keeps string words as
   evidence. Windows are 384 non-overlapping anonymized tokens; a binding's
   target is the original name at its declaration's unique window.
4. A non-AI structural-frequency baseline was measured.
5. Two small CPU models were tried:
   - a 944,226-parameter token Transformer + GRU character decoder;
   - the selected 4,844,432-parameter sparse context-bag classifier.
6. Fae-1 was run read-only as a baseline under its license. Its output was not
   used for training and is not retained as source.

## Data counts

| Split | Files | Groups | Tokens | Windows | Targets (renamable bindings) |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 2,083 | 2,065 | 6,714,399 | 16,563 | 179,900 |
| validation | 400 | 400 | 1,327,366 | 3,259 | 36,736 |
| test | 378 | 378 | 1,173,591 | 2,931 | 32,691 |

All train/validation/test labels fit the training-derived 66-symbol character
set and the 48-character cap. Train has 43,365 unique original names; the
top-10,000 label shortlist covers 80.83% of training targets. No validation or
test label was used to construct features or choose the shortlist.

## Selected model: context-bag classifier

Definition in `ai/src/advent_ai/model/context_bag.py`:

- For each binding, hash parsed-token features `(token id, role, relative
  position bucket)` around the declaration (radius 20 tokens), the first use
  (radius 8), and later uses (radius 4), plus a few structural features.
- A 65,536-bucket `EmbeddingBag` (64 dimensions), LayerNorm + ReLU, dropout 0.1,
  and a linear head over the top 10,000 training names. Output is **one name per
  binding**; no whole-file text is generated.
- 4,844,432 parameters, 18.7 MiB checkpoint. Trained from scratch on CPU
  (i5-10400T) with AdamW, batch 256, cosine LR from 0.0015 over 5 epochs,
  3 PyTorch threads. Total run time 268.7 s including feature building.

Validation curve:

| Epoch | Train loss | Val exact (all) | Val exact (informative slice) |
| ---: | ---: | ---: | ---: |
| 1 | 5.787 | 25.89% | 22.60% |
| 2 | 4.024 | 30.56% | 27.52% |
| 3 | 3.299 | 32.45% | 29.53% |
| 4 | 2.928 | 33.10% | 30.21% |
| 5 | 2.777 | 33.25% | 30.37% |

The last epoch was selected by validation exact before looking at test. Test
was evaluated once.

### Test results

Definitions: exact = predicted identifier string equals the original label;
casefold exact ignores letter case; **informative slice** excludes `_`,
v-digit/arg-digit/upval-digit/anon-digit/`__x`-like names, and all names of
length <= 2. It is a diagnostic slice, not the official Luaudit formula.

| Measure | Raw top-1 on anonymized test input | After validated rewrite |
| --- | ---: | ---: |
| Targets | 32,691 | 32,691 |
| Files | 378 | 378 |
| Exact name | 10,546 — **32.26%** | 10,269 — **31.41%** |
| Case-insensitive exact | 33.87% | 32.97% |
| Informative exact | 8,034 / 27,590 — **29.12%** | 7,842 / 27,590 — **28.42%** |
| Valid identifier predictions | 32,691 / 32,691 | 100% output |
| Output no longer vN | 100% raw predictions | **91.53%** (29,923 / 32,691) |
| Mean word Jaccard (label vs prediction) | 0.3814 | 0.3659 |
| Mean character similarity (lower-case) | 0.5245 | 0.4941 |
| Parse + binding-graph validation | — | **378 / 378 files** |

The right-hand column is the honest end-to-end benchmark-style measurement: the
model's raw suggestions were applied to the **anonymized** held-out sources via
`Renamer/tools/safe_apply.luau`, and names actually in the rewritten source
were scored. 53 files accepted the entire suggestion map with no conflict.
325 files had collisions; 29,923 of 32,691 predictions survived safe resolution
and 2,768 colliding predictions were dropped (their placeholders remain). The
local safe resolver keeps the earlier binding in each conflicting pair; every
kept map was reparsed and its local-binding graph compared to the original.

Test latency: feature building 1.256 s + prediction 1.083 s = 2.34 s for all
32,691 targets, 0.072 ms per binding (3 CPU threads, batch 2048). The separate
validated rewrite pass took 25.76 s for 378 files (3,259 windows).

Predictions/reports (ignored local artifacts):
`artifacts/eval/context-bag-v0-test.json`,
`artifacts/eval/context-bag-v0-test-predictions.jsonl.gz`,
`artifacts/eval/context-bag-v0-test-e2e.json`.

## Baselines

All on the same held-out **test** split, 32,691 renamable targets:

| Method | Extra training/data | Exact (all) | Exact (informative) |
| --- | --- | ---: | ---: |
| Keep placeholder (trivial) | none | 0% | 0% |
| Parsed-structure frequency backoff | train counts only | 10.28% (3,361) | 5.44% (1,500) |
| Transformer + GRU (944,226 params) | 1 full epoch + partial fine-tune | 5.09% val | 3.61% val |
| **Context-bag v0 (selected, 4.84M params)** | 179,900 train bindings | **32.26% raw / 31.41% validated** | **29.12% raw / 28.42% validated** |
| Fae-1 released model (30.1M params, read-only baseline) | external weights/data | 37.33% on its 120-file test subset | 37.04% on that subset |

The frequency baseline predicts a parsed-structure-bucket mode (backoff from
fine to coarse and finally the global training mode `_`). It beats the tiny
Transformer, which collapsed to a prior-only fit and was stopped after two
validation checks. The context-bag model beats both non-AI and Transformer
baselines by a wide margin. Fae-1 is stronger on the same 120-file subset:
37.33% versus context-bag's 30.47% raw exact there (informative: 37.04% vs
27.01%); the gap is ~6.9 points all-target for
~6.2x more parameters and much more training data/compute. This is not an
official benchmark result and does not establish the 20% release gate.

## What v0 learned / did not learn

- About one third of all held-out binding names are recovered exactly; 91.5%
  of bindings can be renamed to a valid non-placeholder output.
- Many errors are plausible synonyms or similarly-spelled names; the model's
  context bag ignores long-range relationships and uses only a 10,000-name
  shortlist, so labels outside the shortlist (19.2% of train targets) can never
  be recovered exactly.
- The safe resolver is intentionally conservative. It drops colliding guesses,
  leaving placeholders. Collision-aware decoding or learned reranking is the
  clearest next quality opportunity.
- The Transformer/GRU was underfit at this CPU budget. Its code and checkpoints
  remain for a later sweep over decoder/objective or more compute, but it is
  not the selected v0.

## Commands

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
python -m advent_ai.evaluation.frequency_baseline
python -u -m advent_ai.training.train_context_bag `
  --out artifacts\models\context-bag-v0 --epochs 5 --batch-size 256 `
  --dim 64 --buckets 65536 --num-labels 10000 --lr 0.0015 --threads 3
python -m advent_ai.evaluation.evaluate_context_bag --split test --validate
python -m advent_ai.evaluation.benchmark_style `
  --predictions artifacts\eval\context-bag-v0-test-predictions.jsonl.gz `
  --out artifacts\eval\context-bag-v0-test-e2e.json
```

## Next

1. Human/agent binding-level review of validation predictions (record schema is
   in `ai/src/advent_ai/review/records.py`; no review decisions have been made
   for v0 yet).
2. Train a context model over the full 10k-name shortlist or a subword decoder
   that can spell rare names; add candidate reranking/beam search that accounts
   for scope conflicts instead of dropping predictions after the fact.
3. Sweep window size / label shortlist and run multiple seeds; keep test locked.
4. Resolve script provenance/licensing before any release or external claim;
   Fae-1 cannot be used for training/distillation/commercial use without written
   permission.
