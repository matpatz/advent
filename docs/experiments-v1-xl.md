# Advent final XL ensemble (2026-12-23, later pass)

This pass continues past the 40.20% raw / 39.59% validated v1 result. The
selected **four-model context-bag ensemble** now scores:

- **42.59% raw top-1 exact** on the locked 378-file / 32,691-binding test split.
- **42.28% exact after the complete validated benchmark-style rewrite** with
  ranked-candidate conflict resolution and **99.99% of bindings renamed**
  (only 3 placeholders left). All 378 output files parse and pass the local
  binding-graph validation.
- **39.74% raw informative-slice exact / 39.40% validated informative exact**
  (27,590 targets).

These remain internal local metrics, not an official Luaudit score. Corpus
licensing is still unverified.

## Selected ensemble

| Member | Dim / buckets | Params | Val exact (best epoch) | Weight |
| --- | --- | ---: | ---: | ---: |
| XL seed 1337 | 128 / 262,144 | 36,134,688 | 41.87% | **0.45** |
| XL seed 2025 | 128 / 262,144 | 36,134,688 | 41.85% | **0.35** |
| small seed 1337 | 64 / 131,072 | 9,688,736 | 39.61% | **0.10** |
| small seed 2025 | 64 / 131,072 | 9,688,736 | 39.72% | **0.10** |
| **total** | | **91,646,848** | **43.53% val ensemble** | 1.00 |

Weights were selected on validation only (0.6/0.4-style variants and equal
weights were slightly worse). Checkpoints are git-ignored locally:

- `artifacts/models/context-bag-v1-xl/best.pt` (epoch 5)
- `artifacts/models/context-bag-v1-xl-seed2/best.pt` (epoch 4 by exact accuracy)
- `artifacts/models/context-bag-v1/best.pt` (epoch 5)
- `artifacts/models/context-bag-v1-seed2/best.pt` (epoch 5)

Each XL checkpoint is 138.5 MiB. The CLI now defaults to these four checkpoints
with the 0.45/0.35/0.10/0.10 weights. Old 3-seed/2-seed evaluation scripts still
work by passing explicit `--checkpoint`/`--weight` flags.

## XL training

The earlier small context-bag had 9.69M params and saturated around 39.6% val.
I doubled the embedding width to 128 and hash buckets to 262,144 while keeping
feature version 2, the top-20,000 label shortlist, the same 8,490-file /
499,911-target full-pool train set, batch 384, AdamW LR 0.0015 cosine over
5 epochs, and 6 CPU threads:

| Epoch | XL seed 1337 val exact | XL seed 1337 informative | XL seed 2025 val exact | XL seed 2025 informative |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 36.12% | 33.51% | 35.87% | 33.18% |
| 2 | 40.25% | 37.65% | 40.35% | 37.90% |
| 3 | 41.31% | 38.76% | 41.34% | 38.86% |
| 4 | 41.72% | 39.15% | **41.85%** | 39.31% |
| 5 | **41.87%** | **39.29%** | 41.85% | **39.34%** |

XL seed 1337 trained in 2,410 s (40.2 min wall; feature building took 84 s and
the first run was slowed by concurrent evaluation). XL seed 2025 trained in
2,877 s (48 min wall) largely because the host was paused mid-run; 5 active
epochs were ~8 min each. This is still CPU-only. The machine-host pauses also
made wall-clock timing noisy.

The XL pair alone (0.5/0.5) reaches 43.35% validation exact. The selected
four-model blend reaches **43.5268% validation exact / 41.0135% informative**,
with casefold 45.44%, word Jaccard 0.5037, char similarity 0.6279. Full test
report: `artifacts/eval/context-bag-v1-final4-val.json`.

## Final test numbers

All on the same locked 378 files / 32,691 targets:

| Measure | v0 | v1 two-small ensemble | **Final four-model ensemble** |
| --- | ---: | ---: | ---: |
| Raw top-1 exact | 32.26% | 40.20% | **13,922 = 42.59%** |
| Raw informative exact | 29.12% | 37.42% | **10,964 / 27,590 = 39.74%** |
| Validated rewrite exact, top-1 map | 31.41% | 39.59% | **13,707 = 41.93%** |
| Validated rewrite exact, ranked-candidate resolution | not run | 39.59% (k=1) | **13,821 = 42.28%** |
| Validated informative exact, ranked | not run | 36.85% | **10,870 / 27,590 = 39.40%** |
| Output no longer vN | 91.53% | 93.37% | **32,688 / 32,691 = 99.99%** |
| Files passing reparse + graph validation | 378/378 | 378/378 | **378/378** |
| Mean word Jaccard (raw) | 0.3814 | 0.4716 | **0.4955** |
| Mean char similarity (raw) | 0.5245 | 0.6031 | **0.6242** |

Raw valid-identifier rate is 32,690/32,691 (one reserved-word raw prediction;
inference/safe_apply filters it). Raw prediction on test took 9.30 s plus
10.14 s feature building for four models on 6 CPU threads.

Safe apply of the top-1 map on the original-source validation copy passed all
378 files, accepted 16,831 of 18,768 non-no-op proposals (89.68%), and fully
accepted 90 files (288 needed conflict resolution). On anonymized sources,
top-1 safe rewrites left 1,983 placeholders.

### Ranked-candidate conflict resolution

The top-20 raw candidate list per binding from the same ensemble is used only
when a top-1 proposal conflicts. Each round calls `safe_apply.luau`; rejected
bindings advance to their next candidate, and every final map still passes
Rename validation. No test labels are used in this selection.

- Round rejections: 1,983 -> 548 -> 296 -> 199 -> 154 -> 123 -> 98 -> 81 -> 69
  -> 60 -> 49 -> 41 -> 30 -> 22 -> 17 -> 13 -> 11 -> 7 -> 5 -> 3.
- Final: exact **13,821 (42.28%)**, informative **10,870 (39.40%)**, renamed
  **32,688 (99.99%)**, casefold 44.23%, word Jaccard 0.4919, char similarity
  0.6211. It took 152 s for all 378 files (19 s candidate generation, 20
  safe-apply rounds) and yielded 99.99% renamed vs 93.93% for top-1 safe apply.
  Versus top-1 safe rewrite, exact increased by +114 bindings / +0.35 points.
- Report: `artifacts/eval/context-bag-v1-final4-candidate-resolution-k20.json`;
  top-1 reports: `context-bag-v1-final4-test.json`,
  `context-bag-v1-final4-test-e2e.json`.

## Fae-1 comparison on its 120-file subset

The final four-model ensemble raw exact is **41.68%** on Fae's 8,824-target
sample (informative 38.95%), versus Fae-1 at `min_confidence=0`: **37.33%
exact / 37.04% informative**. The final ensemble now beats Fae on both measures
of this sample, though Fae's top-5 candidate recall (58.81%) remains higher
than our top-1. Not a full Fae run on all 378 test files and not official.
Fae was still used read-only and never training data.

## What else was tried

- Parsed-structure frequency baseline 10.28%; Transformer+GRU 5.09% val; they
  remain in earlier docs. The context-bag XL is the selected architecture.
- **Semantic-token-only bags** (feature_version 3: identifiers/fields/string
  words only, skipping punctuation/keywords/masks) were worse after epoch 1
  (31.91% val vs 32.82-33.35% for full v1), so that run was stopped. Keeping
  syntax/punctuation features was valuable.
- **Train-prior logit adjustment** on the validation ensemble did not improve
  argmax accuracy (best at tau=0; 41.384%). No posthoc prior correction used.
- Small model seed3 was not trained; diminishing returns were better spent on
  the larger XL architecture.
- Local LLM smoke tests from the earlier pass still stand: Qwen2.5-Coder-1.5B
  1/34 exact in 80 s; Qwen3.5-4B 0/28 exact in 146 s on the shortest file but
  semantically descriptive; optional CLI `inference/llm_rename.py` is not
  selected and no LLM output trained Advent.

## Honest remaining limits

Even the final ensemble misses ~57.7% of exact original labels. It is
semi-coherent, not a solved renamer. Main causes: closed top-20k label
shortlist (19.3% of test targets outside), independent per-binding prediction
without whole-program reasoning, rare names (training frequency <100) having
only ~20% accuracy, and no causal-LM semantic understanding. The practical next
gain would be a sequence/subword decoder or a carefully licensed local-LLM
reranker that sees top-K candidates, not another small context-bag seed.

## Reproduce

```powershell
$env:PYTHONPATH = "ai/src;ai/.deps"
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1-xl --epochs 5 --batch-size 384 `
  --dim 128 --buckets 262144 --num-labels 20000 --feature-version 2 `
  --lr 0.0015 --threads 6 --dropout 0.1 --seed 1337
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1-xl-seed2 --epochs 5 --batch-size 384 `
  --dim 128 --buckets 262144 --num-labels 20000 --feature-version 2 `
  --lr 0.0015 --threads 6 --dropout 0.1 --seed 2025

python -m advent_ai.evaluation.evaluate_ensemble --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1-xl\best.pt `
  --checkpoint artifacts\models\context-bag-v1-xl-seed2\best.pt `
  --checkpoint artifacts\models\context-bag-v1\best.pt `
  --checkpoint artifacts\models\context-bag-v1-seed2\best.pt `
  --weights 0.45 0.35 0.10 0.10 --split test --validate `
  --out artifacts\eval\context-bag-v1-final4-test.json `
  --predictions-out artifacts\eval\context-bag-v1-final4-test-predictions.jsonl.gz
python -m advent_ai.evaluation.benchmark_style `
  --predictions artifacts\eval\context-bag-v1-final4-test-predictions.jsonl.gz `
  --out artifacts\eval\context-bag-v1-final4-test-e2e.json
python -u -m advent_ai.evaluation.candidate_resolution --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1-xl\best.pt `
  --checkpoint artifacts\models\context-bag-v1-xl-seed2\best.pt `
  --checkpoint artifacts\models\context-bag-v1\best.pt `
  --checkpoint artifacts\models\context-bag-v1-seed2\best.pt `
  --weight 0.45 --weight 0.35 --weight 0.10 --weight 0.10 `
  --split test --k 20 --out artifacts\eval\context-bag-v1-final4-candidate-resolution-k20.json
```

The default inference CLI now uses this four-model weighted ensemble and the
same top-20 ranked-candidate resolution for style `auto`:

`python -m advent_ai.inference.rename input.luau --out output.luau --report report.json`
