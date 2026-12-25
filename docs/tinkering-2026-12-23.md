# Validation tinkering log (2026-12-23)

All numbers below are measured on the **validation split only** (400 files /
36,736 targets). The locked test split was not touched. Baseline is the final
four-model ensemble's raw top-1: **43.53% exact**.

## 1. Confidence gating — works, implemented

The ensemble softmax is reasonably calibrated:

| Top-1 probability ≥ | Bindings renamed | Exact among renamed | Changed-but-wrong | Left unchanged |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100.0% | 43.5% | 20,746 | 0 |
| 0.10 | 88.9% | 48.7% | 16,752 | 4,078 |
| 0.20 | 74.1% | 57.1% | 11,664 | 9,528 |
| 0.30 | 64.5% | 63.6% | 8,634 | 13,026 |
| 0.40 | 56.4% | 69.8% | 6,260 | 16,024 |
| 0.50 | 49.1% | 75.3% | 4,449 | 18,711 |
| 0.60 | 42.1% | 80.7% | 2,979 | 21,269 |
| 0.70 | 36.2% | 85.6% | 1,922 | 23,424 |
| 0.80 | 31.2% | 89.3% | 1,222 | 25,290 |

The low-probability bucket is nearly all wrong (`p < 0.05`: 0.6% exact) while
`p ≥ 0.90` is 93.2% exact. The model *does* know when it is guessing; only the
argmax was being applied unconditionally.

`rename.py` now accepts `--min-confidence T` (this section's experiments used
`0.0`; the production default was later set to `0.3` after composition work):
bindings below `T` keep their original name, candidate conflict resolution will
not advance past `T`, and the report records `confidence`,
`abstained_below_confidence`, and reason `low_confidence`.

This trades coverage for precision. On `artifacts/inference/input.luau` with
`--min-confidence 0.5`, `Env` is left as `Env` (`Aimbot` had p = 0.0737) and only
3/27 bindings are renamed. That is the intended conservative behavior, not a
better raw benchmark score.

## 2. Handcrafted candidate reranker — weak, not adopted

Using the cached validation top-20 candidate rows, I built 29 features per
candidate: ensemble probability/rank/member votes, train-frequency prior, casing
and length, exact token/field/identifier/string matches in the window, word and
character-trigram overlap with context tokens, and the target's structural
metadata. A `HistGradientBoostingClassifier` was fitted on a deterministic 1/6
window sample of train (83,161 targets, 20 candidates each, 1.66M rows, 19 s).

- Baseline val top-1: 43.53%
- Reranker val top-1: 43.67% (+0.18 pt)
- It proposed a different top-1 for 11.1% of targets: 331 gains, 277 losses.
- Best raw-logit blend: about +0.18 pt. Not useful.
- Even an oracle reranker is capped by candidate recall: top-5 58.11%, top-20
  64.17%, top-100 69.34%. The true label is a full evidence token somewhere in
  the window for 17.09% of targets; top-20 ∪ full-token-context would cover
  66.46% (+2.29 over top-20), so copying context tokens also has a small ceiling.

Conclusion: cheap surface features do not add much to a model that already hashes
the same local context. Breaking the top-20k label ceiling and reading wider
context need a different model, not a shallow reranker.

## 3. Learning curve — more data still helps, with diminishing returns

Small context-bag config from `docs/experiments-v1-xl.md` (dim 64 / buckets
131,072 / 20k labels / feature v2 / 5 epochs / seed 1337), using the new
`--train-fraction` flag with a nested deterministic window sample:

| Fraction of train | Windows | Targets | Label classes | Best val exact |
| ---: | ---: | ---: | ---: | ---: |
| 1/16 | 2,888 | 30,992 | 10,598 | 22.58% |
| 1/8 | 5,777 | 62,436 | 18,788 | 27.75% |
| 1/4 | 11,555 | 124,462 | 20,000 | 31.98% |
| 1/2 | 23,111 | 248,919 | 20,000 | 36.10% |
| 1 (existing seed 1337) | 46,223 | 499,911 | 20,000 | 39.61% |

The tiny fractions also have a smaller learned label space, so the curve is not
a pure data-scaling isolation. From 1/4 onward all runs use the 20k head; each
doubling still adds +4.12 then +3.51 points. A rough log-linear extrapolation
(not a promise) says ~6–8× more data might approach 50% exact and ~30–60× might
approach 60% for this model family. More epochs on the existing 1× data is not
the lever: validation was still improving only slightly at epochs 4–5.

## 4. Bigger label shortlist without more data — negative, stopped

At the 1/2-data point I tried widening the head from 20,000 to 50,000 labels
(11.64M params vs 9.69M). Train-label coverage rose from 86.3% to 98.3%, but
validation exact was lower from the start: epoch 1 27.85% vs 28.89%, epoch 2
31.91% vs 33.32% for the 20k baseline. I stopped it after epoch 2. Adding mostly
singleton classes without more examples is not the lever; a subword decoder is
the more plausible way to cover rare names.

## Reproduce / artifacts

- Validation top-100 cache: `artifacts/tmp/tinker/val_top100.npz`
- Reranker matrices and model: `artifacts/tmp/tinker/{train,val}_rerank_*.npy`,
  `artifacts/tmp/tinker/rerank_hgb.joblib`
- Learning-curve logs: `artifacts/tmp/tinker/lc_*.log`
- 50k-head stopped run: `artifacts/tmp/tinker/lc_0_5_labels50k.log`
- New train flag: `--train-fraction` in `ai/src/advent_ai/training/train_context_bag.py`
- Confidence gate: `--min-confidence` in `ai/src/advent_ai/inference/rename.py`;
  scores from `topk_ensemble_with_scores` in
  `ai/src/advent_ai/evaluation/candidate_resolution.py`
