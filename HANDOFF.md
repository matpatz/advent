# Advent handoff

Last updated: 2026-12-23 (final XL ensemble + live-name composition + optional LLM param pass)

Workspace: `<repo-root>`

**Status in one line:** the final selected **four-model context-bag ensemble**
((2 × 36,134,688 XL) + (2 × 9,688,736 small) = **91,646,848 parameters**,
weights 0.45/0.35/0.10/0.10, all on the 8,490-file / 499,911-target full train
pool) scores on the locked 378-file test split: **42.59% raw top-1 exact**;
**42.28% exact after validated benchmark-style rewrite with ranked-candidate
conflict resolution**; **99.99% renamed** (only 3 placeholders left); **378/378
files valid**. Informative-slice exact is 39.74% raw / 39.40% validated.
v0 was 32.26% raw / 31.41% validated; the intermediate two-small-seed v1
ensemble was 40.20% / 39.59%. These are **not official Luaudit scores**, and
**corpus licensing is still unverified**. No review decisions collected yet.

**Latest inference update (tested):** the composition pass now runs against a
live name map (`player.Backpack` -> `playerBackpack` ->
`playerBackpackChildren`) and rechecks dependencies after `safe_apply`.
Rule-based fallback names were removed: there are no `getChildrenFn`,
standalone-noun, arithmetic, or `clampedHealth` guesses. Low-confidence
bindings stay unchanged until the model has a real prediction.

For parameter/loop variables, `context_bag.py` now has v4 target-kind features
(`param`, `loop_key`, `loop_val`, parameter index, kind x reference-count).
Two quick training probes did not beat the existing ensemble (the best
param/loop specialist reached 50.24% val exact vs 60.71% for the old four-model
ensemble on the same slice), so the default checkpoints and weights are
unchanged. The new training flags remain for future work: `--feature-version
4`, `--init-checkpoint`, `--target-kinds`.

There is also an opt-in local-LLM pass for used parameters/loop values that the
fast ensemble left non-descriptive:
`python -m advent_ai.inference.rename test.luau --out out.luau
--llm-param-fallback`. It made `p` -> `player` and `v` -> `itemInstance` on
`test.luau`, which then composed to `playerBackpack` / `playerBackpackChildren`
/ `playerCharacterHumanoidHealth`. Local runs took roughly 67-136 s, so it is
not the default. Full Python suite: **55 tests pass**. Latest sample outputs:
`artifacts/inference/output.ai-names-llm-params.luau` and
`report.ai-names-llm-params.json` (opt-in LLM), plus the fast-only
`output.ai-names.luau` / `report.ai-names.json`.

**New prepared data (not trained):** 1,061 MIT-licensed official Roblox docs
samples covering 73 services (26 absent from the v1 pool) are in
`data/service-curation/`; `data/dataset-v1-service-augmented/` holds v1 train
plus 862 curated train samples with v1 val/test byte-identical. The selected
model and all reported scores above are unchanged. See
[docs/roblox-service-curation-2026-12-23.md](docs/roblox-service-curation-2026-12-23.md).

## Prepared RunPod QLoRA experiment (not trained)

The next-morning experiment is now packaged in
[`ai/runpod/`](ai/runpod/README.md), independent of the selected ensemble. It
exports full-file (and 8k-token chunked for large) ChatML examples from the
existing anonymized v1 caches: 10,048 train examples, 499,911 supervised
bindings, 32.85M tokens/epoch; val/test are unchanged (36,736 / 32,691 targets).
`train_qlora.py` is a single-GPU 4-bit QLoRA run for
`Qwen/Qwen2.5-Coder-1.5B-Instruct` (assistant-only loss, 8192 max tokens);
`predict_qlora.py` produces raw predictions in the benchmark_style input format.
`build_bundle.py` creates `artifacts/runpod/advent-lora-runpod.zip` with the
scripts, v1 caches, and tokenizer for upload to a private GPU Pod. **No GPU
training, adapter, or fine-tuned metric exists yet.** Corpus provenance remains
unverified; do not publish the dataset/adapter. Use the guide's smoke run,
budget check, and local validated evaluation before claiming it beats the
current 42.59% raw / 42.28% end-to-end locked-test baseline.

## What we are building

Advent is an AI-assisted renamer for Luau source. It receives code whose local
names have been replaced with decompiler-style names (`v0`, `v1`, ...) and
suggests readable names for each local binding. See [README.txt](README.txt).
The release reference is the [Luaudit renamer benchmark](https://luaudit.pages.dev/renamers);
the brief's first gate is at least 20% official overall before releasing.

```text
Luau source
  -> Parser.Parse + Bindings.analyze (Lune)
  -> anonymize.luau: fresh conflict-free vN placeholders via Rename.apply
  -> tokenize anonymized windows (comments dropped, strings as evidence)
  -> v1 context-bag ensemble (or optional local-LLM backend) predicts a name per binding
  -> safe_apply.luau: whole-map test or deterministic validated subset
  -> reparse + compare local-binding graph
  -> rewritten source + report / benchmark-style metrics
```

The model only **suggests names** keyed by binding id. It never writes source
directly. Every accepted rename goes through `Rename.plan/applyEdits` and a
binding-graph comparison.

## Operating workflow

1. **Builder/trainer (done for v0/v1):** curate collected samples, anonymize locals,
   build binding-level examples, train a small CPU model, validate through Rename.
2. **Reviewer (next):** review binding-level predictions (accept / replace /
   reject, with alternative/reason), keyed by source hash, binding id, model/
   checkpoint, data version, and style. Record schema exists in
   `ai/src/advent_ai/review/records.py`; **no review records exist yet**.
3. **Iterate:** use review feedback for the next training round; never train on
   private Luaudit data or on Fae-1 output.

Workflow details: [docs/workflow.md](docs/workflow.md).

## Current state

### Roblox service curation supplement (prepared, not trained)

- **Why:** the all-split v1 corpus has 40,557 `GetService`/`FindService` calls
  across 111 service names, but 26 docs-covered services never occur and
  `DataStoreService` occurs only twice; `MemoryStoreService`,
  `MessagingService`, `PolicyService`, and `AnalyticsService` are absent.
- **Source/license:** code samples under MIT from
  `Roblox/creator-docs` at commit `e5efd264111baeacde11e80c8dff669768361fd7`
  plus API class pages fetched from create.roblox.com on 2026-12-23. Only code
  samples are used; the prose is not included. A Full-API-Dump snapshot from
  the Roblox-Client-Tracker is used only to classify members.
- **Curation:** `ai/src/advent_ai/corpus/service_curation.py` extracts fenced
  Lua/Luau blocks with `GetService`/`FindService`, validates with Lune, dedupes
  by normalized token fingerprint, and assigns whole shape groups 862/101/98
  train/val/test. Two services without a train sample were rescued by moving a
  whole group from val; all 73 services now occur in train. Accepted: 1,061
  samples, 7,313 renamable bindings (383 class-page + 678 guide-page samples);
  10 parse failures, 2 too short, 1 too few renamable were dropped.
- **Coverage:** union rises 111 -> 137 services. 26 are new, 38 had <=10 v1
  occurrences (266 samples, 218 in train). Examples (v1 -> curated total/train):
  DataStoreService 2 -> 37/30, MemoryStoreService 0 -> 21/18,
  MessagingService 0 -> 4/3, AnalyticsService 0 -> 22/15, SocialService 1 -> 18/16,
  AvatarCreationService 0 -> 12/10, PolicyService 0 -> 4/4.
- **Properties and connections:** 1,039/1,061 samples have a direct service
  member (368 property access, 197 event connection, 29 both); 110 distinct
  `Service.Property` accesses and 56 distinct `Service.Event` connections across
  20 property-bearing and 23 connection-bearing services. `service_members`
  per sample and `summary.member_usage` expose names/counts. Many services
  (DataStoreService, MemoryStoreService, MessagingService, TweenService) have
  no own properties/events; their APIs are methods and returned objects.
- **Pre-training probe:** re-encoding the 101 curated val samples with the v1
  vocab (`data/dataset-service-eval-v1vocab/`) gives the current ensemble
  189/703 exact = 26.88% (informative 169/659 = 25.64%) versus 43.53% on
  ordinary v1 validation. Validation-only diagnostic; no retraining yet.
- **Data files (ignored):** `data/service-curation/{samples/,samples.jsonl,splits.jsonl,summary.json,LICENSE-CODE}`;
  standalone tokenized `data/dataset-service-v1/` (1,084 windows, 7,313 targets);
  merged `data/dataset-v1-service-augmented/` prepared by
  `ai/src/advent_ai/dataset/augment.py` (train 47,099 windows / 505,746 targets;
  val/test byte-identical to dataset-v1, hashes recorded). No training or
  evaluation has been run on it.
- **Reproduce:** commands and caveats are in
  [docs/roblox-service-curation-2026-12-23.md](docs/roblox-service-curation-2026-12-23.md).
  New tests: `ai/tests/test_service_curation.py`, `ai/tests/test_augment.py`.

### Foundation (working and tested)

- **Parser under Lune** — original Luau parser in `Parser/`; three `@self/...`
  requires were changed to relative paths. Lune 0.10.5 supplies vector/buffer/
  bit32. There is no Rojo project or Roblox shim. Python never embeds Luau.
- **Binding analysis** — `Renamer/Bindings.module.luau`: iterative AST walk,
  source-order binding ids `l1`, `l2`, ...; declarations/references with
  zero-based byte spans; handles shadowing, parameters, loops, captures,
  interpolated strings, `typeof`. Exported locals and implicit `self` are not
  renamable.
- **Safe rename engine** — `Renamer/Rename.module.luau`: `isValidName`, `plan`,
  `applyEdits`, `apply`, `rename`. Validates identifier syntax, applies only
  requested local occurrences, reparses (`StoreCstData=false`), compares the
  local-binding graph. `apply` reuses existing analysis; `applyEdits` is linear.
- **New Lune tooling**
  - `Renamer/tools/anonymize.luau`: allocates unique vN placeholders that do not
    occur anywhere in the original source (conservative check over comments and
    strings too), then validates the rewrite through `Rename.apply`. Returns
    anonymized source + binding mapping (original, placeholder, metadata).
  - `Renamer/tools/apply.luau`: whole-map suggestion apply; rejects a map if
    validation fails.
  - `Renamer/tools/safe_apply.luau`: first tries the whole map; if the rebuilt
    graph reveals a conflict, drops later-declared conflicting suggestions and
    retries until the accepted subset validates. Returns valid source, changes,
    rejected ids, conflict stats. It does NOT bypass Rename validation.
- **Python bridges** — `ai/src/advent_ai/luau_bridge.py` (`describe.luau`) and
  `luau_tools.py` (`anonymize`, `apply`, `safe_apply`), bounded batches.
- **Corpus audit** — `corpus/audit.py` metadata audit; `corpus/pool_audit.py`
  verifies existence/SHA-256 and calls Lune describe in bounded batches.
- **Lexer** — `ai/src/advent_ai/lexer.py`: dependency-free Luau lexer for model
  input/dedup. Drops comments, turns string contents into lower-case evidence
  words, recognizes keywords/fields/numbers/punctuation. It is **not** the
  authoritative parser.
- **Naming style renderer** — `ai/src/advent_ai/naming.py`: `auto`, `camelCase`,
  `PascalCase`, `snake_case`, `SCREAMING_SNAKE_CASE`, split/render/restyle and
  identifier validity. CLI can restyle raw predictions; no forced-style quality
  run yet.

### Final XL extension (current selected — read this first)

- **What changed:** after the v1 two-small-seed result, doubled the context-bag
  embedding width to **128** and hash buckets to **262,144** (feature version 2,
  top-20,000 label head, same 8,490-file dataset). Two XL seeds:
  `artifacts/models/context-bag-v1-xl/best.pt` (seed1337, val41.87%) and
  `artifacts/models/context-bag-v1-xl-seed2/best.pt` (seed2025, val41.85%).
  Each XL seed: **36,134,688 params**, 138.5 MiB checkpoint. The final
  four-model ensemble also includes the two small seeds:
  `context-bag-v1/best.pt` (9,688,736) and `context-bag-v1-seed2/best.pt`.
  Total **91,646,848 params**, checkpoint files 352.2 MiB. Weights selected on
  validation only: XL1 **0.45**, XL2 **0.35**, small1 **0.10**, small2 **0.10**.
- **XL training:** same data/batch384/AdamW cosine LR0.0015, 5 epochs, 6 CPU
  threads. XL1 val exact by epoch: 36.12→40.25→41.31→41.72→**41.87%**
  (informative39.29%); XL2: 35.87→40.35→41.34→**41.85%**→41.85% (best exact
  epoch4; informative best39.34% epoch5). XL seed runs took 2,410 s and
  2,877 s wall including host pauses; ~8 min/epoch actively. Ensemble
  validation **43.53% exact / 41.01% informative** (0.5037 word Jaccard,
  0.6279 char similarity). Report `artifacts/eval/context-bag-v1-final4-val.json`.
- **Final test numbers (378 files / 32,691 targets):** raw exact
  **13,922 = 42.59%**; casefold44.49%; informative10,964/27,590 = **39.74%**;
  raw valid id32,690/32,691. Raw prediction9.30 s + features10.14 s (four
  models, 6 threads). Top-1 validated rewrite exact13,707=41.93%, informative
  39.10%, renamed30,706=93.93%, all378 valid. Report
  `context-bag-v1-final4-test.json` / `...test-e2e.json`.
- **Ranked-candidate conflict resolution (final best end-to-end):** top-20 raw
  candidates are tried in order only for bindings rejected by a conflict, each
  round revalidated through `safe_apply`; no test labels used. 20 rounds reduce
  rejected candidates 1,983→548→296→...→3. Final exact
  **13,821 = 42.28%**, informative**10,870/27,590=39.40%**, renamed
  **32,688=99.99%** (only3 placeholders), casefold44.23%, wordJ0.4919,
  char similarity0.6211. Took152 s for all378 files (19 s candidates + rounds).
  Report `artifacts/eval/context-bag-v1-final4-candidate-resolution-k20.json`.
- **Fae-1 sample comparison:** final4 raw exact **41.68%**, informative38.95%
  on Fae's120-file/8,824-target sample, vs Fae37.33%/37.04% at confidence0.
  We now beat Fae on both measures of that sample; Fae top-5 recall58.81%
  still exceeds our top-1. Not a full Fae test run and not official.
- **CLI now defaults to final four-checkpoint weighted ensemble** and, for
  `style=auto`, the same top-20 ranked-candidate resolution through
  `safe_apply`; `--checkpoint`/`--weight` can still override (equal weights
  for explicit checkpoints). Heterogeneous feature bucket sizes (XL262,144 vs
  small131,072) are handled by building separate bags per signature.
- **Failed/negative experiments:** semantic-only feature_version3
  (identifiers/fields/string words only) was worse after epoch1 (31.91% val),
  stopped; train-prior logit adjustment did not beat tau0; local Qwen tests
  remain non-selected (0-1 exact, slow). No further seed was trained after XL2.
- Full details: [docs/experiments-v1-xl.md](docs/experiments-v1-xl.md).

### v1 two-small-seed update (previous pass; superseded by XL)

- **Data:** full v1 uses all **8,490** rows assigned to train in the existing
  grouped split (2,083 old curated + 6,407 reserve): 86.3 MB, 18.56M tokens,
  499,911 targets. Validation/test are unchanged (400/378 files, 36,736/32,691
  targets). The 16,384-token input vocabulary replaces 4,096. All new train rows
  reused or passed validated anonymization; no failures.
- **Model/features:** `context_bag.py` feature version 2 keeps other MASK tokens
  and adds adjacent-pair + skip-gram hashed features; 131,072 buckets, dim 64,
  top-**20,000** label head (84.8% train coverage; 80.7% test coverage).
  Each seed: 9,688,736 params (8,388,608 bag + 1,300,000 head + 128 norm),
  37.6 MiB checkpoint. Two-seed equal-logit ensemble: 19,377,472 params,
  75.2 MiB total.
- **Training:** seed 1337, 5 epochs, batch 384, AdamW cosine LR 0.0015→7.5e-5,
  6 CPU threads, 989.3 s including 85 s feature build. Val exact curve
  32.82→37.30→38.97→39.51→**39.61%** (informative 37.10%). Seed 2025 repeated
  the same run in 936.8 s and reached **39.72%** val exact / 37.26% informative.
  Equal-weight ensemble validation: **41.38% exact / 38.94% informative**.
- **Locked test (378 files, 32,691 targets):** ensemble raw exact
  **13,141 = 40.20%**; casefold 42.12%; informative 10,325/27,590 = **37.42%**;
  raw valid identifier 100%. After actual safe validated rewrite on anonymized
  test sources: exact **12,943 = 39.59%**, informative **36.85%**, renamed
  **30,522 = 93.37%**, **378/378 files valid**, 303 files resolved conflicts,
  75 accepted whole map. Ensemble inference ≈0.28 ms/binding (full test:
  4.93 s features + 4.14 s prediction). v1 single seed was 38.78% raw /
  37.96% validated; v0 was 32.26% / 31.41%.
- **Fae comparison:** on Fae's 120-file sample, single v1 raw exact 38.17%,
  ensemble **39.20%**, Fae **37.33%**; informative ensemble 36.52% vs Fae
  37.04% (Fae slightly ahead). Fae top-5 58.81% remains a reranking headroom
  signal. Fae still read-only, no training use.
- **Selected checkpoints:** `artifacts/models/context-bag-v1/best.pt` and
  `artifacts/models/context-bag-v1-seed2/best.pt` (git-ignored). `rename.py`
  defaults to the equal-logit pair; pass one `--checkpoint` for a single seed.
  Reports: `artifacts/eval/context-bag-v1-ensemble-{val,test,test-e2e}.json`;
  single-seed `artifacts/eval/context-bag-v1-test*.json`.
- **Qualitative:** 3,591 distinct predictions for single v1, 2,630 for ensemble
  (v0 2,019). On a short held-out file, decompiler labels `v3/v4/u12/u15/u22/u25`
  became `enemiesFolder/Window/currentTarget/createESP/disableAntiFling/checkKey`.
  Still imperfect: some outputs are wrong (`v6→av`, `u11→movel`,
  `_TouchedSafeZone→modules`) and about 60% exact labels remain missed.
- **Local-LLM experiment:** user suggested a different AI model, not their naive
  regex renamer. Ollama `qwen2.5-coder:1.5b`: 80 s / one 34-binding file,
  1/34 exact. `qwen3.5:4b`: 146 s / shortest 2.7 KB file, 0/28 exact but many
  semantically descriptive names (`godMode`, `instantProximityPrompts`,
  `safeZoneConnection`); all 28 proposed, 92.86% after safe_apply. Both local
  Qwen license blobs are Apache-2.0. Optional slow high-quality-mode CLI:
  `ai/src/advent_ai/inference/llm_rename.py` (needs `ollama serve`; still binding
  keyed + Rename validated). Not default and not a training teacher. Full details:
  [docs/experiments-v1.md](docs/experiments-v1.md).
- **Other code fixes:** JSONL bridge now splits only on `\\n` (literal U+2028 in
  source strings had broken a batch); `collate_bags` uses compact numpy arrays
  for full-pool memory; context-bag feature helper is backward compatible via
  `feature_version`; new `evaluate_ensemble.py`.

### Data status (v0 history; v1 uses more train rows)

**Collected sample pool** — `<path-to-sample-collection>`,
collector's `accepted.jsonl` rows only (read-only; source never executed).

| Pool | Rows | Parser ok | Parse fail | Bytes | Bindings | Renamable | Occurrences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regular (`scriptblox-collect`) | 10,554 | 10,257 | 297 | 105,667,759 | 593,337 | 592,331 | 2,605,324 |
| large (`scriptblox-collect-big`) | 157 | 154 | 3 | 27,543,550 | 124,348 | 123,072 | 552,739 |
| **combined** | **10,711** | **10,411 (97.20%)** | **300** | **133,211,309** | **717,685** | **715,403** | **3,158,063** |

- Missing files 0; declared-vs-actual SHA-256 mismatches 0; actual SHA-256 unique
  across combined 10,711/10,711. `final_url` has 4 repeated groups / 12 rows;
  `source_url` has no exact repeats. Regular pool has 77 hosts (top:
  rawscripts.net 6,808, raw.githubusercontent.com 1,810, pastebin.com 1,328).
- **License/provenance still unverified.** Accepted rows carry URLs/collector
  fields but no individual licenses. `model_label="opensource"` is the
  collector's readability classifier, not a legal statement. Treat all scripts,
  datasets, checkpoints and model results as **local experimentation only**;
  do not redistribute/release until provenance is resolved or data replaced.
- See [docs/pool-audit.md](docs/pool-audit.md) for full counts/hosts/quality.

**Curated grouped v0 splits** (`ai/src/advent_ai/dataset/curate.py`,
`data/sample-v0`, git-ignored). Groups union same final URL, same normalized
token fingerprint (comments/whitespace/case ignored), or same identifier-
insensitive token shape. Assignment is salted-hash and happens before quality
filtering. No `group_id`, normalized digest, shape digest, or `final_url` crosses
a selected split (checked).

| Selected split | Files | Groups | Bytes | Renamable bindings |
| --- | ---: | ---: | ---: | ---: |
| train | 2,083 | 2,065 | 31,365,637 | 179,900 |
| validation | 400 | 400 | 6,208,010 | 36,736 |
| test | 378 | 378 | 5,488,431 | 32,691 |

Regular-pool eligibility: 10,072 rows -> 9,989 groups (51 normalized-token
duplicate groups, 66 shape duplicate groups, 70 non-singleton groups overall).
Reserve 7,211 eligible rows; excluded 482 (297 parse + 185 with <2 renamable
locals). Training curated from quality 8-9, <=60 KB, 4-500 renamable locals,
max 3 copies/group, round-robin by host with 600-file host cap. Val/test quality
8-9, <=80 KB. All 2,861 selected files anonymized + graph-validated (0 fail).

**Token dataset** (`data/dataset-v0`, git-ignored): 4,096-entry lower-cased token
vocabulary; 66 char symbols for the Transformer decoder; windows are 384
non-overlapping anonymized tokens. A binding is a target in the unique window
containing its declaration; its MASK occurrences in that window are pooled.
Comments dropped; strings kept as lower-case evidence words.

| Split | Tokens | Windows | Targets |
| --- | ---: | ---: | ---: |
| train | 6,714,399 | 16,563 | 179,900 |
| validation | 1,327,366 | 3,259 | 36,736 |
| test | 1,173,591 | 2,931 | 32,691 |

### Models and results (v0 history; v1 supersedes)

**Previous: context-bag v0** — `ai/src/advent_ai/model/context_bag.py`;
checkpoint `artifacts/models/context-bag-v0/best.pt` (18.7 MiB, ignored).

- 4,844,432 params: 65,536-bucket `EmbeddingBag` (dim 64), LayerNorm+ReLU,
  dropout 0.1, linear head over top 10,000 training names (covers 80.83% of
  train targets). Features: hashed `(token id, role, relative-position bucket)`
  around declaration (radius 20), first use (radius 8), later uses (radius 4),
  plus structural features. Input is parsed/anonymized token windows only.
- From scratch, 5 epochs, batch 256, cosine AdamW LR 0.0015, 3 CPU threads,
  268.7 s total on i5-10400T. Val exact curve: 25.89 -> 30.56 -> 32.45 -> 33.10
  -> 33.25% (informative slice 22.60 -> 30.37%). Last epoch picked on validation.
- **Test raw top-1** (378 files, 32,691 targets): exact **10,546 = 32.26%**;
  case-insensitive 33.87%; informative slice 8,034/27,590 = **29.12%**; valid
  identifier rate 100%; mean word Jaccard 0.3814; char similarity 0.5245.
  Feature building + prediction 2.34 s for the full test split = 0.072 ms/binding.
- **After actual validated rewrite on anonymized test source**:
  exact **10,269 = 31.41%**, informative 7,842/27,590 = 28.42%, output no longer
  vN **91.53%** (29,923/32,691), 378/378 files valid. 53 files accepted whole
  map; 325 resolved conflicts; 2,768 colliding predictions dropped (left as
  placeholders). Validation time 25.76 s.
- Informative slice = excludes `_`, vN/argN/upvalN/anonN/`__x`-like names and
  labels of length <=2. It is a diagnostic, not an official formula.
- Artifacts: `artifacts/eval/context-bag-v0-test.json`,
  `context-bag-v0-test-e2e.json`, `context-bag-v0-test-predictions.jsonl.gz`,
  `context-bag-v0-val.json`; predictions for val/test are local only.

**Baselines on same test split:**

| Method | Exact (all) | Excerpt / note |
| --- | ---: | --- |
| Keep placeholder | 0% | trivial |
| Parsed-structure frequency backoff (non-AI) | 10.28% (3,361) | informative 5.44% (1,500) |
| Transformer + GRU (944,226 params, `tiny.py`) | 5.09% val | informative 3.61%; stopped after 1 full + 1 partial fine-tune epoch (prior-only fit, ~0.7 ms/binding); not selected |
| Previous context-bag v0 | 32.26% raw / 31.41% validated | informative 29.12% raw / 28.42% validated |
| Fae-1 (30.1M released model, read-only baseline) | 37.33% on same 120-file test subset | context-bag raw 30.47% on subset; Fae top-5 58.81%, default confidence 0.9 only 8.28% exact/10.0% renamed |

**Fae-1 license finding:** inspected local release at
`<path-to-fae-1>`: non-commercial, all rights reserved,
and explicitly forbids training on its output, fine-tuning, distillation, or
derivative models without written permission. It was used only with unmodified
`fae.exe` on CPU via local HTTP against held-out anonymized input; output
discarded, never training data; weights/program not copied into repo. No
distillation/fine-tuning. See [docs/fae-baseline.md](docs/fae-baseline.md).

Full experiment record: [docs/experiments-v0.md](docs/experiments-v0.md).
Pool audit details: [docs/pool-audit.md](docs/pool-audit.md).

### Inference/tooling

- `ai/src/advent_ai/inference/rename.py` CLI: input file -> `anonymize.luau` ->
  token windows -> model (context-bag or Transformer checkpoint; dispatch by
  format) -> optional `naming.py` style render -> syntactically invalid filtered
  -> `safe_apply.luau` -> validated output + report. If safe apply fails entirely,
  no source is written and exit is 1. Smoke-tested on a held-out file (14 of 15
  suggestions accepted after one conflict; 0.73 s).
- `ai/src/advent_ai/inference/predict.py` handles Transformer window prediction;
  `training/train_context_bag.py` has context-bag prediction; evaluation scripts
  call `safe_apply` and `benchmark_style.py` scores actual anonymized rewrites.
- `ai/src/advent_ai/review/records.py`: dataclass + make/append/load for
  `accept` (requires chosen name), `replace` (requires chosen alternative),
  `reject` (chosen must be empty); stores source SHA-256, binding id, predicted
  name, model version/checkpoint hash, data version, analysis format, split,
  style, reviewer, UTC timestamp. **No review decisions have been entered yet.**

### Not built yet

- Actual reviewer decisions/feedback loop for v0 (schema only).
- Rare-name generation beyond top-10k label shortlist; collision-aware decoding
  or reranking; context-bag improvements; more Transformer tuning.
- Official Luaudit submission/score (local numbers must not be called official).
- Cloudflare app/API/UI (`apps/cloudflare/` is only a README; no config/deploy).
- Confirmed corpus licensing/provenance or a replacement clean corpus.
- Memory instrumentation for training/inference (only wall latency recorded).

## Commands

From repo root unless noted. Training deps were installed into git-ignored
`ai/.deps` (torch 2.16.0+cpu, NumPy 2.5.5); `PYTHONPATH` includes it for model
paths. Python 3.13.14, Lune 0.10.5.

```powershell
# Tests: 35 Python at last run + 14 Luau
$env:PYTHONPATH = "ai/src;ai/.deps"
python -m unittest discover -s ai/tests -v
lune run Renamer/tests/run.luau

# Audit accepted pool rows (regular; large uses --collector scriptblox-collect-big --batch-size 1)
python -m advent_ai.corpus.pool_audit `
  <path-to-sample-collection> `
  --out artifacts/corpus/sample-pool --collector scriptblox-collect --batch-size 32

# Curate splits -> anonymize/tokenize dataset
python -m advent_ai.dataset.curate --audit-manifest artifacts\corpus\sample-pool\manifest.jsonl `
  --out data\sample-v0 --train-limit 2200 --val-files 400 --test-files 400 `
  --min-quality 8 --per-host-train-cap 600
python -m advent_ai.dataset.windows --splits data\sample-v0\splits.jsonl `
  --out data\dataset-v0 --window-size 384 --max-label-len 48 --vocab-size 4096

# Baselines
python -m advent_ai.evaluation.frequency_baseline
python -m advent_ai.evaluation.fae_baseline `
  --fae-dir <path-to-fae-1> --out artifacts\eval\fae1 `
  --limit 120 --beam 5 --confidences 0 0.9

# Train the v1 small seed 1 then seed 2 on the full 8,490-file dataset
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1 --epochs 5 --batch-size 384 --dim 64 `
  --buckets 131072 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1-seed2 --epochs 5 --batch-size 384 --dim 64 `
  --buckets 131072 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6 --seed 2025

# Ensemble evaluation (validation first, then locked test + validated rewrite)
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

# Final XL seeds (36.13M params each; ~8 min/epoch on 6 threads)
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1-xl --epochs 5 --batch-size 384 --dim 128 `
  --buckets 262144 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6 --seed 1337
python -u -m advent_ai.training.train_context_bag --data data\dataset-v1 `
  --out artifacts\models\context-bag-v1-xl-seed2 --epochs 5 --batch-size 384 --dim 128 `
  --buckets 262144 --num-labels 20000 --feature-version 2 --lr 0.0015 --threads 6 --seed 2025

# Final four-model weighted evaluation + ranked-candidate resolution
python -m advent_ai.evaluation.evaluate_ensemble --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1-xl\best.pt `
  --checkpoint artifacts\models\context-bag-v1-xl-seed2\best.pt `
  --checkpoint artifacts\models\context-bag-v1\best.pt `
  --checkpoint artifacts\models\context-bag-v1-seed2\best.pt `
  --weights 0.45 0.35 0.10 0.10 --split test --validate `
  --out artifacts\eval\context-bag-v1-final4-test.json `
  --predictions-out artifacts\eval\context-bag-v1-final4-test-predictions.jsonl.gz
python -u -m advent_ai.evaluation.candidate_resolution --data data\dataset-v1 `
  --checkpoint artifacts\models\context-bag-v1-xl\best.pt `
  --checkpoint artifacts\models\context-bag-v1-xl-seed2\best.pt `
  --checkpoint artifacts\models\context-bag-v1\best.pt `
  --checkpoint artifacts\models\context-bag-v1-seed2\best.pt `
  --weight 0.45 --weight 0.35 --weight 0.10 --weight 0.10 `
  --split test --k 20 --out artifacts\eval\context-bag-v1-final4-candidate-resolution-k20.json

# v0 history: smaller 2,083-file single model (superseded)
python -u -m advent_ai.training.train_context_bag --out artifacts\models\context-bag-v0 `
  --epochs 5 --batch-size 256 --dim 64 --buckets 65536 --num-labels 10000 `
  --lr 0.0015 --threads 3
python -m advent_ai.evaluation.evaluate_context_bag --split test --validate
python -m advent_ai.evaluation.benchmark_style `
  --predictions artifacts\eval\context-bag-v0-test-predictions.jsonl.gz `
  --out artifacts\eval\context-bag-v0-test-e2e.json

# Optional slower Transformer/GRU experiment (not selected)
python -u -m advent_ai.training.train_tiny --out artifacts\models\tiny-v0 `
  --epochs 4 --batch-windows 16 --d-model 96 --layers 3 --heads 3 --ffn 192 `
  --dec-hidden 96 --lr 0.0015 --threads 6

# Local inference from any input file (requires a checkpoint)
python -m advent_ai.inference.rename path\to\input.luau `
  --out output.luau --report report.json   # defaults to final four-model weighted ensemble
```

`ai/README.md` has module map and commands. `ai/pyproject.toml` declares
`Numpy/Torch` only as optional `train` extra.

## Important decisions and invariants

- **Only locals are rename targets.** Globals, fields, strings, comments, and
  formatting untouched. Implicit method `self` and exported locals are protected
  (not renamable). `_` is currently treated as a renamable local label.
- **Always validate through Rename.** No model/agent freehand source edit.
  `safe_apply` accepts a validated subset only; graph signature ignores moved
  source positions/name lengths and compares source-order binding ids/metadata.
- **Anonymization is binding-aware and validated first.** Placeholders are unique
  and chosen to avoid every identifier-like token in original source (including
  strings/comments conservatively). `Rename.apply` validates before data use.
- **Comments are dropped from model input** (no name leaks there); strings remain
  lower-cased evidence words, as benchmark inputs keep strings. The lexer is not
  authoritative and may miss locals declared inside interpolated-string braces;
  no such missing declarations occurred in selected v0 files
  (`skipped_missing_declaration=0`).
- **Grouped splits by source program**, never occurrence/variant. Repeated
  normalized/shape copies stay together. Test untouched until final evaluation.
- **CPU-first, local-first.** Final ensemble is 91.65M params total (two36.13M
  XL + two9.69M small, 352.2MiB checkpoint files, weights0.45/0.35/0.10/0.10),
  ~0.6ms/binding top-20 inference, XL training ~8min/epoch on6 CPU threads.
  The larger model earned its place on validation (+2.26pts over the small
  single); scale further only after validation evidence.
- **One semantic model across naming styles**; style is deterministic formatting
  in `naming.py`. Forced-style quality not scored; style can produce invalid/reserved
  names and inference filters those.
- **Fae-1 is not training data.** Its license forbids training, distillation,
  fine-tuning, derivative models and (non-commercial) hosting/redistribution.
  Baseline use only; future training-related use needs written permission.
- **No official claim without official score.** Local exact/informative numbers
  are diagnostics, not Luaudit formula. The 20% official release gate is unverified.
- **Licensing unresolved.** Do not release datasets/checkpoints or present results
  as commercially usable until provenance/license review or clean replacement.

## Gotchas

- A single unbounded Lune run over large files previously stalled; use bounded
  batches/timeouts. Large pool audit used batch size 1. Corpus is untrusted data:
  never execute source.
- `StoreCstData=false` is required for analysis/rename parses on large files.
  `applyEdits` uses zero-based **byte** line/column spans and linear assembly.
- Lune 0.10.5 has no `process.stdin`; tools take paths/args. `@self/...` parser
  imports were changed to relative paths. JSON job files must be UTF-8 no BOM.
- `apply.luau` rejects an entire map on a collision; use `safe_apply.luau` for
  deterministic conflict resolution. `safe_apply` compares occurrence binding-id
  sequence + binding metadata, not byte positions (renames move columns).
- Context-bag v1 labels are top-20,000 training names; out-of-shortlist labels
  can never be exact. Top-20k covers 84.76% train / 80.7% test targets. v1
  feature version 2 uses masks + pairs; old v0 checkpoints need
  `feature_version` default 1. The three reserved-word raw outputs in v1 test
  were filtered by inference/safe_apply.
- Keep context-bag `window_size=384` when encoding inference windows (its config
  has no `max_window` field; inference uses `getattr(..., 384)`).
- Training CPU is slow for Transformer (~1 s/step; 1 epoch ~20 min on 6 threads),
  small context-bag v1 ~165-180 s/epoch on 6 threads after 85 s feature building
  (~17 min per 5-epoch seed); XL ~430-490 s/epoch (~8 min) after84 s feature
  building (~40-48 min per5-epoch seed). Avoid running Fae or Ollama Qwen3.5-4B
  (1.7 GB RAM) and training simultaneously if memory is tight (~12 GB host).
- Ollama `qwen3.5:4b` uses ~4.3 GB RAM; on 12 GB host it left <0.3 GB free. Both
  local Qwen models are far slower than v1 and scored 1/34 and 0/28 exact in
  small smoke tests. Optional LLM CLI is `inference/llm_rename.py`, requires
  `ollama serve`, not default, never bypasses safe_apply.
- JSONL bridge parses only `\n` record separators; literal U+2028 in a source
  string broke `splitlines()` on a v1 batch. Fixed in `luau_tools.py` and
  `luau_bridge.py`.
- `artifacts/` and `data/` contents are git-ignored; only README placeholders are
  tracked. `ai/.deps/` is ignored. No git repository was initialized by this work.
- Windows PowerShell 5: `&&` is unavailable; use `;` / check `$LASTEXITCODE`.
  Redirecting a native command's stderr can make PowerShell report exit code 1
  even when Python unittest says OK; check the Python output.

## Read these next

1. [docs/experiments-v1-xl.md](docs/experiments-v1-xl.md) — **current selected
   four-model XL ensemble**, candidate resolution, final metrics.
2. [docs/experiments-v1.md](docs/experiments-v1.md) — full-pool small-seed retrain,
   ensemble, LLM smoke tests, failure modes.
3. [docs/experiments-v0.md](docs/experiments-v0.md) — earlier v0 baseline/model history.
4. [docs/pool-audit.md](docs/pool-audit.md) — sample-pool audit, provenance/license,
   grouping/curation.
5. [docs/fae-baseline.md](docs/fae-baseline.md) — Fae license and baseline.
6. [docs/workflow.md](docs/workflow.md), [docs/architecture.md](docs/architecture.md),
   [docs/roadmap.md](docs/roadmap.md)
7. [docs/corpus.md](docs/corpus.md), [docs/hardluau.md](docs/hardluau.md),
   [docs/naming-conventions.md](docs/naming-conventions.md), [docs/benchmark.md](docs/benchmark.md)
8. [ai/README.md](ai/README.md), [Renamer/README.md](Renamer/README.md),
   [Parser/README.md](Parser/README.md)
9. [docs/roblox-service-curation-2026-12-23.md](docs/roblox-service-curation-2026-12-23.md)
   — MIT-licensed official docs samples, coverage audit, and the prepared
   service-augmented train dataset.

## Recommended next steps

1. **Train on the curated service supplement.** Use
   `data/dataset-v1-service-augmented` with a new checkpoint directory and compare
   against the unchanged validation split; evaluate the old locked test only after
   the validation decision. Check service-local accuracy separately by slice.
2. **Review v1 predictions as the reviewer phase.** Sample validation predictions
   (e.g. `artifacts/eval/context-bag-v1-final4-test-predictions.jsonl.gz`), inspect their
   binding context, write structured accept/replace/reject records with the
   review schema keyed by source hash/binding/model/checkpoint/data version.
   Start with informative successes/failures and collision-dropped bindings.
3. **Improve rare-name coverage:** subword/character decoder or larger/more
   expressive shortlist model; v1 still cannot output names outside top 20k
   (about 19% of test targets). Compare on validation, keep test locked.
4. **Collision-aware decoding/reranking:** use scope information so competing
   predictions are resolved during decoding/ranking rather than dropped after;
   Current ensemble: validated renamed rate 93.37%, validated exact 39.59%;
   collision drops still leave 2,169 placeholders.
5. **Sweeps/ablations:** multiple seeds, window size, bucket count, label
   shortlist, feature radii; keep test locked, choose on validation. Revisit
   Transformer only with a better objective/decoder or more CPU budget.
6. **Official gate:** obtain/confirm legitimate evaluation access and submit the
   validated candidate if eligible; record version/hash/latency and do not
   substitute local ~40% for the official 20% overall gate.
7. **License/provenance:** resolve bootstrap and collected sample licensing or
   replace with permissively licensed sources before releasing data/checkpoint/app.
8. **Only then:** scale data/model, measure runtime/memory, revisit Cloudflare
   serving and any extra language adapters.

## Open questions

- What licensing/provenance policy permits training/release? Current samples are
  unverified; Fae-1 is non-commercial and forbids training use of its output.
- What review policy turns accept/replace/reject records into the next training
  set, and how many review passes per model version?
- Do we stay independent (selected XL ensemble) or seek written Fae permission for a
  comparison/fine-tune/distillation collaboration? Default: do not.
- Do exported locals / implicit `self` ever become renamable? Still protected.
- Should `_` and one/two-letter names be excluded from primary benchmark scoring
  or kept as-is? Current raw metrics include all renamable; informative slice is
  reported separately.
- Is forced naming style evaluated by Luaudit or only validity/readability?
  Official formula/weights are not fully public; do not invent a local official score.
