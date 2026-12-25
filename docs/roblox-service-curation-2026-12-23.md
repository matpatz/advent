# Roblox service curation (2026-12-23)

The v1 training pool is rich in generic Luau but thin on many Roblox services:
across all 9,268 split files there are 40,557 `GetService`/`FindService` calls
covering 111 service names, but 26 services covered by our new source did not
occur at all and 12 more occurred fewer than ten times. The gap is especially
visible for server/cloud APIs: `DataStoreService` occurs twice in the whole v1
corpus, while `MemoryStoreService`, `MessagingService`, `PolicyService`,
`AnalyticsService`, and `AvatarCreationService` never occur.

This pass adds a separately sourced, attributed supplement made from Roblox's
own documentation code samples. It is **prepared data, not a trained model or a
measured improvement yet**. The selected four-model v1 ensemble is unchanged.

## Source and licensing

- **Repository:** [Roblox/creator-docs](https://github.com/Roblox/creator-docs),
  commit `e5efd264111baeacde11e80c8dff669768361fd7`.
- **Content:** fenced `lua`/`luau` blocks from the Markdown guide pages under
  `content/en-us/`, plus API reference class pages downloaded from
  `https://create.roblox.com/docs/reference/engine/classes/<Service>.md` on
  2026-12-23.
- **Member classification:** a `Full-API-Dump` snapshot from
  [MaximumADHD/Roblox-Client-Tracker](https://github.com/MaximumADHD/Roblox-Client-Tracker)
  (SHA-256 `c71f5f16254aefd99aaecdcc9e91829f2dfafd3ec24a938112fc419d9ee9763e`)
  is used only to tell properties, events, methods, and callbacks apart. No
  sample source comes from the dump.
- **License:** Roblox licenses the documentation's **code samples under MIT**
  ([LICENSE-CODE](https://github.com/Roblox/creator-docs/blob/main/LICENSE-CODE));
  the prose is CC BY 4.0 and is not included in the sample pack. The full MIT
  notice is copied to `data/service-curation/LICENSE-CODE`.
- **Safety:** no sample is executed. Markdown is parsed as text; the Lune
  binding analyzer only parses structural syntax, then the normal anonymizer
  rejects invalid binding graphs. This is the same read-only path already used
  for the collected pool.

This supplement has clearer code-sample licensing than the collected pool.
The main pool's provenance is still unverified, so the merged dataset as a whole
remains local experimentation until that separate issue is resolved.

## Selection and splitting

1. Extract only fenced `lua`/`luau` blocks (including labels such as
   `lua title="Server script"`); keep heading and source URL metadata.
2. Keep blocks that directly call `GetService` or `FindService` for a service.
3. Normalize for deduplication using the existing token fingerprint; 96 repeated
   blocks were removed (the first source is kept and the other origins are
   recorded in `also_at`).
4. Require at least one renamable local after a read-only Lune parse. Drop
   blocks shorter than 80 characters or longer than 12,000 bytes.
5. Group by identifier-insensitive token shape, then assign whole groups to
   train/val/test with the deterministic block hash (10% val, 10% test). Two
   services (`PlayerViewService`, `SharedTableRegistry`) initially had no train
   sample; one whole group for each was moved from val to train so all 73
   curated services are represented in train.

| Stage | Count |
| --- | ---: |
| Lua/Luau blocks read | 2,149 |
| Blocks containing a service call | 1,170 |
| Unique after normalized deduplication | 1,074 |
| Accepted after size/parse checks | **1,061** |
| Rejected: parse/analyze, too short, too few renamable | 10 / 2 / 1 |
| Accepted from API reference pages / guide pages | 383 / 678 |
| Distinct services represented | **73** |
| Renamable local bindings in accepted samples | **7,313** |

| Split | Samples | Renamable targets | Token windows |
| --- | ---: | ---: | ---: |
| train | 862 | 5,835 | 876 |
| val | 101 | 703 | 105 |
| test | 98 | 775 | 103 |
| **total** | **1,061** | **7,313** | **1,084** |

The curated split's val/test are an optional service-focused holdout for future
experiments; they do not replace v1's locked benchmark split. Sparse services
necessarily have very few val/test examples.

## What changed in coverage

Counts below are v1 corpus call sites across all splits versus accepted curated
samples. The full per-service table is in `data/service-curation/summary.json`.

| Service | v1 corpus | curated (train) |
| --- | ---: | ---: |
| `DataStoreService` | 2 | 37 (30) |
| `MemoryStoreService` | 0 | 21 (18) |
| `MessagingService` | 0 | 4 (3) |
| `AnalyticsService` | 0 | 22 (15) |
| `SocialService` | 1 | 18 (16) |
| `AvatarCreationService` | 0 | 12 (10) |
| `GenerationService` | 0 | 13 (10) |
| `GeometryService` | 0 | 15 (14) |
| `PolicyService` | 0 | 4 (4) |
| `MatchmakingService` | 0 | 2 (2) |
| `ExperienceNotificationService` | 0 | 2 (2) |
| `BadgeService` | 4 | 7 (4) |
| `ReflectionService` | 1 | 4 (4) |
| `SharedTableRegistry` | 0 | 2 (1) |

- 26 services are new to the corpus, taking the union from 111 to **137**.
- 38 of the curated services had 10 or fewer v1 occurrences. Their samples are
  266 of the 1,061 (218 in train), so this is a meaningful but not overwhelming
  share of the supplement.
- Common services (Players, ReplicatedStorage, Workspace, MarketplaceService)
  still have the largest raw counts because they are common in official docs;
  this pack is not class-balanced.

## Service members: properties, events, and connections

The admission check needs a `GetService`/`FindService` call, but every accepted
unit is a complete official code block, not a one-line service declaration.
Member usage is now extracted and stored explicitly, including direct
`game:GetService("Service").Member` expressions rather than only named locals.
Comments are blanked first, so commented-out examples do not count.

| Member signal | Samples | Share |
| --- | ---: | ---: |
| Any direct service member (method, property, or connected event) | 1,039 / 1,061 | 97.9% |
| Property access | 368 | 34.7% |
| Event connection (`:Connect` / `:Once` / `:Wait` / `:ConnectParallel`) | 197 | 18.6% |
| Both property access and event connection | 29 | 2.7% |

There are **110 distinct `Service.Property` accesses** and **56 distinct
`Service.Event` connections**. 20 services have at least one property sample and
23 have at least one connected-event sample. Examples:

- Connections: `Players.PlayerAdded` (113 samples), `Players.PlayerRemoving`
  (17), `RunService.Heartbeat` (6), `UserInputService.InputBegan` (6),
  `MarketplaceService.PromptGamePassPurchaseFinished` (4),
  `RunService.RenderStepped` (4).
- Properties: `Players.LocalPlayer` (147), `Workspace.Terrain` (12),
  `MarketplaceService.ProcessReceipt` (5), `Lighting.TimeOfDay` (2),
  `GuiService.PreferredTransparency` (1), `UserInputService.MouseBehavior` (2).

These are examples from the docs, not an exhaustive member inventory. Several
important service classes (`DataStoreService`, `MemoryStoreService`,
`MessagingService`, `TweenService`) expose no own properties or events in the
API; their APIs are methods, and related events/properties live on returned
objects such as a DataStore or a Tween. A zero member count for those services
is expected.

Per sample, `service_members` maps each service to sorted `properties`,
`connected_events`, and `methods`; `has_service_property` and
`has_event_connection` are convenience flags. `summary.member_usage` contains
the aggregate counts and the full `Service.Member` frequency lists; each
`services[Service]` entry also lists its observed properties and connected
events. The extractor is lexical (it follows local aliases and direct
`GetService(...).Member` chains) rather than a second semantic analyzer; the API
dump disambiguates method references such as
`BadgeService.AwardBadgeAsync` from properties. Callback members such as
`MarketplaceService.ProcessReceipt` are grouped with properties.

## Pre-training probe on the curated holdout

To quantify the gap without retraining, the 101 curated val samples were
re-encoded with the **v1 token vocabulary** (the same encoding used by the
augmented train set) into `data/dataset-service-eval-v1vocab/`, then scored with
the existing final four-model ensemble. It gets **189/703 exact = 26.88%**
(169/659 informative = 25.64%), versus 43.53% exact on the ordinary v1
validation split. All predictions were valid identifiers and renamed.

This is a service-focused, validation-only diagnostic, not an official score
and not a model-selection result. The standalone `dataset-service-v1` keeps its
own vocabulary; it must not be fed directly to the v1 checkpoints because the
context-bag features hash token ids. The prepared augmented train set uses the
v1 vocabulary and is the correct input for the next training comparison.

## Files produced

All paths are relative to the repository root and are git-ignored local data.

- `data/service-curation/samples/` — 1,061 unchanged `.luau` source files.
- `data/service-curation/samples.jsonl` — id, service(s), source kind/title/section/URL,
  `also_at`, SHA-256, normalized/shape hashes, split, group, license, counts,
  and the `service_members` / property / connection fields described above.
- `data/service-curation/splits.jsonl` — the same metadata plus absolute
  `candidate_path`, `sha256_actual`, `selected=true`, and `split`, compatible
  with `advent_ai.dataset.windows`.
- `data/service-curation/summary.json` — counts, split/service breakdowns,
  train-coverage rescues, and provenance.
- `data/service-curation/LICENSE-CODE` — MIT notice for the samples.
- `data/dataset-service-v1/` — standalone tokenized service dataset (vocab
  3,043, char vocab 60; 1,084 windows, 7,313 targets).
- `data/dataset-service-eval-v1vocab/` — diagnostic re-encoding of the curated
  val/test with the v1 vocabulary for scoring the current ensemble.
- `data/dataset-v1-service-augmented/` — v1 train **plus** the 862 curated train
  samples, re-encoded with v1's token/char vocab. Train increases from
  46,223 to 47,099 windows and 499,911 to 505,746 targets. `val.pkl.gz` and
  `test.pkl.gz` are byte-identical copies of the v1 files; SHA-256 equality is
  in `augmentation_summary.json`.

The merged dataset has 93,223 added train tokens and no skipped/out-of-char
targets. `meta.json` in the merged dataset records the addition under
`summary.service_augmentation`; the original `data/dataset-v1/` is untouched.

## Reproduce

Run from the repository root with `PYTHONPATH=ai/src;ai/.deps` (PowerShell).
The Markdown checkout and downloaded class pages used for this pass are in the
git-ignored `artifacts/service-curation/` directory.

```powershell
$commit = git -C artifacts\service-curation\creator-docs rev-parse HEAD

# 1. Curate MIT-licensed service examples and group-safe splits.
python -m advent_ai.corpus.service_curation `
  --docs-root artifacts\service-curation\creator-docs\content\en-us `
  --class-docs artifacts\service-curation\docs\classes `
  --api-dump artifacts\service-curation\API-Dump.txt `
  --out data\service-curation --docs-commit $commit `
  --batch-size 32 --min-code-chars 80 --max-code-bytes 12000

# 2. Tokenize the standalone curated pack with its own vocabulary.
python -m advent_ai.dataset.windows --splits data\service-curation\splits.jsonl `
  --out data\dataset-service-v1 --window-size 384 --max-label-len 48 `
  --vocab-size 16384 --batch-size 8

# 3. Add curated train windows to v1 without touching its val/test pickles.
python -m advent_ai.dataset.augment `
  --base data\dataset-v1 `
  --service-splits data\service-curation\splits.jsonl `
  --service-cache data\dataset-service-v1\cache\train.jsonl.gz `
  --out data\dataset-v1-service-augmented `
  --name roblox_service_curation_2026-12-23
```

Training the augmented dataset is the next validation experiment, not part of
this pass. Use the existing trainer with `--data data\dataset-v1-service-augmented`
and a **new** output checkpoint directory, evaluate on the unchanged validation
split first, and keep the locked test split for a later gated evaluation.

## Caveats

- Docs snippets are authoritative and current for the snapshot, but many are
  short, self-contained illustrations rather than production game code. They
  teach the service-name convention and API vocabulary; they do not replace
  real scripts for general Luau naming quality.
- The docs snapshot is dated; APIs can change. Each sample records its source URL
  so a future pass can refresh only the changed pages.
- This pass adds no synthetic aliases. The strongest signal is for the canonical
  service-local names; quality on non-canonical aliases should be measured, not
  assumed.
- No model has been trained or evaluated on the augmented dataset yet, and no
  official Luaudit claim is implied.
