# Sample pool audit and v0 curation

Audit date: 2026-12-23. Input: the collector's two `accepted.jsonl` files under `<path-to-sample-collection>`.
Only rows listed by the collector were opened; the larger unaccepted candidate
directories were not scanned.

## Parse/binding audit

Command (regular pool shown; the big pool used the same command with
`--collector scriptblox-collect-big --batch-size 1`):

```powershell
$env:PYTHONPATH = "ai/src"
python -m advent_ai.corpus.pool_audit `
  <path-to-sample-collection> `
  --out artifacts/corpus/sample-pool --collector scriptblox-collect --batch-size 32
```

The audit verifies existence and SHA-256, then calls the existing Lune
`describe.luau` parser/binding tool in bounded batches. It is read-only and
never executes source.

| Pool | Rows | Parser ok | Parse failures | Bytes | Bindings | Renamable | Occurrences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regular (`scriptblox-collect`) | 10,554 | 10,257 (97.19%) | 297 | 105,667,759 | 593,337 | 592,331 | 2,605,324 |
| large (`scriptblox-collect-big`) | 157 | 154 (98.09%) | 3 | 27,543,550 | 124,348 | 123,072 | 552,739 |
| **combined** | **10,711** | **10,411 (97.20%)** | **300** | **133,211,309** | **717,685** | **715,403** | **3,158,063** |

- Missing candidate files: 0. Declared-vs-actual SHA-256 mismatches: 0.
- Actual SHA-256 values are unique across both pools: 10,711/10,711.
- `final_url` repeats: 4 groups / 12 rows (all regular pool). `source_url` has no
  exact repeats. URLs still may differ for copies; see grouping below.
- Regular pool hosts: 77 distinct hosts. The top five are `rawscripts.net`
  (6,808), `raw.githubusercontent.com` (1,810), `pastebin.com` (1,328),
  `pastefy.app` (251), `gist.githubusercontent.com` (213). Big pool: 12 hosts,
  led by `rawscripts.net` (70) and `raw.githubusercontent.com` (61).
- Collector quality distribution (regular): 9 -> 2,724; 8 -> 2,571; 7 -> 1,243;
  6 -> 1,125; 5 -> 1,417; 4 -> 1,403; 3 -> 71. This is a readability-classifier
  label, not a license label.
- All 2,861 selected source files later passed the full anonymize -> reparsed
  binding-graph validation path (0 anonymize failures). The remaining accepted
  files were parsed/analyzed but not rename-stress-tested in this pass.

Reports live under ignored `artifacts/corpus/sample-pool{,-big}/` and the
combined `artifacts/corpus/sample-pool-combined.json`.

## Provenance and license status

**Still unverified and not cleared for release.** Accepted rows carry web URLs
and collector metadata; they do not carry an individual license or permission
record. `model_label = "opensource"` is the collector's readability classifier,
not a legal determination. Many scripts come from script-sharing sites; assume
default copyright unless a source's actual license is established. The v0
artifacts are therefore local experimentation only, must not be redistributed,
and a released trained model would need a provenance/license review or a
replacement corpus.

## Grouped, leakage-safe v0 splits

`python -m advent_ai.dataset.curate` reads the parse audit and assigns whole
groups with a salted hash before quality filtering. Groups union rows with:

1. the same non-empty `final_url`;
2. the same normalized token stream (comments/whitespace/case ignored), or
3. the same identifier-insensitive token shape (local/global identifier text
   replaced; field, string, keyword, and punctuation evidence kept).

The regular pool has 10,072 eligible rows (parser ok and at least two
renamable locals), collapsing to 9,989 groups. There are 51 normalized-token
duplicate groups, 66 identifier-shape duplicate groups, and 70 non-singleton
groups overall after URL grouping. No `group_id`, normalized digest, shape
digest, or `final_url` crosses a selected split (checked directly).

| Selected split | Files | Groups | Bytes | Renamable bindings |
| --- | ---: | ---: | ---: | ---: |
| train | 2,083 | 2,065 | 31,365,637 | 179,900 |
| validation | 400 | 400 | 6,208,010 | 36,736 |
| test | 378 | 378 | 5,488,431 | 32,691 |

The remaining 7,211 eligible rows are reserve; 482 regular-pool rows were
excluded (297 parse failures and 185 with fewer than two renamable locals).
Training was limited to quality 8-9, at most 60 KB, at most 500 renamable
locals, max three copies per group, round-robin by host with a 600-file host
cap. Validation/test are quality 8-9 and at most 80 KB, sampled deterministically
from their preassigned groups. The held-out files are not used for training or
model selection beyond choosing the best epoch; the test split is reserved for
final reporting.

## Anonymization / dataset check

`Renamer/tools/anonymize.luau` allocates each renamable binding a unique
`v0`, `v1`, ... placeholder that does not occur anywhere in the original
source (comments and strings included in the collision check), then applies the
map through `Rename.apply`, which reparses and compares the binding graph.
`Renamer/tools/apply.luau` is the matching validated suggestion applicator.

The v0 token dataset (`data/dataset-v0`, ignored) has a 4,096-entry lower-cased
token vocabulary, mask/role/identity features, and 66 character decoder symbols.
Windows are non-overlapping 384-token pieces of the anonymized source; a
binding is a target in the unique window containing its declaration, where its
MASK occurrences are pooled. Comments are dropped by the model lexer; strings
remain as lower-cased evidence words, as in the benchmark-style input.

| Split | Tokens | Windows | Targets |
| --- | ---: | ---: | ---: |
| train | 6,714,399 | 16,563 | 179,900 |
| validation | 1,327,366 | 3,259 | 36,736 |
| test | 1,173,591 | 2,931 | 32,691 |

## Fae-1 license finding

The local Fae-1 release was inspected. Its license is **all rights reserved,
non-commercial use only**, and explicitly forbids using the materials or their
output to train another model, and forbids fine-tuning, distilling, or building
derivative models without written permission. It is therefore used only as a
read-only local baseline on a held-out subset; its source output is discarded
and none of its predictions enter any Advent training set. See
[fae-baseline.md](fae-baseline.md).
