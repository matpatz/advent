# Renamer

Luau-side half of the product. It runs under Lune and uses the existing
[Parser](../Parser/).

| File | Role |
| --- | --- |
| `Bindings.module.luau` | Walks the parsed AST iteratively and produces source-ordered local bindings, declaration/reference byte spans, and metadata. |
| `Rename.module.luau` | Validates identifier suggestions, applies byte edits, reparses, and compares the local-binding graph. |
| `tools/describe.luau` | JSON-lines export for the Python pipeline (one bounded analysis per input path). |
| `tests/run.luau` | The real parser + rename safety tests. Run with `lune run Renamer/tests/run.luau`. |

## What is checked

- Only locals are candidates. Globals, table fields, strings, comments, and formatting
  are not edit targets.
- Every occurrence belonging to a renamed binding is rewritten. Edits are byte spans
  from parser locations, so UTF-8 and CRLF files are preserved.
- The result must parse with `StoreCstData = false`, then produce the same binding graph:
  same bindings, same function/loop depth and const/export flags, and the same sequence
  of declaration/reference links. This catches collisions and accidental capture of
  globals even when the renamed file still parses.
- Applying edits is linear: output slices are collected and concatenated once. The
  rename path parses AST-only and `Rename.apply(source, analysis, suggestions)` reuses
  an analysis the caller already has, avoiding duplicate ASTs on large files.
- Invalid/non-ASCII identifiers, reserved/contextual keywords, unknown binding ids, and
  attempts to rename read-only bindings are rejected before any source is changed.
- Method `self` is implicit (its parser location is not an identifier token) and is
  currently protected. Exported locals are protected because their public name must
  not change accidentally. Both can be revisited deliberately.
- Suggestions may cover only some bindings. Giving no new name leaves a binding alone.

## Known limits of the first pass

- It validates local-binding structure, not all Luau semantics or runtime behavior.
- No global-scope renaming, no exported binding rename policy, and no model/inference
  integration yet.
- Pathological scopes and syntax edge cases outside the suite should be added as tests
  when they are found. Current synthetic coverage includes shadowing, parameters,
  numeric `for`, local functions, captured upvalues, implicit `self`, interpolated
  strings, comments, multibyte text, CRLF, collisions, and global capture.

The Python bridge is [luau_bridge.py](../ai/src/advent_ai/luau_bridge.py); JSON records
contain `bindingCount`, `occurrenceCount`, and per-binding occurrence spans.

On the 588-file bootstrap corpus, the parser accepted 559 files. Those files contained
12,582 bindings and 47,593 local occurrences. Renaming every eligible binding to a
unique placeholder and revalidating all 559 files succeeded in about 2.8 seconds on
the development machine. The 29 parser-rejected files were left untouched.

The harder [hardluau](../docs/hardluau.md) suite passed in full after fixing two
large-file scaling bugs: **558/558** parsed and passed the complete rename + graph
validation run, including 1.1 MB Roblox scripts under a 512 MB per-process cap.
