# hardluau stress run

Upstream: [matpatz/hardluau](https://github.com/matpatz/hardluau), MIT licensed.
Local checkout revision: `826854916a2fa33ffa5f7c94d793edf7c5cb73f3`.

`hardluau/src` is a curated suite of valid Luau grammar cases, Luau-specific
features, semantic traps, formatting extremes, and real Roblox scripts. It is a
parser/tooling stress suite, not a naming-accuracy benchmark. Results here test
robustness only; placeholder names are deliberately not an AI score.

## Result

| Check | Result |
| --- | --- |
| Files accepted by `Parser.Parse` with `StoreCstData = false` | **558 / 558** |
| Files completing binding analysis | **558 / 558** |
| Files whose every eligible local was renamed to a unique placeholder, reparsed, and binding-graph validated | **558 / 558** |
| Bindings analyzed | 26,795 |
| Local occurrences analyzed | 118,474 |
| Source edits applied | 112,351 |

The 24 bindings without edits are protected (implicit method `self` and exported
locals), not failures. The full run includes the 12 Roblox scripts up to 1.1 MB;
they ran one file per process with a 512 MB memory cap and a per-file timeout.
The other 546 files ran in batches of 80 under a 512 MB cap. No corpus source was
executed; the pipeline only read, parsed, analyzed, and rewrote text in memory.

## Bugs found and fixed

The unbounded first run stalled and likely contributed to a harness crash. All
subsequent runs were isolated with per-process time and memory caps. Those bounded
runs exposed two scaling bugs on large Roblox files:

1. **Validation parsed with full CST data by default.** The rename path only needs
   AST source locations. Using `StoreCstData = false` in every rename parse removed
   the unnecessary CST allocation (the 188 KB `Slayers2.luau` file then completed
   under the 512 MB cap).
2. **`applyEdits` concatenated the growing source once per edit.** That was
   quadratic; a 417 KB file with 14,665 edits exhausted a 1 GB cap. It now builds
   output slices in one pass and calls `table.concat` once. The largest
   `hardluau` file (`Amongus-Hook.luau`, 1.1 MB, 9,294 edits) completes under the
   512 MB cap.

`Rename.apply(source, analysis, suggestions)` was added so callers that already
parsed the source do not hold a second AST/analysis while validating. The original
`Rename.rename(source, suggestions)` convenience API remains available.

## Limits of this run

- The validator proves parse validity and local-binding graph preservation. It
  does not prove runtime equivalence of every Luau semantic edge.
- Placeholder names are only for stress testing. No naming-quality judgment is
  implied.
- The suite includes external Roblox code; treat it as untrusted text and keep it
  parse-only. Check its license and upstream provenance before reusing it as data.

