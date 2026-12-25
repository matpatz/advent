# Roadmap

Status last updated 2026-12-23 after the XL four-model ensemble pass. See
[experiments-v1-xl.md](experiments-v1-xl.md) for current measurements and caveats;
[experiments-v1.md](experiments-v1.md) for the intermediate smaller-seed pass;
[experiments-v0.md](experiments-v0.md) is the earlier smaller-model history.

## 1. Project structure — done

- [x] Capture the product boundaries and benchmark target.
- [x] Separate parser, scope-aware rewrite, AI pipeline, and future app areas.
- [x] Add a minimal importable Python package and `.gitignore`.
- [x] Index the supplied 588-file bootstrap corpus read-only and document its
  provenance, quality, and license limits.

## 2. Parser + safe rename foundation — first pass done

- [x] Run the existing Luau parser locally under Lune and define the JSON bridge to
  Python.
- [x] Build a binding graph: declarations, references, lexical scopes, shadowing,
  parameters, local functions, and captured upvalues.
- [x] Implement and test the deterministic rename operation, including collisions and
  invalid identifiers.
- [x] Add a structural check that the result parses and only the intended bindings
  changed.

The 559 parser-accepted bootstrap files all passed a full eligible-binding rename and
revalidation run. Edge execution and wider parser/rename edge-case coverage remain
open. No model output should bypass this layer.

Stress check against [hardluau](hardluau.md): **558/558** files parse and pass the
full eligible-binding rename + graph validation. That run found and fixed two
large-file memory scaling bugs (full-CST validation parses and quadratic edit
concatenation). The rename path now uses AST-only parses, linear-time edit assembly,
and can reuse an existing binding analysis.

## 3. Data + baseline

- [x] Audit the collected pool (`10,554` regular + `157` large entries) with our
  parser; choose a curated v0 subset and leave the rest as reserve. (10,411/10,711
  parse-valid; 2,861 selected files all anonymized + graph-validated.)
- [ ] Corpus manifest **with confirmed source license**. A local hash/shape/source
  manifest exists, plus URL/collector provenance; individual licenses remain
  unverified, so this release blocker is open.
- [x] Python loader for binding analyses (`luau_bridge.py`) and anonymized token
  windows (`dataset/windows.py`).
- [x] Binding-aware alpha-renaming for benchmark-style inputs through `Rename.apply`
  (`Renamer/tools/anonymize.luau`).
- [x] Leakage-safe train/validation/test splits grouped by URL, normalized tokens,
  and identifier-insensitive shape. No group/fingerprint crosses a selected split.
- [x] Internal evaluation: exact name, informative slice, valid output, validated
  rewrite, determinism (fixed seed), time. (Memory not separately instrumented.)
- [x] Non-AI parsed-structure frequency baseline; frequency exact 10.28% on test.
- [x] Read-only Fae-1 baseline measured under its non-commercial/no-training license.

## 4. Lightweight model

- [x] Define the model's input/output from the binding graph: anonymized token
  windows / per-binding MASK pooling or context bags -> one name per binding.
- [x] Add deterministic naming-style formatting for camelCase, PascalCase,
  snake_case, and SCREAMING_SNAKE_CASE with tests; `inference/rename.py` optionally
  restyles raw predictions. No forced-style quality evaluation yet.
- [x] Train small CPU models, retrain on the full eligible train pool, then add a
  larger context-bag capacity and validation-selected ensemble. Final **four-model
  XL+small ensemble** (2 × 36.13M XL + 2 × 9.69M small, weights
  0.45/0.35/0.10/0.10): 8,490 files / 499,911 targets, test raw exact **42.59%**;
  validated ranked-candidate rewrite **42.28% exact, 99.99% renamed**,
  378/378 files valid; informative 39.74% raw / 39.40% validated. Intermediate
  two-small-seed v1 was 40.20% / 39.59%; v0 (2,083 files, 4.84M) was 32.26% /
  31.41%.
- [x] Train/test an alternative token Transformer + GRU (0.94M): below baseline;
  kept as a documented negative/ablation result, not selected.
- [ ] Switch this agent to reviewer on binding-level predictions (accept / replace /
  reject) and store decisions. Record schema exists in `review/records.py`; no XL
  review decisions have been made yet.
- [ ] Iterate until the release gate (at least 20% official overall) is met.
  **No official Luaudit submission has been run**; the local 32% is not that score.

## 5. Cloudflare demo

- [ ] Measure exported model size and inference cost before choosing the serving
  runtime.
- [ ] Build a Worker-backed UI/API with parser-derived validation on every result.
- [ ] Add basic abuse/cost controls and deploy only after the quality gate.
