# Agent workflow

Adopted: 2026-12-23

## Division of labor

- **Sample collector (separate agent):** collects and filters candidate source
  programs. Its output is the sample pool described in [HANDOFF.md](../HANDOFF.md).
  It is not part of this repository.
- **This agent — builder/trainer, then reviewer:** turns the sample pool into a
  dataset, trains the first model on a curated subset, then reviews that model's
  binding-level suggestions. Review becomes feedback for the next training round.

## Phase 1 — prepare data and train the first model

1. Audit the selected sample pool (parse validity, deduplication, source diversity,
   licensing/provenance).
2. Work from the parsed representation:
   - parse with `Parser.Parse` and `StoreCstData = false`
   - analyze with `Bindings.analyze`
   - snapshot original names by binding id
   - alpha-rename locals with `Rename.apply` to benchmark-style placeholders
   - build examples from binding context and the original name as the target
3. Use a curated subset for v0, not all 10k samples. Keep source programs grouped
   across splits and hold out untouched evaluation data.
4. Train a small model, render the selected naming style with `naming.py`, and pass
   proposed names through `Rename`. No model output bypasses validation.

## Phase 2 — reviewer

Once the first model produces suggestions, this agent reviews them on the parsed
representation rather than editing source by hand.

For each suggestion, keyed by source hash + binding id + model version:

- **accept** — the suggestion is a useful name for that binding
- **replace** — provide a better name (the preferred alternative)
- **reject** — not usable; optionally record why (vague, misleading, too long, etc.)

Review records should include enough to reproduce the decision: source hash,
analysis format version, model/checkpoint version, prompt/style if applicable, style,
binding id, predicted name, decision, chosen name (if accepted/replaced), reason, and
reviewer/date. The exact schema is still open.

Review is feedback for the next dataset/training round. Keep the held-out test split
out of training; review sets are not a substitute for the official private Luaudit
benchmark. Record how many suggestions were accepted/replaced/rejected; this becomes
another model-quality signal.

## Parsed-only rule

The agent works on **parsed/binding data**, not by rewriting source text freehand:

- Training inputs, targets, model predictions, and review decisions are attached to
  binding ids from `Bindings.analyze`.
- Source text is input to the parser and the substrate for `Rename.apply`'s byte-span
  edits. The final rewrite is deterministic and must pass the binding-graph check.
- Do not ask the model to regenerate a whole source file or manually patch raw source
  in place. Any accepted change becomes a suggestion map (`binding id -> new name`)
  for `Rename.plan` / `Rename.apply`.
- The existing `Rename` validator still owns syntax, collision, and capture checks.

This keeps the learned and reviewed data structured, reproducible, and reusable for
other outputs (style changes, review labels, later language adapters).

## Inputs and ownership at a glance

| Thing | Owner / location |
| --- | --- |
| Source samples and collector metadata | Separate sample agent; external `sample-collection/` folders |
| Parser + binding analysis | [Parser/](../Parser/), [Renamer/Bindings.module.luau](../Renamer/Bindings.module.luau) |
| Safe rename + graph validation | [Renamer/Rename.module.luau](../Renamer/Rename.module.luau) |
| Dataset, training, inference | `ai/src/advent_ai/` (final XL four-model context-bag ensemble; see [experiments-v1-xl.md](experiments-v1-xl.md)) |
| Model input/output | Anonymized parsed-token windows; one name suggestion per binding |
| Review labels | Schema in `ai/src/advent_ai/review/records.py`; no XL decisions collected yet |
| Source rewrite | Only `Rename.apply`, after validation |
