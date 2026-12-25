# Architecture

Status (2026-12-23): parser, binding analysis, safety-checked local rename,
anonymization, grouped dataset, context-bag models, inference CLI (including an
optional local-LLM backend), and local baselines exist. Selected is the final
four-model XL+small context-bag ensemble, locally evaluated in
[experiments-v1-xl.md](experiments-v1-xl.md). The Cloudflare app is still not started;
corpus licensing is still unresolved.

## Problem boundary

**Input:** Luau source whose local names have been normalized to `v0`, `v1`, ... (or
still carry decompiler-style names).

**Output:** the same program with readable local names.

For now, out of scope: renaming globals, table fields, and module exports; changing
control flow; formatting or minifying the program; a general-purpose code generator.

The main risk is not generating plausible words. It is changing a program's meaning.
Every accepted name has to be attached to the right binding and written to every
reference of that binding, and nowhere else.

## Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Parser | [Parser/](../Parser/) | Existing Luau parser. Produces AST/CST nodes and source locations. Treated as a dependency, not edited for product logic. |
| Scope analysis + apply | [Renamer/](../Renamer/) | Resolve a binding for every identifier, turn name suggestions into a checked rename plan, apply that plan to source, and verify the result. |
| Corpus | [ai/src/advent_ai/corpus/](../ai/src/advent_ai/corpus/) | Record where source came from, its license, and a stable content hash. |
| Anonymizer | [ai/src/advent_ai/anonymize/](../ai/src/advent_ai/anonymize/) | Produce benchmark-style inputs by replacing local names per binding. It must not use plain text replacement. |
| Datasets | [ai/src/advent_ai/dataset/](../ai/src/advent_ai/dataset/) | Build examples from source + binding information, deduplicate, and create leakage-safe splits. |
| Model | [ai/src/advent_ai/model/](../ai/src/advent_ai/model/) | Selected final four-model sparse context-bag ensemble (2 × 36.13M XL + 2 × 9.69M small, `context_bag.py`); 0.94M Transformer/GRU alternative (`tiny.py`). |
| Training | [ai/src/advent_ai/training/](../ai/src/advent_ai/training/) | CPU-friendly training runs, checkpoints, and logs (`train_context_bag.py`, `train_tiny.py`). |
| Inference | [ai/src/advent_ai/inference/](../ai/src/advent_ai/inference/) | Re-anonymize input, predict per binding, optional style render, safe validated apply. |
| Evaluation | [ai/src/advent_ai/evaluation/](../ai/src/advent_ai/evaluation/) | Internal metrics, regression checks, latency/memory measurements, and Luaudit result tracking. |
| Review | [ai/src/advent_ai/review/](../ai/src/advent_ai/review/) | Versioned accept/replace/reject record schema; decisions not yet collected for v0. |
| Cloudflare app | [apps/cloudflare/](../apps/cloudflare/) | Future browser UI and API. Not part of training and not started. |

## Proposed data flow

### Training data

1. Ingest source with provenance and a permissive license.
2. Parse it and build a binding graph using the existing Luau syntax understanding.
3. Snapshot the original name for each binding, then alpha-rename all local bindings to
   `v0`, `v1`, ... while preserving meaning and shadowing.
4. Emit examples that map the anonymized binding and its surrounding context to the
   original name. Keep whole programs in the same split as their derivatives.
5. Train and evaluate on CPU. Record both name quality and cost.

Step 3 is the dataset's most important correctness check: if the anonymized program is
not equivalent to the original apart from names, the labels are wrong.

### Request

1. Parse source and produce a stable id for each bindable identifier (not just its
   source offset, which may shift).
2. Build model input from syntax context and binding usage.
3. Decode valid Luau identifiers with scores.
4. Reject names that collide in the same scope or violate other rename rules; resolve
   repeated suggestions deterministically.
5. Apply the rename plan to the source. Parse again and compare the binding/reference
   structure so an accidental field or global rename fails validation.
6. Return the rewritten source and a report of what changed.

The local boundary is JSON lines: `Renamer/tools/describe.luau` emits binding analyses
and `ai/src/advent_ai/luau_bridge.py` reads them. Python never embeds the Luau runtime.
The edge boundary is still open.

## Constraints and decisions

- **The parser is Luau, not Python.** It runs locally under Lune 0.10.5 after three
  module imports were changed from `@self/...` to relative paths. Lune supplies the
  `vector`, `buffer`, and `bit32` facilities it needs. Edge execution is still
  undecided; Rust/WASM/port options remain open.
- **Suggestions are per binding.** Whole-file generation is a fallback experiment only.
  It makes validation harder and wastes output budget re-emitting unchanged code.
- **Determinism after the model.** Given the same suggestions, the rename plan and
  rewritten source should be identical.
- **Structural validation is mandatory.** The implemented rename path reparses output
  and compares binding/reference structure. It rejects declaration collisions and
  global capture, while still permitting the same new name in disjoint scopes.
- **CPU-first training.** Start with a small model, short examples, and measurable
  parameter/step budgets. Scale only after a baseline beats trivial rules.
- **No private benchmark leakage.** Public source is fair game when its license allows
  it. The unpublished Luaudit evaluation set is not training data.
- **Human guidance is data.** Review decisions (accepted, rejected, and preferred
  alternatives) should be stored with the example that prompted them.
- **The agent works from the parsed representation.** Model inputs, targets, and
  review decisions are keyed by binding ids from `Bindings.analyze`. The model/agent
  does not directly edit or regenerate source; accepted names become a suggestion map
  that goes through `Rename` and its graph validation.
- **Role switch after v0.** This agent prepares the dataset and trains the first model,
  then reviews the model's binding-level suggestions and uses those decisions as
  feedback. See [workflow.md](workflow.md).

## Cloudflare direction

The initial deployable shape is likely a Worker serving a small UI (Workers Static
Assets) and an API for parsing/suggestions. How inference runs at the edge is
undecided. A CPU-trained model may export to a small runtime-friendly artifact; if it
does not fit the Worker runtime comfortably, a separate inference service is the
fallback. We should measure model size and cold-start behavior before selecting a
product or writing deployment configuration.

Training stays local. Cloudflare is not a source of training data and is not needed
to run the test suite today.
