# Compositional naming + junk-label filter (2026-12-23)

This follows the `Aimbot` / `A_1` complaints. The honest diagnosis is that the
context-bag model has two separate problems, and neither is fixed by more
epochs on the same 20k-class head:

1. **Junk labels really were in the training vocabulary.** `A_1` is not random
   noise from the model; it appears **620 times in train (rank 93 by frequency)**
   in generated GUI-converter/Localmaze scripts. There are 52 `letter_digit`
   labels like `A_1`, `C_4` with 1,794 total occurrences across 166 train
   records. Valid names like `part1`/`TextButton_2` are numerous and legitimate;
   the filter is deliberately narrow: `^[A-Za-z]_\d+$`, `^[vV]\d+$`, `^_[A-Za-z]?\d+$`.
2. **The model could never compose `viewportSizeChildren`.** In the training
   window every local binding (including the receiver `viewportSize`) is replaced
   by a `<mask>` token. The 20k output is a closed label set, and names like
   `charChildren`, `humanoidHealth`, `humanoidMaxHealth` are not in it. No amount
   of fine-tuning the current classifier on same-form inputs can copy a receiver
   name it cannot see or emit a string outside its label vocabulary. This is an
   input-representation + output-generator gap, not a lack of samples.

## What was implemented

### 1. Machine-looking labels are skipped

`is_machine_generated_name` in `ai/src/advent_ai/naming.py` (and used as
`machine_generated_name` in the decision report) makes candidate resolution
skip names like `A_1`/`v12` and try the next valid candidate. This also fixed
the old `v4 -> v4`/`v5 -> v5` self-predictions in the sample file: they now
advance to `UIS` / `h` rather than leftover placeholder names.

### 2. A learned-model gap is bridged by a compositional naming pass

`ai/src/advent_ai/inference/composition.py` scans declarations of the form

```lua
local x = receiver:GetChildren()        -- x -> receiverNameChildren
local x = receiver:FindFirstChildOfClass("Humanoid") -- x -> receiverNameHumanoid
local x = receiver.Health               -- x -> receiverNameHealth
local x = receiver:IsA("Tool")          -- x -> isTool
```

using the **renamed** receiver name already produced by the first pass. The
candidate is re-validated through `safe_apply.luau`; if it collides or shadows
something, it is rejected and the base name is kept. Events (`PlayerAdded`) and
verbs (`Connect`) are skipped. A receiver whose name is not descriptive (for
example `p`) is not used. There are no rule-based substitutes for a missing
model name: naming stays model-driven, and this pass only composes names the
model already selected.

CLI flag: `--compose-names` on `advent_ai.inference.rename`. It is **on by
default** for normal CLI use; pass `--no-compose-names` for the old output.

### 3. Production defaults, live names, and dependency validation

The default CLI is now `--min-confidence 0.3 --compose-names`.

A receiver gated out by confidence can still be useful as a prefix if its
top-1 name is descriptive. Proposals are generated in source order against a
live name map, so a child sees its receiver's newly composed name:
`player.Backpack` -> `playerBackpack`, then `playerBackpack:GetChildren()` ->
`playerBackpackChildren`. Dependency names are promoted alongside the proposal
that uses them. After `safe_apply`, every accepted proposal is rechecked
against the actually validated names; a child whose receiver was dropped is
reverted instead of keeping a stale compound.

This also fixes the old bug where a later child proposal reset an earlier
receiver: `playerBackpack` was overwritten by the child's old raw prediction.
Do not fix that by merely blocking the overwrite; the child's candidate must
also be rebuilt from the accepted compound receiver.

### 4. No deterministic fallback names

An earlier experimental pass invented names for unused locals, method
tear-offs, placeholder receivers, and arithmetic temporaries. That pass was
removed: it was rule-based naming rather than AI naming, and names such as
`getChildrenFn` are not acceptable output. Low-confidence bindings stay
unchanged until the model has something real to say. The only deterministic
part left is the composition pass, which combines names the model already
chose.

### 5. Parameter and loop-variable target-kind features (experimental)

The context bag now has an optional feature version 4 in
`ai/src/advent_ai/model/context_bag.py`. It derives a declaration kind from
the token vocab and adds explicit hashed features for function parameters
(including parameter index), `loop_key`, `loop_val`, and kind × reference
count. Existing v0/v1 checkpoints are unchanged because their feature version
is below 4.

Two local training probes were run and were **not** adopted into the default
ensemble: a 1-epoch XL fine-tune scored 34.91% val exact (down from 41.87%),
and a fresh param/loop specialist scored 50.24% on the param/loop validation
slice versus 60.71% for the old four-model ensemble on that slice. The
training support is kept for future experiments: `--feature-version 4`,
`--init-checkpoint`, and `--target-kinds param,loop_key,loop_val`.

### 6. Optional LLM pass for used parameters and loop variables

`--llm-param-fallback` asks a local Ollama model (default `qwen3.5:4b`) for
names only for used `param` / `loop_key` / `loop_val` bindings that the fast
ensemble left with a non-descriptive name. It is still AI naming, not a rule
fallback; candidates go through `safe_apply`, and it is off by default because
local CPU runs took roughly 67-136 seconds for one small file.

On `test.luau` the pass replaced `p` with `player` and `v` with `itemInstance`;
the existing composition pass then produced `playerBackpack`,
`playerBackpackChildren`, `playerCharacterHumanoid`,
`playerCharacterHumanoidHealth`, and `playerCharacterHumanoidMaxHealth`.
Unused callback parameters were deliberately skipped rather than given
invented names.

For raw benchmark-style behavior pass
`--min-confidence 0 --no-compose-names`.

## Original example results (before the live-name follow-up)

New default output (`artifacts/inference/output.luau`, threshold 0.3 +
composition): 12 changed bindings including `Players`, `char`, `charChildren`,
`isTool`, `charHumanoid`, `humanoidHealth`, `humanoidMaxHealth`; uncertain
`Env`/`Aimbot`/`PlaceId` guesses and most single-use placeholders are left
alone. Composition proposals accepted: 5/5. The final source still
passes the binding-graph validator in `safe_apply.luau` (all 27 bindings
valid).

Strict comparison outputs: `artifacts/inference/output.composed.confidence50.luau`
(6 renames, very conservative) and `artifacts/inference/output.composed.luau`
(no confidence gate, all 27 bindings).

## Tests

`ai/tests/test_composition.py` now covers `GetChildren`, property and string-arg
composition, predicate `IsA`, event/verb skipping, chained live receiver names,
and the machine-name filter.
