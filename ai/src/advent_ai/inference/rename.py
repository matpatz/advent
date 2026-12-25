"""Local inference: parse -> anonymize -> tiny model suggestions -> Rename validation.

The model is deliberately downstream of the same anonymization used for
training, so it always sees a fresh, conflict-free vN placeholder namespace.
Its output remains only a suggestion map keyed by binding id. Source is written
exclusively by Rename.apply through the Lune safe-apply tool.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from advent_ai.dataset.windows import encode_record
from advent_ai.evaluation.candidate_resolution import topk_ensemble_with_scores
from advent_ai.evaluation.metrics import name_metrics
from advent_ai.inference.composition import build_composition_proposals, is_descriptive_receiver
from advent_ai.inference.llm_rename import request_llm_mapping
from advent_ai.inference.predict import predict_windows
from advent_ai.luau_tools import anonymize_paths, safe_apply_suggestion_jobs
from advent_ai.model.context_bag import build_examples, load_context_checkpoint, target_binding_kind
from advent_ai.model.tiny import load_model_from_checkpoint
from advent_ai.naming import (
    NamingStyle, is_machine_generated_name, is_valid_luau_identifier, restyle_identifier,
)


def _rhs_evidence_words(window: dict[str, Any], position: int, token_vocab: Sequence[str]) -> set[str]:
    """Collect identifier, field, and string words from the declaration's RHS."""
    ids = window["input_ids"]
    roles = window["roles"]
    length = int(window["length"])
    words: set[str] = set()
    saw_equals = False
    for index in range(position + 1, min(length, position + 12)):
        role = int(roles[index])
        if role == 6:  # newline
            break
        token_id = int(ids[index])
        key = token_vocab[token_id] if 0 <= token_id < len(token_vocab) else ""
        if key in ("punct:;", "kw:end", "kw:do", "kw:then"):
            break
        if key == "punct:=":
            saw_equals = True
            continue
        if not saw_equals:
            continue
        if role in (1, 2, 3) and ":" in key:
            word = key.split(":", 1)[1].strip().lower()
            if len(word) >= 3:
                words.add(word)
    return words


def _cascade_and_corroborate(
    windows: Sequence[dict[str, Any]],
    context_models: Sequence[Any],
    context_payloads: Sequence[dict[str, Any]],
    signatures: Sequence[tuple[int, int]],
    weights: Sequence[float],
    token_vocab: Sequence[str],
    vocab: dict[str, int],
    topk_by_binding: dict[str, list[tuple[str, float]]],
    confidence_by_binding: dict[str, float | None],
    min_confidence: float,
) -> None:
    """Run a second pass with confident Pass-1 names unmasked, then corroborate RHS matches."""
    # Pass 2: unmask confident Pass-1 names that exist in token_vocab.
    confident_token: dict[str, int] = {}
    for binding_id, row in topk_by_binding.items():
        if not row:
            continue
        name, prob = row[0]
        if prob >= max(min_confidence, 0.35) and name != "_" and not is_machine_generated_name(name):
            token_id = vocab.get(f"ident:{name}")
            if token_id is not None:
                confident_token[binding_id] = token_id
    if confident_token:
        updated_windows = []
        for window in windows:
            ids = window["input_ids"].copy()
            roles = window["roles"].copy()
            for target in window["targets"]:
                token_id = confident_token.get(target["binding_id"])
                if token_id is None:
                    continue
                for pos in target.get("positions", []):
                    ids[int(pos)] = token_id
                    roles[int(pos)] = 1  # ident
            updated_windows.append(dict(window, input_ids=ids, roles=roles))
        bags_pass2: dict[tuple[int, int], Any] = {}
        for signature in sorted(set(signatures)):
            bags_pass2[signature], _, _ = build_examples(
                updated_windows, buckets=signature[0], feature_version=signature[1],
                token_vocab=token_vocab,
            )
        pass2_records = [
            target["binding_id"] for window in updated_windows for target in window["targets"]
        ]
        pass2_rows = topk_ensemble_with_scores(
            context_models, context_payloads[0]["labels"], bags_pass2, signatures,
            k=20, weights=weights,
        )
        seen_pass2: set[str] = set()
        for binding_id, row in zip(pass2_records, pass2_rows):
            if binding_id in seen_pass2 or not row:
                continue
            seen_pass2.add(binding_id)
            old_prob = confidence_by_binding.get(binding_id) or 0.0
            if old_prob < min_confidence and row[0][1] > old_prob:
                topk_by_binding[binding_id] = row
                confidence_by_binding[binding_id] = row[0][1]

    # RHS lexical corroboration: rescue top-5 model predictions backed by declaration RHS words.
    rhs_by_binding: dict[str, set[str]] = {}
    for window in windows:
        for target in window["targets"]:
            bid = target["binding_id"]
            if bid not in rhs_by_binding and target.get("positions"):
                rhs_by_binding[bid] = _rhs_evidence_words(
                    window, int(target["positions"][0]), token_vocab,
                )
    for binding_id, row in list(topk_by_binding.items()):
        if not row or (confidence_by_binding.get(binding_id) or 0.0) >= min_confidence:
            continue
        rhs_words = rhs_by_binding.get(binding_id)
        if not rhs_words or row[0][1] < 0.08:
            continue
        for index, (name, prob) in enumerate(row[:5]):
            if prob < 0.08 or len(name) <= 2 or is_machine_generated_name(name):
                continue
            if name.lower() in rhs_words:
                promoted = max(float(prob), min_confidence)
                new_row = [(name, promoted)] + [item for i, item in enumerate(row) if i != index]
                topk_by_binding[binding_id] = new_row
                confidence_by_binding[binding_id] = promoted
                break


def _disambiguate_same_scope(
    trial: dict[str, str],
    mappings: Sequence[dict[str, Any]],
    candidate_values: dict[str, list[tuple[str, float]]],
    chosen_index: dict[str, int],
    min_confidence: float,
) -> dict[str, str]:
    """Ensure two bindings in the same functionDepth do not share a non-discard name."""
    depth_by_id = {m["bindingId"]: int(m.get("functionDepth") or 0) for m in mappings}
    refs_by_id = {m["bindingId"]: int(m.get("referenceCount") or 0) for m in mappings}
    order = sorted(
        trial.keys(),
        key=lambda bid: (
            -refs_by_id.get(bid, 0),
            -(candidate_values[bid][chosen_index[bid]][1] if chosen_index[bid] < len(candidate_values[bid]) else 0.0),
            bid,
        ),
    )
    used_in_depth: set[tuple[int, str]] = set()
    result: dict[str, str] = {}
    for bid in order:
        depth = depth_by_id.get(bid, 0)
        name = trial[bid]
        if name == "_":
            result[bid] = name
            continue
        if (depth, name) not in used_in_depth:
            used_in_depth.add((depth, name))
            result[bid] = name
            continue
        # Try advancing to the next above-threshold candidate first.
        values = candidate_values.get(bid, [])
        replacement = None
        for idx in range(chosen_index.get(bid, 0) + 1, len(values)):
            cand, prob = values[idx]
            if prob < min_confidence:
                break
            if cand != "_" and (depth, cand) not in used_in_depth:
                chosen_index[bid] = idx
                replacement = cand
                break
        if replacement is None:
            suffix = 2
            while (depth, f"{name}{suffix}") in used_in_depth or not is_valid_luau_identifier(f"{name}{suffix}"):
                suffix += 1
            replacement = f"{name}{suffix}"
        used_in_depth.add((depth, replacement))
        result[bid] = replacement
    return result


def suggest_source_file(
    path: Path,
    checkpoint: Path,
    *,
    style: str = "auto",
    max_label_len: int = 48,
    batch_windows: int = 16,
    extra_checkpoints: Sequence[Path] = (),
    weights: Sequence[float] | None = None,
    min_confidence: float = 0.3,
    compose_names: bool = True,
    llm_param_fallback: bool = False,
    llm_model: str = "qwen3.5:4b",
    llm_num_ctx: int = 4096,
    llm_timeout: float = 600.0,
    llm_base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    started = time.time()
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    if compose_names and style != NamingStyle.AUTO.value:
        # Forced casing cannot preserve the receiver/suffix casing assumptions.
        compose_names = False
    raw_checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_format = raw_checkpoint.get("format")
    if model_format == "advent-context-bag-v0":
        model, payload = load_context_checkpoint(checkpoint)
        context_models = [model]
        context_payloads = [payload]
        for extra_path in extra_checkpoints:
            extra_model, extra_payload = load_context_checkpoint(extra_path)
            if extra_payload["labels"] != payload["labels"]:
                raise ValueError("ensemble checkpoints do not share the same label shortlist")
            context_models.append(extra_model)
            context_payloads.append(extra_payload)
    else:
        model_format = "advent-tiny-v0"
        model, payload = load_model_from_checkpoint(checkpoint)
    char_vocab = payload["char_vocab"]
    vocab = {key: index for index, key in enumerate(payload["token_vocab"])}
    [anonymized] = list(anonymize_paths([path]))
    if not anonymized.get("ok"):
        return {
            "ok": False, "stage": "anonymize:" + str(anonymized.get("stage")),
            "error": anonymized.get("error"), "path": str(path),
        }
    windows, build_stats = encode_record(
        anonymized, vocab, window_size=getattr(model.config, "max_window", 384), split="infer",
        max_label_len=max_label_len,
    )
    topk_by_binding = None
    confidence_by_binding: dict[str, float | None] = {}
    if model_format == "advent-context-bag-v0":
        signatures = [
            (entry.config.buckets, getattr(entry.config, "feature_version", 1))
            for entry in context_models
        ]
        bags_by_signature: dict[tuple[int, int], Any] = {}
        for signature in sorted(set(signatures)):
            bags_by_signature[signature], _, _ = build_examples(
                windows, buckets=signature[0], feature_version=signature[1],
                token_vocab=payload["token_vocab"],
            )
        if weights is None:
            weights = [1.0 / len(context_models)] * len(context_models)
        if len(weights) != len(context_models):
            raise ValueError("weights must match the number of checkpoints")
        records = [
            {"binding_id": target["binding_id"], "label": target["label"],
             "placeholder": target["placeholder"]}
            for window in windows for target in window["targets"]
        ]
        topk_rows = topk_ensemble_with_scores(
            context_models, context_payloads[0]["labels"], bags_by_signature, signatures,
            k=20, weights=weights,
        )
        predictions = [(row[0][0] if row else "") for row in topk_rows]
        topk_by_binding = {}
        for record, row in zip(records, topk_rows):
            topk_by_binding.setdefault(record["binding_id"], row)
            confidence_by_binding.setdefault(
                record["binding_id"], row[0][1] if row else None
            )
        if style == NamingStyle.AUTO.value and min_confidence > 0:
            _cascade_and_corroborate(
                windows, context_models, context_payloads, signatures, weights,
                payload["token_vocab"], vocab, topk_by_binding, confidence_by_binding,
                min_confidence,
            )
            predictions = [
                (topk_by_binding[record["binding_id"]][0][0]
                 if topk_by_binding.get(record["binding_id"]) else "")
                for record in records
            ]
    else:
        records, predictions = predict_windows(
            model, windows, char_vocab, batch_windows=batch_windows, max_length=max_label_len
        )
    if min_confidence > 0 and topk_by_binding is None:
        raise ValueError("--min-confidence is only supported for context-bag checkpoints")
    raw_by_binding = {}
    for record, prediction in zip(records, predictions):
        raw_by_binding.setdefault(record["binding_id"], prediction)
    current_by_binding = {m["bindingId"]: m["original"] for m in anonymized["mappings"]}
    suggestions: dict[str, str] = {}
    decision_rows: list[dict[str, Any]] = []
    for mapping in anonymized["mappings"]:
        if not mapping.get("placeholder"):
            continue
        binding_id = mapping["bindingId"]
        raw = raw_by_binding.get(binding_id, "")
        confidence = confidence_by_binding.get(binding_id)
        styled = raw
        reason = None
        if style != NamingStyle.AUTO.value:
            try:
                styled = restyle_identifier(raw, style)
            except ValueError as error:
                styled = raw
                reason = f"style_error:{error}"
        if not is_valid_luau_identifier(styled):
            reason = reason or "invalid_identifier"
        elif styled == current_by_binding.get(binding_id):
            reason = reason or "unchanged"
        elif is_machine_generated_name(styled):
            reason = reason or "machine_generated_name"
        elif confidence is not None and confidence < min_confidence:
            reason = reason or "low_confidence"
        else:
            suggestions[binding_id] = styled
        decision_rows.append({
            "binding_id": binding_id, "placeholder": mapping["placeholder"],
            "current_name": mapping["original"], "raw_prediction": raw,
            "suggested_name": styled if is_valid_luau_identifier(styled) else None,
            "accepted_for_apply": binding_id in suggestions, "reason": reason,
            "confidence": round(float(confidence), 6) if confidence is not None else None,
            "reference_count": mapping.get("referenceCount"),
            "function_depth": mapping.get("functionDepth"),
            "loop_depth": mapping.get("loopDepth"),
        })
    candidate_rounds = 0
    if topk_by_binding is not None and style == NamingStyle.AUTO.value:
        candidate_values: dict[str, list[tuple[str, float]]] = {}
        chosen_index: dict[str, int] = {}
        for mapping in anonymized["mappings"]:
            if not mapping.get("placeholder"):
                continue
            binding_id = mapping["bindingId"]
            values: list[tuple[str, float]] = []
            seen: set[str] = set()
            for name, probability in topk_by_binding.get(binding_id, []):
                if (is_valid_luau_identifier(name) and name != mapping["placeholder"]
                        and name not in seen and not is_machine_generated_name(name)):
                    values.append((name, float(probability)))
                    seen.add(name)
            candidate_values[binding_id] = values
            chosen_index[binding_id] = 0
        apply_result = None
        for round_index in range(20):
            raw_trial = {
                binding_id: values[chosen_index[binding_id]][0]
                for binding_id, values in candidate_values.items()
                if chosen_index[binding_id] < len(values)
                and values[chosen_index[binding_id]][1] >= min_confidence
            }
            trial = _disambiguate_same_scope(
                raw_trial, anonymized["mappings"], candidate_values, chosen_index, min_confidence,
            )
            round_result = safe_apply_suggestion_jobs(
                [{"path": path, "suggestions": trial}]
            )[0]
            apply_result = round_result
            candidate_rounds = round_index + 1
            if not round_result.get("ok"):
                break
            rejected = round_result.get("rejectedIds", [])
            if not rejected:
                break
            for binding_id in rejected:
                chosen_index[binding_id] += 1
        if apply_result is None:
            apply_result = safe_apply_suggestion_jobs([{"path": path, "suggestions": suggestions}])[0]
    else:
        apply_result = safe_apply_suggestion_jobs([{"path": path, "suggestions": suggestions}])[0]
    original_by_binding = {
        m["bindingId"]: m["original"] for m in anonymized["mappings"] if m.get("placeholder")
    }
    final_names = dict(original_by_binding)
    for change in apply_result.get("changes", []):
        final_names[change["bindingId"]] = change["to"]

    # Optional high-quality pass for used parameters and loop variables that
    # the fast ensemble left with a non-descriptive name.  This is still AI
    # naming (a local LLM), not a deterministic fallback; it is opt-in because
    # a CPU LLM call is far slower than the context-bag ensemble.
    llm_parameter_report: dict[str, Any] | None = None
    if llm_param_fallback and apply_result.get("ok"):
        kind_token_vocab = payload.get("token_vocab") or []
        kind_by_binding: dict[str, str] = {}
        for window in windows:
            for target in window["targets"]:
                kind_by_binding[target["binding_id"]] = target_binding_kind(
                    window, target, kind_token_vocab,
                )[0]
        eligible = []
        for mapping in anonymized["mappings"]:
            if not mapping.get("placeholder"):
                continue
            binding_id = mapping["bindingId"]
            if kind_by_binding.get(binding_id) not in ("param", "loop_key", "loop_val"):
                continue
            # Unused parameters can be discarded by the programmer; inventing
            # a meaningful name for them would be misleading.
            if mapping.get("referenceCount", 0) <= 0:
                continue
            current = final_names.get(binding_id, mapping.get("original", ""))
            if is_descriptive_receiver(current):
                continue
            eligible.append((mapping, current))
        llm_seconds = 0.0
        llm_error = None
        llm_rows = []
        if eligible:
            llm_mapping, llm_seconds, llm_error = request_llm_mapping(
                anonymized, model=llm_model, num_ctx=llm_num_ctx,
                timeout=llm_timeout, base_url=llm_base_url,
            )
            llm_suggestions: dict[str, str] = {}
            for mapping, current in eligible:
                binding_id = mapping["bindingId"]
                raw_name = llm_mapping.get(mapping["placeholder"], "")
                if (
                    is_valid_luau_identifier(raw_name)
                    and not is_machine_generated_name(raw_name)
                    and raw_name != current
                ):
                    llm_suggestions[binding_id] = raw_name
                llm_rows.append({
                    "binding_id": binding_id, "placeholder": mapping["placeholder"],
                    "current_name": current, "raw_prediction": raw_name,
                    "proposed_name": llm_suggestions.get(binding_id),
                    "accepted": False,
                })
            if llm_suggestions:
                llm_base_map = {
                    change["bindingId"]: change["to"]
                    for change in apply_result.get("changes", [])
                }
                llm_trial = dict(llm_base_map)
                llm_trial.update(llm_suggestions)
                for _ in range(20):
                    llm_result = safe_apply_suggestion_jobs(
                        [{"path": path, "suggestions": llm_trial}]
                    )[0]
                    if not llm_result.get("ok"):
                        break
                    rejected = llm_result.get("rejectedIds", [])
                    if not rejected:
                        apply_result = llm_result
                        break
                    changed = False
                    for rejected_id in rejected:
                        if llm_trial.get(rejected_id) != llm_base_map.get(rejected_id):
                            if rejected_id in llm_base_map:
                                llm_trial[rejected_id] = llm_base_map[rejected_id]
                            else:
                                llm_trial.pop(rejected_id, None)
                            changed = True
                    if not changed:
                        break
                final_names = dict(original_by_binding)
                for change in apply_result.get("changes", []):
                    final_names[change["bindingId"]] = change["to"]
                for row in llm_rows:
                    row["accepted"] = (
                        row["proposed_name"] is not None
                        and final_names.get(row["binding_id"]) == row["proposed_name"]
                    )
        llm_parameter_report = {
            "enabled": True, "model": llm_model, "seconds": round(llm_seconds, 2),
            "error": llm_error, "proposals": llm_rows,
        }

    composition_rows: list[dict[str, Any]] = []
    if compose_names and apply_result.get("ok"):
        # A receiver gated out by a low top-1 confidence can still be named well
        # enough to prefix a child (e.g. char:GetChildren -> charChildren). Use
        # its top-1 name for composition and promote it only when a composition
        # is actually accepted.
        compose_receiver_names = dict(final_names)
        for mapping in anonymized["mappings"]:
            if not mapping.get("placeholder"):
                continue
            binding_id = mapping["bindingId"]
            if is_descriptive_receiver(compose_receiver_names.get(binding_id, "")):
                continue
            raw_name = raw_by_binding.get(binding_id, "")
            if is_descriptive_receiver(raw_name):
                compose_receiver_names[binding_id] = raw_name
        proposals = build_composition_proposals(
            anonymized, compose_receiver_names, base_names=final_names,
        )
        if proposals:
            base_map = {
                change["bindingId"]: change["to"] for change in apply_result.get("changes", [])
            }
            trial = dict(base_map)
            planned_names = dict(compose_receiver_names)
            for proposal in proposals:
                trial[proposal.binding_id] = proposal.candidate
                for dependency_id, dependency_name in proposal.depends_on:
                    if planned_names.get(dependency_id) != dependency_name:
                        # Promote a receiver/input name only alongside the
                        # proposal that uses it.  The dependency check below
                        # reverts the proposal if validation drops that name.
                        trial[dependency_id] = dependency_name
                    planned_names[dependency_id] = dependency_name
                planned_names[proposal.binding_id] = proposal.candidate
            composed_result = None
            for _ in range(max(20, len(proposals) * 2 + 5)):
                candidate_result = safe_apply_suggestion_jobs(
                    [{"path": path, "suggestions": trial}]
                )[0]
                if not candidate_result.get("ok"):
                    break
                rejected = candidate_result.get("rejectedIds", [])
                after_names = dict(original_by_binding)
                for change in candidate_result.get("changes", []):
                    after_names[change["bindingId"]] = change["to"]
                # A proposal whose receiver (or expression input) was rejected
                # must not survive with a stale compound name.  Recheck all
                # dependencies against the validated result, not the plan.
                invalid = {
                    proposal.binding_id for proposal in proposals
                    if after_names.get(proposal.binding_id) == proposal.candidate
                    and any(
                        after_names.get(dependency_id) != dependency_name
                        for dependency_id, dependency_name in proposal.depends_on
                    )
                }
                changed = False
                for rejected_id in [*rejected, *sorted(invalid)]:
                    if trial.get(rejected_id) != base_map.get(rejected_id):
                        if rejected_id in base_map:
                            trial[rejected_id] = base_map[rejected_id]
                        else:
                            trial.pop(rejected_id, None)
                        changed = True
                if not rejected and not invalid:
                    composed_result = candidate_result
                    break
                if not changed:
                    break
            if composed_result is not None:
                apply_result = composed_result
                final_names = dict(original_by_binding)
                for change in apply_result.get("changes", []):
                    final_names[change["bindingId"]] = change["to"]
            for proposal in proposals:
                accepted = final_names.get(proposal.binding_id) == proposal.candidate
                row = proposal.as_dict()
                row["accepted"] = accepted
                composition_rows.append(row)
    predicted_records = [dict(record, path=str(path)) for record in records]
    predicted = [raw_by_binding.get(record["binding_id"], "") for record in records]
    report = {
        "ok": bool(apply_result.get("ok")),
        "stage": apply_result.get("stage") if not apply_result.get("ok") else "ok",
        "error": apply_result.get("error"),
        "path": str(path),
        "checkpoint": str(checkpoint),
        "checkpoints": [str(checkpoint), *[str(item) for item in extra_checkpoints]],
        "weights": list(weights) if weights is not None else None,
        "model_format": model_format,
        "style": style,
        "min_confidence": min_confidence,
        "compose_names": compose_names,
        "seconds": round(time.time() - started, 3),
        "windows": len(windows), "build_stats": build_stats,
        "valid_suggestion_count": len(suggestions),
        "accepted_after_validation": apply_result.get("acceptedCount", 0),
        "conflict_rejected_count": len(apply_result.get("rejectedIds", [])),
        "conflict_resolution_used": apply_result.get("conflictResolutionUsed", False),
        "candidate_rounds": candidate_rounds,
        "abstained_below_confidence": sum(
            1 for row in decision_rows if row["reason"] == "low_confidence"
        ),
        "compositions": composition_rows,
        "llm_parameter_fallback": llm_parameter_report,
        "raw_metrics": name_metrics(predicted_records, predicted),
        "suggestions": decision_rows,
    }
    if apply_result.get("ok"):
        report["source"] = apply_result["source"]
        report["changes"] = apply_result.get("changes", [])
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append", default=None,
                        help="checkpoint; repeat for a logit ensemble")
    parser.add_argument("--weight", type=float, action="append", default=None,
                        help="weight for each checkpoint; defaults to equal for explicit checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--style", default="auto")
    parser.add_argument("--min-confidence", type=float, default=0.3,
                        help="leave a binding unchanged when the ensemble's top-1 probability is below this value "
                             "(default 0.3; use 0 for raw benchmark predictions)")
    parser.add_argument("--compose-names", dest="compose_names", action="store_true", default=True,
                        help="compose receiver + member names from the model's names "
                             "(e.g. playerBackpackChildren); on by default")
    parser.add_argument("--no-compose-names", dest="compose_names", action="store_false",
                        help="disable the compositional naming pass")
    parser.add_argument("--llm-param-fallback", action="store_true", default=False,
                        help="opt-in: ask a local Ollama model to name used parameters and loop "
                             "variables that the fast ensemble left non-descriptive (slow)")
    parser.add_argument("--llm-model", default="qwen3.5:4b")
    parser.add_argument("--llm-num-ctx", type=int, default=4096)
    parser.add_argument("--llm-timeout", type=float, default=600.0)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--batch-windows", type=int, default=16)
    args = parser.parse_args(argv)
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence must be between 0 and 1")
    checkpoints = args.checkpoint or [
        Path("artifacts/models/context-bag-v2-mv-xl/best.pt"),
        Path("artifacts/models/context-bag-v2-mv-md/best.pt"),
    ]
    weights = args.weight
    if weights is None:
        weights = [1.0 / len(checkpoints)] * len(checkpoints) if args.checkpoint else [0.6, 0.4]
    if len(weights) != len(checkpoints):
        parser.error("--weight must be supplied once per checkpoint")
    report = suggest_source_file(
        args.path, checkpoints[0], extra_checkpoints=checkpoints[1:], style=args.style,
        batch_windows=args.batch_windows, weights=weights, min_confidence=args.min_confidence,
        compose_names=args.compose_names, llm_param_fallback=args.llm_param_fallback,
        llm_model=args.llm_model, llm_num_ctx=args.llm_num_ctx,
        llm_timeout=args.llm_timeout, llm_base_url=args.llm_base_url,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("suggestions", "source")},
                     indent=2)[:4000])
    if report.get("ok"):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report["source"], encoding="utf-8", newline="")
        return 0
    print(f"rename was not applied: stage={report.get('stage')} error={report.get('error')}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
