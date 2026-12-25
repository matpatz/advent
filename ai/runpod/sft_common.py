"""Shared prompt, targeting, and chunking helpers for the RunPod QLoRA run.

This is a generative supervised fine-tuning (SFT) experiment, separate from the
existing token-window context-bag classifier.  The unit of training here is a
ChatML conversation whose assistant turn is a placeholder -> identifier JSON
object.  Large anonymized files are split at Luau-safe character boundaries so
each conversation fits the training context and each binding is supervised
exactly once.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from advent_ai.lexer import lex

MAX_LABEL_LEN = 48

SYSTEM_PROMPT = """You are an expert Luau programmer. The script below has already had its local variables renamed to anonymous placeholders (v0, v1, ...). Each placeholder is unique in the file and is a local variable or parameter. Fields, globals, strings, keywords, and member names were not changed.

For every placeholder local whose declaration appears in the given source, infer a readable semantic name from how it is used. Prefer a short, natural Luau identifier (1-3 words), matching the conventions implied by nearby code: lowerCamelCase for ordinary values/functions, PascalCase only for things naturally named that way. Good examples: player, character, humanoid, part, tweenInfo, connection, autoFarmEnabled. Avoid meaningless generic names such as value, object, variable, or data unless the code truly gives no clue. Do not reuse a name that already exists in a scope where it would collide.

Return ONLY a JSON object mapping every placeholder whose declaration is present to its identifier. Example: {"v0":"player","v1":"character"}. Do not return code, comments, explanation, or keys other than placeholder names. Omit placeholders whose declaration is not present in the provided source."""


def render_chat(messages: Sequence[Mapping[str, str]], *, add_generation_prompt: bool = False) -> str:
    """Render the fixed Qwen2.5 ChatML template without relying on transformers."""
    parts = [
        f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        for message in messages
    ]
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def encode_ids(tokenizer: Any, text: str) -> list[int]:
    """Support both raw ``tokenizers.Tokenizer`` and transformers tokenizers."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return list(getattr(encoded, "ids", encoded))


def make_messages(source: str, answer: str | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": source},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def chat_token_count(tokenizer: Any, messages: Sequence[Mapping[str, str]],
                     *, add_generation_prompt: bool = False) -> int:
    return len(encode_ids(tokenizer, render_chat(messages, add_generation_prompt=add_generation_prompt)))


def eligible_bindings(record: Mapping[str, Any]) -> list[tuple[int, str, str]]:
    """Return ``(first_char_offset, placeholder, original_name)`` for targets.

    ``first_char_offset`` comes from the same Luau lexer used by the context-bag
    dataset.  Field accesses are kind ``field`` and therefore do not count as a
    declaration.  Two exclusions mirror the token-window dataset: a mapping with
    no identifier occurrence in source, and a label longer than 48 characters.
    """
    candidates: dict[str, str] = {
        mapping["placeholder"]: mapping["original"]
        for mapping in record.get("mappings", [])
        if mapping.get("placeholder")
    }
    first: dict[str, int] = {}
    for token in lex(record["source"]):
        if token.kind == "ident" and token.text in candidates and token.text not in first:
            first[token.text] = token.start
    bindings = [
        (position, placeholder, candidates[placeholder])
        for placeholder, position in first.items()
        if len(candidates[placeholder]) <= MAX_LABEL_LEN
    ]
    bindings.sort()
    return bindings


def answer_for(bindings: Sequence[tuple[int, str, str]], start: int, end: int) -> str:
    """Compact JSON map for the bindings first declared inside ``[start, end)``."""
    mapping = {placeholder: label for position, placeholder, label in bindings
               if start <= position < end}
    return json.dumps(mapping, separators=(",", ":"), ensure_ascii=True)


def _split_boundary(source: str, start: int, end: int) -> int:
    """Choose a balanced boundary, preferring the end of a line."""
    midpoint = (start + end) // 2
    candidates: list[int] = []
    newline_before = source.rfind("\n", start, midpoint)
    if newline_before >= start:
        candidates.append(newline_before + 1)
    newline_after = source.find("\n", midpoint, end)
    if newline_after != -1:
        candidates.append(newline_after + 1)
    candidates = [cut for cut in candidates if start < cut < end]
    if candidates:
        return min(candidates, key=lambda cut: abs(cut - midpoint))

    # A few source files contain one very long line.  Prefer a punctuation or
    # whitespace boundary so a placeholder identifier or number is not cut.
    def is_identifier_char(char: str) -> bool:
        return char.isalnum() or char == "_"

    for distance in range(0, midpoint - start + 1):
        for cut in (midpoint - distance, midpoint + distance):
            if not (start < cut < end):
                continue
            if not (is_identifier_char(source[cut - 1]) and is_identifier_char(source[cut])):
                return cut
    return midpoint


def plan_sft_chunks(source: str, bindings: Sequence[tuple[int, str, str]],
                    tokenizer: Any, max_seq_len: int = 8192) -> list[dict[str, Any]]:
    """Split one anonymized file into ChatML examples within ``max_seq_len``.

    Every target goes to exactly one chunk: the chunk containing its first
    identifier occurrence.  A chunk that contains only references to bindings
    declared earlier intentionally has no assistant supervision.
    """
    chunks: list[dict[str, Any]] = []

    def visit(start: int, end: int) -> None:
        answer = answer_for(bindings, start, end)
        if not answer or answer == "{}":
            return
        messages = make_messages(source[start:end], answer)
        token_count = chat_token_count(tokenizer, messages)
        if token_count <= max_seq_len:
            chunks.append({
                "start": start,
                "end": end,
                "answer": answer,
                "messages": messages,
                "token_count": token_count,
                "targets": len(json.loads(answer)),
            })
            return
        if end - start <= 1:
            raise ValueError("a single character cannot fit in max_seq_len")
        cut = _split_boundary(source, start, end)
        visit(start, cut)
        visit(cut, end)

    visit(0, len(source))
    chunks.sort(key=lambda chunk: chunk["start"])
    return chunks


def plan_inference_chunks(source: str, tokenizer: Any, max_prompt_tokens: int = 7600) -> list[tuple[int, int]]:
    """Split source using only source length (no gold labels) for inference."""
    ranges: list[tuple[int, int]] = []

    def visit(start: int, end: int) -> None:
        prompt = render_chat(make_messages(source[start:end]), add_generation_prompt=True)
        token_count = len(encode_ids(tokenizer, prompt))
        if token_count <= max_prompt_tokens:
            ranges.append((start, end))
            return
        if end - start <= 1:
            raise ValueError("a single character cannot fit in max_prompt_tokens")
        cut = _split_boundary(source, start, end)
        visit(start, cut)
        visit(cut, end)

    visit(0, len(source))
    return ranges


def parse_mapping(text: str) -> dict[str, str]:
    """Parse a generated JSON mapping, tolerating a surrounding code fence."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return {}
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return {}
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items() if isinstance(item, str)}
