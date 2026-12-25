"""Build compositional rename proposals from a binding's receiver and member.

The context-bag model never sees the *names* of other locals: every local is a
``<mask>`` token.  It therefore cannot learn ``viewportSize:GetChildren()`` ->
``viewportSizeChildren`` from its normal input -- the ``viewportSize`` part is
erased.  This module does the missing step after the base rename: it looks at
``local x = receiver:Method(...)`` / ``receiver.Property`` declarations in the
anonymized source, takes the receiver's *final* renamed name, and proposes a
compound name such as ``viewportSizeChildren`` or ``humanoidHealth``.

Proposals are generated in source order against a live name map.  A child sees
the composed name of its receiver rather than a stale first-pass prediction.
The caller still has to validate every proposal through Rename.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from advent_ai.lexer import lex
from advent_ai.naming import is_machine_generated_name, is_valid_luau_identifier

_MAX_CANDIDATE_LENGTH = 48

_ARG_SUFFIX_METHODS = {
    "findfirstchild",
    "findfirstchildofclass",
    "findfirstchildwhichisa",
    "findfirstancestor",
    "findfirstancestorofclass",
    "findfirstancestorwhichisa",
    "waitforchild",
}
_PREDICATE_METHODS = {"isa", "isdescendantof", "isanancestorof"}
# Methods whose result is not a useful noun, so receiver+method would be noise.
_SKIP_METHODS = {
    "connect",
    "once",
    "destroy",
    "wait",
    "play",
    "stop",
    "pause",
    "resume",
    "fire",
    "invoke",
    "disconnect",
    "bindaction",
    "unbindaction",
    "bindtorenderstep",
    "unbindfromrenderstep",
    "getpropertychangedsignal",
    "kick",
    "clear",
    "clearallchildren",
    "remove",
}
_EVENT_SUFFIXES = (
    "Added",
    "Changed",
    "Removed",
    "Touched",
    "Clicked",
    "Activated",
    "Deactivated",
    "Died",
    "Began",
    "Ended",
    "Opened",
    "Closed",
    "Triggered",
    "Stepped",
    "Pressed",
    "Released",
    "Entered",
    "Exited",
    "Focused",
    "Hovered",
    "Completed",
    "Finished",
)


@dataclass(frozen=True)
class CompositionProposal:
    binding_id: str
    receiver_binding_id: str
    receiver_name: str
    member: str
    base_name: str
    candidate: str
    kind: str  # call | property | predicate
    # (binding id, exact name the candidate was built from).  A proposal is only
    # valid if these names survive validation too; this prevents a child from
    # keeping ``charChildren`` after ``char`` was rejected/renamed.
    depends_on: tuple[tuple[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pascal_words(value: str) -> str:
    words = [word for word in _split_alnum(value) if word]
    return "".join(word[:1].upper() + word[1:] for word in words)


def _split_alnum(value: str) -> list[str]:
    result: list[str] = []
    current: list[str] = []
    for char in value:
        if char.isalnum():
            current.append(char)
        elif current:
            result.append("".join(current))
            current = []
    if current:
        result.append("".join(current))
    return result


def _lower_first(name: str) -> str:
    if name[:1].isupper() and (len(name) == 1 or not name[1].isupper()):
        return name[:1].lower() + name[1:]
    return name


def _is_event_name(member: str) -> bool:
    return any(member.endswith(suffix) for suffix in _EVENT_SUFFIXES)


def is_descriptive_receiver(name: str) -> bool:
    if len(name) < 3 or not is_valid_luau_identifier(name) or is_machine_generated_name(name):
        return False
    # Decompiler artifacts such as p1_0 / for_val_0 / temp_2.
    if "_" in name and any(char.isdigit() for char in name):
        return False
    return True


def _suffix_for(member: str, is_call: bool, string_args: list[str]) -> tuple[str | None, str]:
    """Return (suffix, kind), or (None, kind) when this member is not useful."""
    lower = member.lower()
    if is_call and lower in _PREDICATE_METHODS and string_args:
        return "is" + _pascal_words(string_args[0]), "predicate"
    if is_call and lower in _ARG_SUFFIX_METHODS and string_args:
        return _pascal_words(string_args[0]), "call"
    if is_call and lower == "clone":
        return "Clone", "call"
    if is_call and lower.startswith("get") and len(member) > 3 and member[3].isupper():
        return member[3:], "call"
    if is_call:
        return None, "call"
    # Property-like access. Skip function references and obvious verbs/events.
    if lower in _SKIP_METHODS or lower in _PREDICATE_METHODS or _is_event_name(member):
        return None, "property"
    if lower.startswith(("get", "find", "wait")):
        return None, "property"
    if not member[:1].isupper():
        return None, "property"
    return member, "property"


def _string_args_after_paren(tokens: list[Any], open_index: int) -> list[str]:
    args: list[str] = []
    depth = 0
    for token in tokens[open_index:]:
        text = token.text
        if text == "(":
            depth += 1
        elif text == ")":
            depth -= 1
            if depth == 0:
                break
        elif token.kind == "string" and depth == 1:
            args.append(text)
    return args


def build_composition_proposals(
    anonymized: Mapping[str, Any],
    final_names: Mapping[str, str],
    *,
    base_names: Mapping[str, str] | None = None,
) -> list[CompositionProposal]:
    """Return proposals using live receiver names and ``base_names`` for targets.

    ``base_names`` defaults to ``final_names``. The inference path can pass
    top-1 names for receivers even when the confidence gate would leave the
    receiver itself unchanged; the composed name is still safe-apply validated.

    ``names`` is updated after each proposal. If an earlier declaration renames
    a receiver to a compound, later declarations compose from that compound.
    """
    mappings = [m for m in anonymized.get("mappings", []) if m.get("placeholder")]
    if base_names is None:
        base_names = final_names
    by_placeholder = {m["placeholder"]: m for m in mappings}
    names = dict(final_names)
    bases = dict(base_names)
    tokens = lex(anonymized.get("source", ""))
    significant = [token for token in tokens if token.kind != "newline"]
    proposals: list[CompositionProposal] = []
    seen_bindings: set[str] = set()

    for index, token in enumerate(significant):
        if token.kind != "keyword" or token.text != "local":
            continue
        # Match exactly ``local <placeholder> =``.
        j = index + 1
        names_in_declaration: list[Any] = []
        bad = False
        while j < len(significant) and significant[j].text not in ("=", "function"):
            current = significant[j]
            if current.kind == "ident":
                names_in_declaration.append(current)
            elif current.text != ",":
                bad = True
                break
            j += 1
        if (
            bad
            or len(names_in_declaration) != 1
            or j >= len(significant)
            or significant[j].text != "="
        ):
            continue
        target_mapping = by_placeholder.get(names_in_declaration[0].text)
        if target_mapping is None or target_mapping["bindingId"] in seen_bindings:
            continue
        k = j + 1
        if k + 2 >= len(significant):
            continue
        receiver = significant[k]
        if receiver.kind != "ident" or receiver.text not in by_placeholder:
            continue
        if significant[k + 1].text not in (":", "."):
            continue
        member_token = significant[k + 2]
        if member_token.kind not in ("ident", "field", "keyword"):
            continue
        is_call = k + 3 < len(significant) and significant[k + 3].text == "("
        string_args = _string_args_after_paren(significant, k + 3) if is_call else []
        suffix, kind = _suffix_for(member_token.text, is_call, string_args)
        if suffix is None:
            continue
        receiver_mapping = by_placeholder[receiver.text]
        receiver_binding_id = receiver_mapping["bindingId"]
        receiver_name = names.get(
            receiver_binding_id, receiver_mapping.get("original", ""),
        )
        target_binding_id = target_mapping["bindingId"]
        base_name = bases.get(target_binding_id, target_mapping.get("original", ""))
        depends_on: tuple[tuple[str, str], ...] = ()
        if kind == "predicate":
            candidate = suffix
        else:
            if not is_descriptive_receiver(receiver_name):
                continue
            receiver_name = _lower_first(receiver_name)
            candidate = receiver_name + suffix
            depends_on = ((receiver_binding_id, receiver_name),)
        if (
            not is_valid_luau_identifier(candidate)
            or len(candidate) > _MAX_CANDIDATE_LENGTH
            or candidate == base_name
            or candidate.lower() == receiver_name.lower()
            or candidate.lower().endswith(suffix.lower() + suffix.lower())
        ):
            continue
        seen_bindings.add(target_binding_id)
        proposals.append(CompositionProposal(
            binding_id=target_binding_id,
            receiver_binding_id=receiver_binding_id,
            receiver_name=receiver_name,
            member=member_token.text,
            base_name=base_name,
            candidate=candidate,
            kind=kind,
            depends_on=depends_on,
        ))
        names[target_binding_id] = candidate
    return proposals
