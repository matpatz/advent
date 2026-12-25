"""Naming-convention formatting for model-proposed identifiers.

The plan is one semantic name model plus a renderer. The model (or a caller) can
supply a canonical word sequence such as ``["player", "health"]``; the selected
style decides how those words become a Luau identifier. No model retraining is
needed to switch conventions.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Iterable, Sequence

__all__ = [
    "NamingStyle",
    "is_valid_luau_identifier",
    "is_machine_generated_name",
    "render_identifier",
    "restyle_identifier",
    "split_identifier",
]


class NamingStyle(str, Enum):
    """User-selectable identifier styles. Values are also API/UI labels."""

    AUTO = "auto"
    CAMEL_CASE = "camelCase"
    PASCAL_CASE = "PascalCase"
    SNAKE_CASE = "snake_case"
    SCREAMING_SNAKE_CASE = "SCREAMING_SNAKE_CASE"


# Keep this in sync with Rename.isValidName in Renamer/Rename.module.luau.
# Luau contextual keywords are rejected as well as the reserved words.
_RESERVED = frozenset(
    {
        "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
        "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true",
        "until", "while", "continue", "export", "type",
    }
)

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_ACRONYM_BOUNDARY = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_ASCII_WORD = re.compile(r"^[A-Za-z0-9]+$")


def _coerce_style(style: NamingStyle | str) -> NamingStyle:
    if isinstance(style, NamingStyle):
        return style
    try:
        return NamingStyle(style)
    except ValueError as error:
        labels = ", ".join(item.value for item in NamingStyle)
        raise ValueError(f"unknown naming style {style!r}; choose one of: {labels}") from error


def split_identifier(identifier: str) -> list[str]:
    """Split an identifier into ASCII alphanumeric words.

    Separators (underscores, spaces, hyphens) and camel/acronym boundaries split
    words; case is retained except that leading/trailing separators are dropped.
    Digits stay with the letters they touch, so ``player2`` is one word.
    """

    if not isinstance(identifier, str):
        raise TypeError("identifier must be a string")
    if re.search(r"[^A-Za-z0-9_\-\s]", identifier):
        raise ValueError("identifier must contain only ASCII letters, digits, or separators")

    words: list[str] = []
    for chunk in re.split(r"[_\-\s]+", identifier):
        if not chunk:
            continue
        if not _ASCII_WORD.fullmatch(chunk):
            raise ValueError(f"invalid identifier word: {chunk!r}")
        chunk = _CAMEL_BOUNDARY.sub(" ", chunk)
        chunk = _ACRONYM_BOUNDARY.sub(" ", chunk)
        words.extend(part for part in chunk.split() if part)
    return words


def _normalized_words(words: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    for word in words:
        if not isinstance(word, str) or not _ASCII_WORD.fullmatch(word):
            raise ValueError(f"style words must be ASCII alphanumeric, got {word!r}")
        normalized.append(word.lower())
    if not normalized:
        raise ValueError("at least one word is required")
    return normalized


def _title(word: str) -> str:
    return word[:1].upper() + word[1:]


def render_identifier(words: Sequence[str], style: NamingStyle | str) -> str:
    """Render canonical words in ``style``.

    ``AUTO`` has no model spelling to preserve here, so use
    :func:`restyle_identifier` for that mode. The result is not guaranteed to be
    a legal identifier: validate it with :func:`is_valid_luau_identifier` before
    passing it to the rename engine.
    """

    resolved = _coerce_style(style)
    if resolved is NamingStyle.AUTO:
        raise ValueError("AUTO needs an existing identifier; use restyle_identifier()")

    parts = _normalized_words(words)
    if resolved is NamingStyle.CAMEL_CASE:
        return parts[0] + "".join(_title(part) for part in parts[1:])
    if resolved is NamingStyle.PASCAL_CASE:
        return "".join(_title(part) for part in parts)
    if resolved is NamingStyle.SNAKE_CASE:
        return "_".join(parts)
    if resolved is NamingStyle.SCREAMING_SNAKE_CASE:
        return "_".join(parts).upper()
    raise AssertionError(f"unhandled naming style: {resolved}")


def restyle_identifier(identifier: str, style: NamingStyle | str) -> str:
    """Re-case an existing identifier (for example, a raw model suggestion).

    ``AUTO`` returns the identifier unchanged. Acronyms are normalized to the
    same word casing as the other styles: ``HTTPServer`` becomes ``httpServer``
    in camelCase and ``HttpServer`` in PascalCase.
    """

    resolved = _coerce_style(style)
    if resolved is NamingStyle.AUTO:
        return identifier
    return render_identifier(split_identifier(identifier), resolved)


def is_valid_luau_identifier(name: object) -> bool:
    """Mirror the rename engine's syntactic check for a reusable identifier."""

    return (
        isinstance(name, str)
        and 1 <= len(name) <= 255
        and name not in _RESERVED
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is not None
    )


_MACHINE_GENERATED_NAME = re.compile(r"^(?:[A-Za-z]_\d+|[vV]\d+|_[A-Za-z]?\d+)$")


def is_machine_generated_name(name: object) -> bool:
    """Return True for decompiler/generator-style names such as ``A_1`` or ``v12``.

    These are valid identifiers but carry no meaning; they leaked into the
    training labels from generated scripts. Inference uses this to skip them
    when choosing a suggested rename.
    """

    return isinstance(name, str) and _MACHINE_GENERATED_NAME.fullmatch(name) is not None
