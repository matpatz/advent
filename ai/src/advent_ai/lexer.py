"""Small, dependency-free Luau lexer for model input and dedup fingerprints.

This is not a parser. It only recognizes comments, quoted/long strings,
identifiers, keywords, numbers, punctuation, and line breaks. The authoritative
syntax and binding structure still come from the Luau parser. Comments are
dropped so text there cannot leak a hidden local's original name; string
contents are reduced to lower-case word tokens because string literals such as
``GetService("Players")`` are useful, non-comment evidence.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

KEYWORDS = frozenset(
    {
        "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
        "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true",
        "until", "while", "continue", "export", "type",
    }
)

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LONG_OPEN = re.compile(r"\[(=*)\[")


@dataclass(frozen=True)
class Token:
    kind: str  # ident, keyword, field, string, number, punct, newline
    text: str
    key: str  # lower-case vocabulary key
    start: int
    end: int


def _long_bracket_end(source: str, start: int, equals: str) -> tuple[int, int] | None:
    """Return (content_start, content_end) after an opening long bracket."""
    close = "]" + equals + "]"
    content_start = start + len(equals) + 2
    end = source.find(close, content_start)
    if end < 0:
        return None
    return content_start, end


def _string_words(text: str) -> list[str]:
    return _WORD.findall(text)


def lex(source: str) -> list[Token]:
    """Tokenize source for model input; never raises on malformed input."""
    tokens: list[Token] = []
    i = 0
    n = len(source)
    previous_significant = ""

    def emit(kind: str, text: str, start: int, end: int, key: str | None = None) -> None:
        nonlocal previous_significant
        tokens.append(Token(kind, text, key if key is not None else text.lower(), start, end))
        if kind != "newline":
            previous_significant = text

    while i < n:
        c = source[i]
        if c in " \t\r\f\v":
            i += 1
            continue
        if c == "\n":
            # Collapse a whitespace run containing line breaks to one newline.
            if not tokens or tokens[-1].kind != "newline":
                emit("newline", "\n", i, i + 1, "<nl>")
            i += 1
            continue
        if source.startswith("--", i):
            opening = _LONG_OPEN.match(source, i + 2)
            if opening:
                span = _long_bracket_end(source, i + 2, opening.group(1))
                i = n if span is None else span[1] + len(opening.group(1)) + 2
            else:
                line_end = source.find("\n", i + 2)
                i = n if line_end < 0 else line_end
            continue
        long_open = _LONG_OPEN.match(source, i) if c == "[" else None
        if long_open:
            equals = long_open.group(1)
            span = _long_bracket_end(source, i, equals)
            if span is not None:
                body = source[span[0]:span[1]]
                words = _string_words(body)
                if not words:
                    emit("string", "<str>", i, span[1] + len(equals) + 2, "<str>")
                for offset, word in enumerate(words):
                    emit("string", word, i, span[1] + len(equals) + 2, word.lower())
                i = span[1] + len(equals) + 2
                continue
        if c in ('"', "'"):
            quote = c
            j = i + 1
            escaped = False
            while j < n:
                if escaped:
                    escaped = False
                elif source[j] == "\\":
                    escaped = True
                elif source[j] == quote:
                    break
                elif source[j] == "\n":
                    # Unterminated quoted string: stop at the line boundary.
                    break
                j += 1
            body = source[i + 1:j]
            words = _string_words(body)
            if not words:
                emit("string", "<str>", i, min(j + 1, n), "<str>")
            for word in words:
                emit("string", word, i, min(j + 1, n), word.lower())
            i = j + 1 if j < n and source[j] == quote else j
            continue
        if c == "`":
            # Interpolated strings can contain braced expressions. For this
            # lightweight input tokenizer, keep string words and skip the rest.
            j = i + 1
            escaped = False
            while j < n:
                if escaped:
                    escaped = False
                elif source[j] == "\\":
                    escaped = True
                elif source[j] == "`":
                    break
                j += 1
            for word in _string_words(source[i + 1:j]):
                emit("string", word, i, min(j + 1, n), word.lower())
            i = j + 1 if j < n else j
            continue
        if c.isalpha() or c == "_":
            match = _IDENT.match(source, i)
            if match:
                text = match.group(0)
                key = text.lower()
                if text in KEYWORDS:
                    emit("keyword", text, i, match.end(), key)
                elif previous_significant in (".", ":", "::"):
                    emit("field", text, i, match.end(), key)
                else:
                    emit("ident", text, i, match.end(), key)
                i = match.end()
                continue
        if c.isdigit() or (c == "." and i + 1 < n and source[i + 1].isdigit()):
            match = _NUMBER.match(source, i)
            if match:
                emit("number", match.group(0), i, match.end(), "<num>")
                i = match.end()
                continue
        # Two-character equality/arrow tokens are common enough to keep whole.
        if source.startswith(("==", "~=", "<=", ">=", "->", "..", "::"), i):
            text = source[i:i + 2]
            emit("punct", text, i, i + 2, text)
            i += 2
            continue
        emit("punct", c, i, i + 1, c)
        i += 1
    return tokens


def normalized_fingerprint(source: str) -> str:
    """Digest of comments/whitespace-free content with identifier case folded."""
    parts = []
    for token in lex(source):
        if token.kind == "newline":
            parts.append("<nl>")
        elif token.kind in ("ident", "field", "string"):
            parts.append(token.key)
        else:
            parts.append(token.text)
    return hashlib.sha256("\x1f".join(parts).encode("utf-8", "surrogatepass")).hexdigest()


@lru_cache(maxsize=131072)
def token_hash_ids(key: str, dimensions: int = 4, buckets: int = 2048) -> list[int]:
    """Stable small character-n-gram hash signature for a token (for OOV evidence).

    Bucket 0 is reserved for no-feature/PAD. The first hash includes the whole
    token so length and overall shape remain distinct.
    """
    padded = f"<{key}>"
    grams = [key] + [padded[i:i + 3] for i in range(max(0, len(padded) - 2))]
    values: list[int] = []
    for index in range(dimensions):
        digest = hashlib.blake2b(f"{index}:{key}".encode("utf-8", "replace"), digest_size=8).digest()
        values.append(int.from_bytes(digest, "little") % (buckets - 1) + 1)
    return values
