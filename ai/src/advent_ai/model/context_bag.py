"""Fast sparse context-bag classifier for binding-level names.

This is a tiny, sample-efficient alternative to the transformer/GRU model. For
each binding it hashes neighbouring parsed-token features (token id, role, and
relative-position bucket around the declaration and its uses) and predicts one
name from a training-derived shortlist. It works purely on the anonymized
token windows; the model never edits source.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ContextBagConfig:
    buckets: int = 65536
    dim: int = 64
    num_labels: int = 10000
    dropout: float = 0.1
    feature_version: int = 1
    hidden_dim: int = 0
    num_views: int = 1


class ContextBagRenamer(nn.Module):
    def __init__(self, config: ContextBagConfig) -> None:
        super().__init__()
        self.config = config
        self.bag = nn.EmbeddingBag(config.buckets, config.dim, mode="mean")
        in_dim = config.dim * config.num_views
        self.norm = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(config.dropout)
        if config.hidden_dim > 0:
            self.mlp: nn.Module | None = nn.Sequential(
                nn.Linear(in_dim, config.hidden_dim),
                nn.LayerNorm(config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.head = nn.Linear(config.hidden_dim, config.num_labels)
        else:
            self.mlp = None
            self.head = nn.Linear(in_dim, config.num_labels)

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        hidden = self.bag(indices, offsets)
        if self.config.num_views > 1:
            hidden = hidden.reshape(-1, self.config.num_views * self.config.dim)
        hidden = self.norm(hidden)
        if self.mlp is not None:
            projected = self.mlp(hidden)
            hidden = hidden + projected if projected.shape == hidden.shape else projected
            return self.head(hidden)
        hidden = torch.relu(hidden)
        return self.head(self.dropout(hidden))


def _relative_bucket(relative: int) -> int:
    if relative <= -17:
        return 0
    if relative <= -9:
        return 1
    if relative <= -5:
        return 2
    if relative == -4:
        return 3
    if relative == -3:
        return 4
    if relative == -2:
        return 5
    if relative == -1:
        return 6
    if relative == 1:
        return 7
    if relative == 2:
        return 8
    if relative <= 4:
        return 9
    if relative <= 8:
        return 10
    if relative <= 16:
        return 11
    if relative <= 24:
        return 12
    return 13


def _hash_feature(label: str, buckets: int) -> int:
    return (zlib.crc32(label.encode("utf-8")) + 0x9E3779B9) % buckets


def target_binding_kind(
    window: dict[str, Any], target: dict[str, Any], token_vocab: Sequence[str],
) -> tuple[str, int]:
    """Classify a declaration as a function parameter, loop variable, or local.

    The token vocab lets us recognize the two declaration shapes without an AST:
    a parameter sits in a ``function`` signature, and a loop variable sits in a
    ``for ... in`` header.  The returned index is the parameter/loop-variable
    position within that header.  This is deliberately best-effort: unusual
    syntax falls back to ``("local", 0)`` and must not change renaming safety.
    """
    ids = window["input_ids"]
    positions = target.get("positions", [])
    if not positions:
        return "local", 0
    position = int(positions[0])

    def text_at(index: int) -> str:
        token_id = int(ids[index])
        if 0 <= token_id < len(token_vocab):
            return token_vocab[token_id]
        return "<unk>"

    # Parameter: find the innermost unmatched "(" before the declaration and
    # check that a function keyword precedes its name/list.
    depth = 0
    opener = None
    for index in range(position - 1, -1, -1):
        text = text_at(index)
        if text == ")":
            depth += 1
        elif text == "(":
            if depth == 0:
                opener = index
                break
            depth -= 1
    if opener is not None and any(
        text_at(index) == "function"
        for index in range(max(0, opener - 8), opener)
    ):
        parameter_index = sum(
            1 for index in range(opener + 1, position) if text_at(index) == ","
        )
        return "param", parameter_index

    # Loop variable: walk back to the nearest "for" at the same delimiter depth.
    depth = 0
    for index in range(position - 1, -1, -1):
        text = text_at(index)
        if text in (")", "]", "}"):
            depth += 1
        elif text in ("(", "[", "{"):
            if depth:
                depth -= 1
        elif depth == 0 and text == "for":
            variable_index = sum(
                1 for other in range(index + 1, position) if text_at(other) == ","
            )
            return ("loop_key" if variable_index == 0 else "loop_val"), variable_index
        elif depth == 0 and text in (
            "end", "do", "then", "local", "function", "return", ";",
        ):
            break
    return "local", 0


def _window_bag(
    window: dict[str, Any], target: dict[str, Any], buckets: int = 65536, feature_version: int = 1,
    token_vocab: Sequence[str] | None = None, *,
    positions_override: Sequence[int] | None = None,
    radius_override: int | None = None,
    semantic_only: bool = False,
    salt: int = 0,
) -> list[int]:
    """Hashed context bag for one binding (or one view of a binding)."""
    ids = window["input_ids"]
    roles = window["roles"]
    length = int(window["length"])
    positions = list(target.get("positions", [])) if positions_override is None else list(positions_override)
    if not positions:
        return [buckets - 1]
    features: list[int] = []
    for occurrence_index, position in enumerate(positions):
        if radius_override is not None:
            radius = radius_override
        else:
            radius = 20 if occurrence_index == 0 else (8 if occurrence_index == 1 else 4)
        start = max(0, position - radius)
        end = min(length, position + radius + 1)
        for other in range(start, end):
            if other == position:
                continue
            role = int(roles[other])
            if role == 8 and feature_version < 2:
                # v1 skipped other bindings' MASK tokens. v2 keeps them as
                # structural evidence (e.g. a declaration whose RHS is a local).
                continue
            if (semantic_only or feature_version >= 3) and role not in (1, 2, 3):
                # Keep only identifiers, fields, and string words when semantic-only.
                continue
            relative = _relative_bucket(other - position)
            token_id = int(ids[other])
            features.append(((token_id * 1000003 + role * 50021 + relative * 7919 + 17) ^ salt) % buckets)
        if feature_version >= 2:
            # Adjacent pairs capture phrases such as `Instance.new`,
            # `GetService("Players")`, and `.Name =` that a pure bag loses.
            for other in range(max(start, 0), min(end - 1, length - 1)):
                role_a = int(roles[other])
                role_b = int(roles[other + 1])
                if (semantic_only or feature_version >= 3) and role_a not in (1, 2, 3) and role_b not in (1, 2, 3):
                    continue
                relative = _relative_bucket(other - position)
                first = int(ids[other]) * 1000003 + role_a * 50021 + relative * 7919 + 17
                second = int(ids[other + 1]) * 9176 + role_b * 3571 + 53
                mixed = (first * 2654435761 ^ second * 40503 ^ 0x9E3779B9) % buckets
                features.append((mixed ^ salt) % buckets)
                # Skip-grams catch a field two tokens away from its receiver.
                if other + 2 < end:
                    role_c = int(roles[other + 2])
                    if ((semantic_only or feature_version >= 3) and role_a not in (1, 2, 3)
                            and role_b not in (1, 2, 3) and role_c not in (1, 2, 3)):
                        continue
                    third = int(ids[other + 2]) * 2654435761 + role_c * 104729 + 31
                    features.append(((mixed ^ (third * 40503)) ^ salt) % buckets)
    # A few parsed-structure features help when context is scarce.
    ref_bucket = min(int(target.get("reference_count", 0)), 15)
    features.append(((buckets - 1 - (ref_bucket * 37 + min(int(target.get("function_depth", 0)), 9) * 11
                                       + min(int(target.get("loop_depth", 0)), 5) + int(bool(target.get("is_const")))) % 4096) ^ salt) % buckets)
    if feature_version >= 4 and token_vocab is not None:
        kind, kind_index = target_binding_kind(window, target, token_vocab)
        features.append((_hash_feature(f"target_kind:{kind}", buckets) ^ salt) % buckets)
        if kind != "local":
            features.append((_hash_feature(
                f"target_kind_index:{kind}:{min(kind_index, 7)}", buckets,
            ) ^ salt) % buckets)
        features.append((_hash_feature(
            f"target_kind_ref:{kind}:{min(ref_bucket, 3)}", buckets,
        ) ^ salt) % buckets)
    return features or [buckets - 1]


def target_features(
    window: dict[str, Any], target: dict[str, Any], buckets: int = 65536, feature_version: int = 1,
    token_vocab: Sequence[str] | None = None,
) -> list[int]:
    """Hashed context bag for one binding in one anonymized token window."""
    return _window_bag(
        window, target, buckets=buckets, feature_version=feature_version, token_vocab=token_vocab,
    )


def target_multiview_features(
    window: dict[str, Any], target: dict[str, Any], buckets: int = 65536,
    token_vocab: Sequence[str] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Three complementary views: declaration-local, semantic-only, and full v4 context."""
    positions = list(target.get("positions", []))
    decl_only = positions[:1]
    view_decl = _window_bag(
        window, target, buckets=buckets, feature_version=4, token_vocab=token_vocab,
        positions_override=decl_only, radius_override=6, semantic_only=False, salt=0x13579BDF,
    )
    view_sem = _window_bag(
        window, target, buckets=buckets, feature_version=2, token_vocab=token_vocab,
        semantic_only=True, salt=0x2468ACE1,
    )
    view_full = _window_bag(
        window, target, buckets=buckets, feature_version=4, token_vocab=token_vocab,
        semantic_only=False, salt=0,
    )
    return view_decl, view_sem, view_full


def build_examples(
    windows: Sequence[dict[str, Any]], *, buckets: int, label_to_id: dict[str, int] | None = None,
    feature_version: int = 1,
    token_vocab: Sequence[str] | None = None,
) -> tuple[list[Any], list[str], list[int]]:
    bags: list[Any] = []
    labels: list[str] = []
    label_ids: list[int] = []
    multiview = feature_version >= 5
    for window in windows:
        for target in window["targets"]:
            # Compact arrays matter at full-pool scale: 500k Python lists with
            # ~100+ ints each would otherwise cost several GB.
            if multiview:
                v0, v1, v2 = target_multiview_features(
                    window, target, buckets=buckets, token_vocab=token_vocab,
                )
                bags.append((
                    np.asarray(v0, dtype=np.int32),
                    np.asarray(v1, dtype=np.int32),
                    np.asarray(v2, dtype=np.int32),
                ))
            else:
                bags.append(np.asarray(target_features(
                    window, target, buckets, feature_version, token_vocab,
                ), dtype=np.int32))
            labels.append(target["label"])
            label_ids.append(-1 if label_to_id is None else label_to_id.get(target["label"], -1))
    return bags, labels, label_ids


def collate_bags(bags: Sequence[Any], indices: Sequence[int] | None = None):
    selected = list(range(len(bags))) if indices is None else list(indices)
    if selected and isinstance(bags[selected[0]], tuple):
        parts = [np.asarray(view, dtype=np.int32) for index in selected for view in bags[index]]
    else:
        parts = [np.asarray(bags[index], dtype=np.int32) for index in selected]
    lengths = np.asarray([len(part) for part in parts], dtype=np.int64)
    offsets = np.zeros(len(parts), dtype=np.int64)
    if len(parts) > 1:
        np.cumsum(lengths[:-1], out=offsets[1:])
    if parts:
        flat = np.concatenate(parts)
    else:
        flat = np.empty(0, dtype=np.int32)
    return torch.from_numpy(flat.astype(np.int64, copy=False)), torch.from_numpy(offsets)


def checkpoint_payload_context(
    model: ContextBagRenamer, labels: Sequence[str], meta: dict[str, Any], extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "format": "advent-context-bag-v0", "config": asdict(model.config),
        "labels": list(labels), "token_vocab": meta["token_vocab"], "char_vocab": meta["char_vocab"],
        "meta_summary": meta.get("summary"), "extra": extra or {}, "model_state": model.state_dict(),
    }


def load_context_checkpoint(path: Any) -> tuple[ContextBagRenamer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "advent-context-bag-v0":
        raise ValueError(f"not a context-bag checkpoint: {checkpoint.get('format')}")
    model = ContextBagRenamer(ContextBagConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
