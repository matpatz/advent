"""Tiny binding-level Transformer encoder + GRU character decoder for Advent v0.

The encoder reads an anonymized token window. Placeholder occurrences are MASK
tokens tagged with a per-binding identity. For each local declared in the window
we mean-pool the encoder states at its MASK occurrences, add a small structural
feature projection, and decode the original identifier one character at a time.
The model only suggests names; the Luau Rename validator remains authoritative.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    char_vocab_size: int
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    ffn: int = 256
    dropout: float = 0.1
    max_window: int = 384
    identity_count: int = 255
    hash_buckets: int = 2048
    hash_dimensions: int = 4
    dec_hidden: int = 128
    char_dim: int = 64
    struct_dim: int = 5


class TinyRenamer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.token_emb = nn.Embedding(config.vocab_size, d, padding_idx=0)
        self.role_emb = nn.Embedding(10, d, padding_idx=7)
        self.identity_emb = nn.Embedding(config.identity_count + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(config.max_window, d)
        self.hash_emb = nn.EmbeddingBag(
            config.hash_buckets, d, mode="mean", padding_idx=0
        )
        nn.init.zeros_(self.hash_emb.weight[0])
        self.emb_dropout = nn.Dropout(config.dropout)
        self.emb_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=config.heads, dim_feedforward=config.ffn,
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.layers,
                                             enable_nested_tensor=False)
        self.encoder_norm = nn.LayerNorm(d)
        self.struct_proj = nn.Linear(config.struct_dim, d, bias=False)
        self.pool_norm = nn.LayerNorm(d)
        self.dec_init = nn.Linear(d, config.dec_hidden)
        self.char_emb = nn.Embedding(config.char_vocab_size, config.char_dim)
        self.gru = nn.GRU(config.char_dim, config.dec_hidden, num_layers=1, batch_first=True)
        self.out = nn.Linear(config.dec_hidden, config.char_vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.gru.weight_ih_l0)
        nn.init.xavier_uniform_(self.gru.weight_hh_l0)
        nn.init.zeros_(self.gru.bias_ih_l0)
        nn.init.zeros_(self.gru.bias_hh_l0)

    def encode(
        self,
        input_ids: torch.Tensor,
        roles: torch.Tensor,
        identities: torch.Tensor,
        hashes: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, width = input_ids.shape
        positions = torch.arange(width, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        flat_hashes = hashes.reshape(batch * width, hashes.shape[-1])
        hash_emb = self.hash_emb(flat_hashes).reshape(batch, width, -1)
        x = (
            self.token_emb(input_ids)
            + self.role_emb(roles)
            + self.identity_emb(identities)
            + self.pos_emb(positions)
            + hash_emb
        )
        x = self.emb_dropout(self.emb_norm(x))
        x = self.encoder(x, src_key_padding_mask=~attention_mask)
        return self.encoder_norm(x)

    def pool_targets(
        self,
        hidden: torch.Tensor,
        target_mask: torch.Tensor,
        target_valid: torch.Tensor,
        struct_features: torch.Tensor,
    ) -> torch.Tensor:
        """hidden [B,W,D], target_mask [B,T,W], target_valid [B,T] bool."""
        counts = target_mask.sum(-1, keepdim=True).clamp_min(1.0)
        pooled_all = torch.bmm(target_mask, hidden) / counts
        flat_pooled = pooled_all.reshape(-1, hidden.shape[-1])
        flat_valid = target_valid.reshape(-1)
        pooled = flat_pooled[flat_valid]
        structures = struct_features.reshape(-1, struct_features.shape[-1])[flat_valid]
        rep = pooled + self.struct_proj(structures)
        return self.pool_norm(rep)

    def decode_logits(self, representation: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.dec_init(representation)).unsqueeze(0)
        embedded = self.char_emb(decoder_input_ids)
        output, _ = self.gru(embedded, hidden)
        return self.out(output)

    @torch.no_grad()
    def greedy_decode(
        self,
        representation: torch.Tensor,
        max_length: int = 48,
        bos_id: int = 1,
        eos_id: int = 2,
        invalid_first_ids: Sequence[int] = (),
    ) -> list[str]:
        """Greedy character decode; returns strings including any invalid ones."""
        self.eval()
        device = representation.device
        count = representation.shape[0]
        if count == 0:
            return []
        hidden = torch.tanh(self.dec_init(representation)).unsqueeze(0)
        token = torch.full((count, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(count, dtype=torch.bool, device=device)
        generated: list[list[int]] = [[] for _ in range(count)]
        for step in range(max_length):
            embedded = self.char_emb(token)
            output, hidden = self.gru(embedded, hidden)
            logits = self.out(output[:, -1, :])
            # PAD/BOS are structural symbols, never identifier characters.
            logits[:, 0] = -1e9
            logits[:, 1] = -1e9
            if step == 0 and invalid_first_ids:
                logits[:, list(invalid_first_ids)] = -1e9
            next_ids = logits.argmax(dim=-1)
            # Once finished, keep emitting EOS; do not append it to strings.
            next_ids = torch.where(finished, torch.full_like(next_ids, eos_id), next_ids)
            for index in range(count):
                if not finished[index]:
                    token_id = int(next_ids[index].item())
                    if token_id == eos_id:
                        finished[index] = True
                    else:
                        generated[index].append(token_id)
            token = next_ids.unsqueeze(1)
            if bool(finished.all()):
                break
        return [self._ids_to_text(ids) for ids in generated]

    # A char-id mapping is attached by the inference helper so decode stays
    # self-contained for checkpoints.
    char_vocab: list[str] | None = None

    def _ids_to_text(self, ids: Sequence[int]) -> str:
        vocab = self.char_vocab or []
        return "".join(vocab[i] for i in ids if 3 <= i < len(vocab))


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _bucket_reference(count: int) -> float:
    return min(math.log1p(max(0, count)) / 3.0, 2.0)


def structural_features(targets: Sequence[dict[str, Any]]) -> list[list[float]]:
    return [
        [
            _bucket_reference(int(target.get("reference_count", 0))),
            min(int(target.get("function_depth", 0)), 10) / 10.0,
            min(int(target.get("loop_depth", 0)), 5) / 5.0,
            1.0 if target.get("is_const") else 0.0,
            min(math.log1p(len(target.get("positions", []))) / 3.0, 2.0),
        ]
        for target in targets
    ]


def collate_windows(
    windows: Sequence[dict[str, Any]],
    *,
    supervised_only: bool = True,
    max_targets: int | None = None,
) -> dict[str, Any]:
    """Collate windows for training/evaluation. All returned tensors are CPU tensors."""
    batch_size = len(windows)
    width = max(window["length"] for window in windows)
    prepared_targets: list[list[dict[str, Any]]] = []
    for window in windows:
        targets = list(window["targets"])
        if supervised_only:
            targets = [target for target in targets if target.get("char_ids") is not None]
        if max_targets is not None:
            targets = targets[:max_targets]
        prepared_targets.append(targets)
    max_t = max([len(targets) for targets in prepared_targets] + [1])
    input_ids = torch.zeros(batch_size, width, dtype=torch.long)
    roles = torch.full((batch_size, width), 7, dtype=torch.long)
    identities = torch.zeros(batch_size, width, dtype=torch.long)
    hashes = torch.zeros(batch_size, width, 4, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, width, dtype=torch.bool)
    target_mask = torch.zeros(batch_size, max_t, width, dtype=torch.float32)
    target_valid = torch.zeros(batch_size, max_t, dtype=torch.bool)
    structs = torch.zeros(batch_size, max_t, 5, dtype=torch.float32)
    target_records: list[dict[str, Any]] = []
    for batch_index, (window, targets) in enumerate(zip(windows, prepared_targets)):
        length = window["length"]
        attention_mask[batch_index, :length] = True
        input_ids[batch_index, :length] = torch.as_tensor(window["input_ids"], dtype=torch.long)
        roles[batch_index, :length] = torch.as_tensor(window["roles"], dtype=torch.long)
        identities[batch_index, :length] = torch.as_tensor(window["identities"], dtype=torch.long)
        hashes[batch_index, :length] = torch.as_tensor(window["hashes"], dtype=torch.long)
        features = structural_features(targets)
        for target_index, target in enumerate(targets):
            target_valid[batch_index, target_index] = True
            positions = target["positions"]
            target_mask[batch_index, target_index, positions] = 1.0
            structs[batch_index, target_index] = torch.tensor(features[target_index])
            record = dict(target)
            record["_window_path"] = window.get("path")
            record["_window_sha256"] = window.get("sha256")
            target_records.append(record)
    labels = [record["label"] for record in target_records]
    char_ids = [record.get("char_ids") for record in target_records]
    train_indices = [i for i, ids in enumerate(char_ids) if ids is not None]
    return {
        "input_ids": input_ids, "roles": roles, "identities": identities, "hashes": hashes,
        "attention_mask": attention_mask, "target_mask": target_mask,
        "target_valid": target_valid, "struct_features": structs,
        "target_records": target_records, "labels": labels,
        "char_ids": char_ids, "train_indices": train_indices,
    }


def prepare_decoder_batch(char_ids: Sequence[Sequence[int]] | None, labels: Sequence[str],
                          char_to_id: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return decoder_input_ids, target_ids, target_mask padded to batch max length."""
    if char_ids is None:
        char_ids = [
            ([1] + [char_to_id[c] for c in label] + [2]) if all(c in char_to_id for c in label) else None
            for label in labels
        ]
    valid_sequences = [sequence for sequence in char_ids if sequence is not None]
    max_len = max(len(sequence) for sequence in valid_sequences)
    inputs = torch.full((len(valid_sequences), max_len - 1), 0, dtype=torch.long)
    targets = torch.full_like(inputs, 0)
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    for index, sequence in enumerate(valid_sequences):
        inputs[index, :len(sequence) - 1] = torch.tensor(sequence[:-1])
        targets[index, :len(sequence) - 1] = torch.tensor(sequence[1:])
        mask[index, :len(sequence) - 1] = True
    return inputs, targets, mask


def checkpoint_payload(model: TinyRenamer, meta: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "format": "advent-tiny-v0",
        "config": asdict(model.config),
        "token_vocab": meta["token_vocab"],
        "char_vocab": meta["char_vocab"],
        "meta_summary": meta.get("summary"),
        "extra": extra or {},
        "model_state": model.state_dict(),
    }


def load_model_from_checkpoint(path: str | Any, map_location: str = "cpu") -> tuple[TinyRenamer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    config = ModelConfig(**checkpoint["config"])
    model = TinyRenamer(config)
    model.load_state_dict(checkpoint["model_state"])
    model.char_vocab = checkpoint["char_vocab"]
    model.eval()
    checkpoint["_char_to_id"] = {char: i for i, char in enumerate(checkpoint["char_vocab"])}
    return model, checkpoint
