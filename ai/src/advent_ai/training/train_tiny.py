"""CPU-friendly training loop for the tiny binding-level renamer."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from advent_ai.inference.predict import predict_windows
from advent_ai.model.tiny import (
    ModelConfig, TinyRenamer, checkpoint_payload, collate_windows, count_parameters,
    prepare_decoder_batch,
)


def load_windows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)["windows"]


def forward_loss(
    model: TinyRenamer,
    batch: dict[str, Any],
    char_to_id: dict[str, int],
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, int, int]:
    hidden = model.encode(
        batch["input_ids"], batch["roles"], batch["identities"], batch["hashes"],
        batch["attention_mask"],
    )
    representation = model.pool_targets(
        hidden, batch["target_mask"], batch["target_valid"], batch["struct_features"]
    )
    indices = batch["train_indices"]
    if not indices:
        raise ValueError("batch contains no trainable targets")
    representation = representation[indices]
    labels = [batch["labels"][i] for i in indices]
    inputs, targets, mask = prepare_decoder_batch(None, labels, char_to_id)
    logits = model.decode_logits(representation, inputs)
    loss = F.cross_entropy(logits[mask], targets[mask], label_smoothing=label_smoothing)
    return loss, int(mask.sum().item()), len(labels)


@torch.no_grad()
def validation_loss(
    model: TinyRenamer, windows: Sequence[dict[str, Any]], char_to_id: dict[str, int],
    batch_windows: int = 16,
) -> float:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    for start in range(0, len(windows), batch_windows):
        batch = collate_windows(windows[start:start + batch_windows], supervised_only=True)
        if not batch["train_indices"]:
            continue
        loss, _, n_targets = forward_loss(model, batch, char_to_id)
        total_loss += float(loss.item()) * n_targets
        total_targets += n_targets
    return total_loss / max(1, total_targets)


def exact_metrics(labels: Sequence[str], predictions: Sequence[str]) -> dict[str, Any]:
    count = len(labels)
    exact = sum(label == prediction for label, prediction in zip(labels, predictions))
    casefold = sum(label.lower() == prediction.lower() for label, prediction in zip(labels, predictions))
    non_empty = sum(bool(prediction) for prediction in predictions)
    placeholder_left = sum(bool(prediction) and prediction.startswith("v") and prediction[1:].isdigit()
                           for prediction in predictions)
    return {
        "targets": count,
        "exact": exact,
        "exact_accuracy": exact / max(1, count),
        "casefold_exact_accuracy": casefold / max(1, count),
        "nonempty_rate": non_empty / max(1, count),
        "predictions_starting_v_digits": placeholder_left,
    }


def _lr_factor(step: int, total_steps: int, warmup_fraction: float, floor: float) -> float:
    warmup = max(1, int(total_steps * warmup_fraction))
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    char_vocab = meta["char_vocab"]
    char_to_id = {char: index for index, char in enumerate(char_vocab)}
    train_windows = load_windows(data_dir / "train.pkl.gz")
    val_windows = load_windows(data_dir / "val.pkl.gz")
    if args.train_windows and args.train_windows < len(train_windows):
        # Deterministic uniform subsample, not just the first files in the manifest.
        chosen = random.Random(args.seed).sample(range(len(train_windows)), args.train_windows)
        train_windows = [train_windows[index] for index in sorted(chosen)]
    if args.val_windows:
        val_windows = val_windows[:args.val_windows]
    print(f"loaded {len(train_windows)} train windows, {len(val_windows)} val windows", flush=True)

    config = ModelConfig(
        vocab_size=len(meta["token_vocab"]), char_vocab_size=len(char_vocab),
        d_model=args.d_model, layers=args.layers, heads=args.heads, ffn=args.ffn,
        dropout=args.dropout, max_window=meta["window_size"],
        identity_count=meta["identity_count"], hash_buckets=meta["hash_buckets"],
        hash_dimensions=meta["hash_dimensions"], dec_hidden=args.dec_hidden,
    )
    model = TinyRenamer(config)
    model.char_vocab = char_vocab
    if args.resume:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resumed["model_state"])
        print(f"warm-started from {args.resume} (epoch {resumed.get('extra', {}).get('epoch')})",
              flush=True)
    print(f"model parameters: {count_parameters(model):,} | config: {config}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_windows) / args.batch_windows)
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_factor(step, total_steps, args.warmup_fraction, args.lr_floor)
    )
    rng = random.Random(args.seed)
    log_path = out_dir / "train_log.jsonl"
    history: list[dict[str, Any]] = []
    best_key: tuple[float, float] | None = None
    global_step = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_windows)))
        rng.shuffle(order)
        epoch_started = time.time()
        running_loss = 0.0
        running_characters = 0
        running_targets = 0
        batches = 0
        for start in range(0, len(order), args.batch_windows):
            chunk = [train_windows[index] for index in order[start:start + args.batch_windows]]
            batch = collate_windows(chunk, supervised_only=True)
            if not batch["train_indices"]:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, characters, targets = forward_loss(model, batch, char_to_id, args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            running_loss += float(loss.item()) * targets
            running_characters += characters
            running_targets += targets
            batches += 1
            if global_step % args.log_every == 0:
                print(f"epoch {epoch} step {global_step}/{total_steps} "
                      f"loss {running_loss/max(1,running_targets):.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} "
                      f"elapsed {time.time()-started:.0f}s", flush=True)
            if args.max_steps and global_step >= args.max_steps:
                break
        train_loss = running_loss / max(1, running_targets)
        val_loss = validation_loss(model, val_windows, char_to_id, batch_windows=args.batch_windows)
        records, predictions = predict_windows(
            model, val_windows, char_vocab, batch_windows=args.batch_windows,
            max_length=meta["max_label_len"],
        )
        labels = [record["label"] for record in records]
        metrics = exact_metrics(labels, predictions)
        metrics["in_char_vocab"] = exact_metrics(
            [record["label"] for record in records if record.get("in_char_vocab")],
            [pred for record, pred in zip(records, predictions) if record.get("in_char_vocab")],
        )
        entry = {
            "epoch": epoch, "global_step": global_step, "train_loss": train_loss,
            "val_loss": val_loss, "val": metrics, "seconds": round(time.time() - started, 1),
            "epoch_seconds": round(time.time() - epoch_started, 1),
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(entry)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=True) + "\n")
        print("EPOCH", json.dumps(entry, ensure_ascii=True), flush=True)
        checkpoint = checkpoint_payload(model, meta, extra={
            "epoch": epoch, "global_step": global_step, "val": metrics, "val_loss": val_loss,
            "train_args": vars(args), "history": history,
        })
        torch.save(checkpoint, out_dir / "last.pt")
        # Prefer exact accuracy, then lower validation loss, then earlier weight.
        key = (metrics["exact_accuracy"], -val_loss)
        if best_key is None or key > best_key:
            best_key = key
            torch.save(checkpoint, out_dir / "best.pt")
            print(f"saved new best.pt (exact={metrics['exact_accuracy']:.4f}, val_loss={val_loss:.4f})",
                  flush=True)
        if args.max_steps and global_step >= args.max_steps:
            break
    summary = {
        "model": "advent-tiny-v0", "parameters": count_parameters(model),
        "config": config.__dict__, "history": history, "seconds": round(time.time() - started, 1),
        "data_dir": str(data_dir), "seed": args.seed,
        "best_val_exact": max(entry["val"]["exact_accuracy"] for entry in history),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset-v0"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/models/tiny-v0"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-windows", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-floor", type=float, default=0.1)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument("--dec-hidden", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--train-windows", type=int, default=0)
    parser.add_argument("--val-windows", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = train(args)
    print(f"done: best val exact {summary['best_val_exact']:.4f}, {summary['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
